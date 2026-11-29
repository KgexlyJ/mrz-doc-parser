from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from main import build_default_pipeline, main
from src.adapters.opencv_camera_adapter import (
    BufferedSharpFrame,
    OpenCVCameraAdapter,
    capture_frame_from_camera,
    capture_frames_from_camera,
    list_available_cameras,
    parse_camera_device_id,
)

from tests.document_renderer import render_synthetic_passport


def test_parse_camera_device_id() -> None:
    assert parse_camera_device_id(0) == 0
    assert parse_camera_device_id("0") == 0
    assert parse_camera_device_id(" 2 ") == 2
    assert parse_camera_device_id("/dev/video0") == "/dev/video0"


def test_opencv_camera_adapter_open_read_release() -> None:
    sample_frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, sample_frame)
    mock_cap.get.side_effect = lambda prop: 1280.0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 720.0

    with patch("src.adapters.opencv_camera_adapter.cv2.VideoCapture", return_value=mock_cap) as vc_cls:
        with OpenCVCameraAdapter(backend=cv2.CAP_DSHOW) as cam:
            assert cam.open(device_id="0", width=1280, height=720, fps=30) is True
            assert cam.is_opened() is True
            assert cam.get_resolution() == (1280, 720)
            ok, frame = cam.read_frame()
            assert ok is True
            assert frame is not None
            assert frame.shape == (720, 1280, 3)

        vc_cls.assert_called_once_with(0, cv2.CAP_DSHOW)
        mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280.0)
        mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720.0)
        mock_cap.set.assert_any_call(cv2.CAP_PROP_FPS, 30.0)
        mock_cap.set.assert_any_call(cv2.CAP_PROP_BUFFERSIZE, 1.0)
        mock_cap.release.assert_called_once()


def test_opencv_camera_adapter_open_failure_and_empty_frame() -> None:
    closed_cap = MagicMock()
    closed_cap.isOpened.return_value = False

    with patch("src.adapters.opencv_camera_adapter.cv2.VideoCapture", return_value=closed_cap):
        cam = OpenCVCameraAdapter()
        assert cam.open(device_id=1) is False
        assert cam.is_opened() is False
        assert cam.get_resolution() == (0, 0)
        assert cam.read_frame() == (False, None)
        closed_cap.release.assert_called_once()

    open_cap = MagicMock()
    open_cap.isOpened.return_value = True
    open_cap.read.return_value = (True, np.empty((0, 0, 3), dtype=np.uint8))

    with patch("src.adapters.opencv_camera_adapter.cv2.VideoCapture", return_value=open_cap):
        cam = OpenCVCameraAdapter()
        assert cam.open(device_id="/dev/video2") is True
        assert cam.read_frame() == (False, None)
        cam.release()


def test_capture_frame_headless_warmup_and_failures() -> None:
    frames = [
        (False, None),
        (True, np.full((480, 640, 3), 10, dtype=np.uint8)),
        (True, np.full((480, 640, 3), 200, dtype=np.uint8)),
    ]
    fake_camera = MagicMock()
    fake_camera.open.return_value = True
    fake_camera.read_frame.side_effect = frames

    captured = capture_frame_from_camera(
        camera=fake_camera,
        device_id=0,
        preview=False,
        warmup_frames=3,
    )
    assert captured is not None
    assert int(captured[0, 0, 0]) == 200
    fake_camera.release.assert_called_once()

    failing_open_cam = MagicMock()
    failing_open_cam.open.return_value = False
    with pytest.raises(RuntimeError, match="Failed to open USB camera"):
        capture_frame_from_camera(camera=failing_open_cam, device_id=2, preview=False)

    empty_stream_cam = MagicMock()
    empty_stream_cam.open.return_value = True
    empty_stream_cam.read_frame.return_value = (False, None)
    with pytest.raises(RuntimeError, match="returned no valid frames"):
        capture_frame_from_camera(camera=empty_stream_cam, device_id=0, preview=False, warmup_frames=2)
    empty_stream_cam.release.assert_called_once()


def test_capture_frame_interactive_preview_space_and_esc() -> None:
    raw_frame = np.full((480, 640, 3), 240, dtype=np.uint8)
    fake_camera = MagicMock()
    fake_camera.open.return_value = True
    fake_camera.read_frame.return_value = (True, raw_frame)

    with (
        patch("src.adapters.opencv_camera_adapter.cv2.imshow") as imshow_mock,
        patch("src.adapters.opencv_camera_adapter.cv2.waitKey", side_effect=[ord(" "), 1]),
        patch("src.adapters.opencv_camera_adapter.cv2.destroyWindow") as destroy_mock,
    ):
        captured = capture_frame_from_camera(camera=fake_camera, device_id=0, preview=True)

    assert captured is raw_frame
    assert np.all(captured == 240)
    imshow_mock.assert_called_once()
    destroy_mock.assert_called_once()
    fake_camera.release.assert_called_once()

    fake_camera.reset_mock()
    with (
        patch("src.adapters.opencv_camera_adapter.cv2.imshow"),
        patch("src.adapters.opencv_camera_adapter.cv2.waitKey", side_effect=[27, 1]),
        patch("src.adapters.opencv_camera_adapter.cv2.destroyWindow"),
    ):
        cancelled = capture_frame_from_camera(camera=fake_camera, device_id=0, preview=True)

    assert cancelled is None
    fake_camera.release.assert_called_once()


def test_list_available_cameras_probes_indices() -> None:
    class FakeCam:
        def __init__(self) -> None:
            self._idx: int | str = -1

        def open(self, device_id: int | str = 0, width=None, height=None, fps=None) -> bool:
            self._idx = device_id
            return device_id in (0, 2)

        def get_resolution(self) -> tuple[int, int]:
            return (1920, 1080) if self._idx == 0 else (1280, 720)

        def release(self) -> None:
            pass

    devices = list_available_cameras(max_index=4, camera_factory=FakeCam)  # type: ignore[arg-type]
    assert devices == [
        {"device_id": 0, "width": 1920, "height": 1080},
        {"device_id": 2, "width": 1280, "height": 720},
    ]


def test_pipeline_parse_frame_in_memory(tmp_path: Path) -> None:
    img_path = tmp_path / "synthetic_passport.png"
    render_synthetic_passport(img_path)
    frame = cv2.imread(str(img_path))
    assert frame is not None

    pipeline = build_default_pipeline()
    result = pipeline.parse_frame(frame, source_label="camera:0", use_llm=False)

    assert result.source_file == "camera:0"
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.surname == "IVANOV"
    assert result.fields.given_names == "IVAN"
    assert result.validation.is_valid is True


def test_cli_camera_and_list_cameras(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch("main.list_available_cameras", return_value=[{"device_id": 0, "width": 1920, "height": 1080}]),
        patch.object(sys, "argv", ["main.py", "--list-cameras"]),
    ):
        assert main() == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed == {"cameras": [{"device_id": 0, "width": 1920, "height": 1080}]}

    img_path = tmp_path / "cam_passport.png"
    render_synthetic_passport(img_path)
    frame = cv2.imread(str(img_path))
    assert frame is not None
    csv_out = tmp_path / "camera_out.csv"

    captured_batch = [
        BufferedSharpFrame(frame=frame, focus_score=100.0, frame_index=0),
        BufferedSharpFrame(frame=frame, focus_score=110.0, frame_index=1),
        BufferedSharpFrame(frame=frame, focus_score=105.0, frame_index=2),
    ]

    with (
        patch("main.capture_frames_from_camera", return_value=captured_batch),
        patch.object(
            sys,
            "argv",
            ["main.py", "--camera", "0", "--no-preview", "--no-llm", "--csv", str(csv_out)],
        ),
    ):
        assert main() == 0

    parsed_json = json.loads(capsys.readouterr().out)
    assert parsed_json["source_file"] == "camera:0"
    assert parsed_json["fields"]["surname"] == "IVANOV"
    assert parsed_json["validation"]["is_valid"] is True
    assert csv_out.exists()

    with (
        patch("main.capture_frame_from_camera", return_value=frame) as single_mock,
        patch.object(
            sys,
            "argv",
            ["main.py", "--camera", "0", "--no-preview", "--no-llm", "--consensus-frames", "1"],
        ),
    ):
        assert main() == 0
    single_mock.assert_called_once()
    assert json.loads(capsys.readouterr().out)["validation"]["is_valid"] is True

    with patch.object(sys, "argv", ["main.py", "data/samples", "--camera", "0"]):
        assert main() == 1

    with patch.object(sys, "argv", ["main.py", "--camera", "0", "--consensus-frames", "0"]):
        assert main() == 1

    with (
        patch("main.capture_frames_from_camera", side_effect=RuntimeError("No device")),
        patch.object(sys, "argv", ["main.py", "--camera", "9", "--no-preview"]),
    ):
        assert main() == 1


def test_capture_frames_headless_multi_frame() -> None:
    frames = [
        (True, np.full((480, 640, 3), 10, dtype=np.uint8)),
        (True, np.full((480, 640, 3), 100, dtype=np.uint8)),
        (True, np.full((480, 640, 3), 150, dtype=np.uint8)),
        (True, np.full((480, 640, 3), 200, dtype=np.uint8)),
    ]
    fake_camera = MagicMock()
    fake_camera.open.return_value = True
    fake_camera.read_frame.side_effect = frames

    captured = capture_frames_from_camera(
        camera=fake_camera,
        device_id=0,
        preview=False,
        warmup_frames=2,
        consensus_frames=3,
    )
    assert captured is not None
    assert len(captured) == 3
    assert [int(item.frame[0, 0, 0]) for item in captured] == [100, 150, 200]
    fake_camera.release.assert_called_once()
