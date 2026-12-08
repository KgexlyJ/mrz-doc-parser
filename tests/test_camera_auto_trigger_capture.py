from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from main import main
from src.adapters.camera_auto_trigger import BufferedSharpFrame, FrameStabilityDetector
from src.adapters.opencv_camera_adapter import (
    capture_frame_from_camera,
    capture_frames_from_camera,
)

from tests.document_renderer import render_synthetic_passport


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: int) -> None:
        self.now += ms / 1000.0


def _make_sharp_frame(seed_offset: int = 0) -> np.ndarray:
    """Create a 480x640 BGR frame with a crisp TD3-proportioned document on a dark desk."""
    frame = np.full((480, 640, 3), 45, dtype=np.uint8)
    doc_x1 = 90 + seed_offset
    doc_y1 = 90
    doc_x2 = doc_x1 + 420
    doc_y2 = doc_y1 + 300
    cv2.rectangle(frame, (doc_x1, doc_y1), (doc_x2, doc_y2), (235, 235, 235), -1)
    cv2.rectangle(frame, (doc_x1, doc_y1), (doc_x2, doc_y2), (180, 180, 180), 2)
    for idx, y in enumerate(range(doc_y1 + 40, doc_y2 - 20, 35)):
        x = doc_x1 + 20
        cv2.putText(
            frame,
            f"P<RUSIVANOV<<IVAN<{idx:04d}<<<<1234567890",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    return frame


def test_capture_frame_from_camera_auto_triggers_without_keypress() -> None:
    clock = _FakeClock()
    detector = FrameStabilityDetector(
        motion_threshold=5.0,
        focus_threshold=80.0,
        stability_window_ms=400,
        warmup_frames=0,
        startup_delay_ms=0,
        clock=clock,
    )
    sharp_frame = _make_sharp_frame()
    fake_camera = MagicMock()
    fake_camera.open.return_value = True

    read_count = 0

    def _read_frame() -> tuple[bool, np.ndarray]:
        nonlocal read_count
        read_count += 1
        if read_count > 1:
            clock.advance_ms(200)
        return True, sharp_frame

    fake_camera.read_frame.side_effect = _read_frame

    with (
        patch("src.adapters.camera_preview_runner.cv2.imshow") as imshow_mock,
        patch("src.adapters.camera_preview_runner.cv2.waitKey", return_value=-1),
        patch("src.adapters.camera_preview_runner.cv2.getWindowProperty", return_value=1.0),
        patch("src.adapters.opencv_camera_adapter.cv2.destroyWindow") as destroy_mock,
    ):
        captured = capture_frame_from_camera(
            camera=fake_camera,
            device_id=0,
            preview=True,
            auto_trigger=True,
            stability_detector=detector,
        )

    assert captured is sharp_frame
    assert read_count == 4
    assert imshow_mock.call_count == 4
    destroy_mock.assert_called_once()
    fake_camera.release.assert_called_once()


def test_cli_passes_auto_trigger_arguments(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    img_path = tmp_path / "cli_auto_trigger.png"
    render_synthetic_passport(img_path)
    frame = cv2.imread(str(img_path))
    assert frame is not None
    captured_batch = [
        BufferedSharpFrame(frame=frame, focus_score=130.0, frame_index=0),
        BufferedSharpFrame(frame=frame, focus_score=140.0, frame_index=1),
        BufferedSharpFrame(frame=frame, focus_score=135.0, frame_index=2),
    ]

    with (
        patch("main.capture_frames_from_camera", return_value=captured_batch) as capture_mock,
        patch.object(
            sys,
            "argv",
            [
                "main.py",
                "--camera",
                "0",
                "--no-llm",
                "--no-auto-trigger",
                "--motion-threshold",
                "3.5",
                "--focus-threshold",
                "120.0",
                "--stability-ms",
                "450",
            ],
        ),
    ):
        assert main() == 0

    parsed = json.loads(capsys.readouterr().out)
    assert parsed["validation"]["is_valid"] is True
    capture_mock.assert_called_once()
    kwargs = capture_mock.call_args.kwargs
    assert kwargs["auto_trigger"] is False
    assert kwargs["motion_threshold"] == 3.5
    assert kwargs["focus_threshold"] == 120.0
    assert kwargs["stability_window_ms"] == 450
    assert kwargs["consensus_frames"] == 4


def test_capture_frames_from_camera_buffers_consecutive_sharp_frames() -> None:
    clock = _FakeClock()
    detector = FrameStabilityDetector(
        motion_threshold=5.0,
        focus_threshold=80.0,
        stability_window_ms=400,
        warmup_frames=0,
        startup_delay_ms=0,
        consensus_frames=3,
        clock=clock,
    )
    sharp_frame = _make_sharp_frame()
    fake_camera = MagicMock()
    fake_camera.open.return_value = True

    read_count = 0

    def _read_frame() -> tuple[bool, np.ndarray]:
        nonlocal read_count
        read_count += 1
        if read_count > 1:
            clock.advance_ms(120)
        return True, sharp_frame

    fake_camera.read_frame.side_effect = _read_frame

    with (
        patch("src.adapters.camera_preview_runner.cv2.imshow"),
        patch("src.adapters.camera_preview_runner.cv2.waitKey", return_value=-1),
        patch("src.adapters.camera_preview_runner.cv2.getWindowProperty", return_value=1.0),
        patch("src.adapters.opencv_camera_adapter.cv2.destroyWindow"),
    ):
        captured = capture_frames_from_camera(
            camera=fake_camera,
            device_id=0,
            preview=True,
            auto_trigger=True,
            stability_detector=detector,
            consensus_frames=3,
        )

    assert captured is not None
    assert len(captured) == 3
    assert all(item.frame is sharp_frame for item in captured)
    assert all(item.focus_score >= 80.0 for item in captured)
    fake_camera.release.assert_called_once()
