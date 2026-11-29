from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from main import main
from src.adapters.camera_auto_trigger import (
    FrameStabilityDetector,
    compute_laplacian_focus,
    compute_motion_score,
    extract_guide_roi,
)
from src.adapters.opencv_camera_adapter import (
    BufferedSharpFrame,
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


def test_laplacian_focus_and_motion_metrics() -> None:
    sharp = _make_sharp_frame()
    blurry = cv2.GaussianBlur(sharp, (21, 21), 8.0)
    shifted = _make_sharp_frame(seed_offset=25)

    sharp_roi = cv2.cvtColor(extract_guide_roi(sharp), cv2.COLOR_BGR2GRAY)
    blurry_roi = cv2.cvtColor(extract_guide_roi(blurry), cv2.COLOR_BGR2GRAY)
    shifted_roi = cv2.cvtColor(extract_guide_roi(shifted), cv2.COLOR_BGR2GRAY)

    sharp_score = compute_laplacian_focus(sharp_roi)
    blurry_score = compute_laplacian_focus(blurry_roi)
    assert sharp_score > 100.0
    assert blurry_score < 20.0
    assert sharp_score > blurry_score * 5

    still_motion = compute_motion_score(
        cv2.GaussianBlur(sharp_roi, (5, 5), 0),
        cv2.GaussianBlur(sharp_roi, (5, 5), 0),
    )
    moved_motion = compute_motion_score(
        cv2.GaussianBlur(sharp_roi, (5, 5), 0),
        cv2.GaussianBlur(shifted_roi, (5, 5), 0),
    )
    assert still_motion == 0.0
    assert moved_motion > 5.0


def test_stability_detector_triggers_after_400ms_and_selects_sharpest_frame() -> None:
    clock = _FakeClock()
    detector = FrameStabilityDetector(
        motion_threshold=5.0,
        focus_threshold=80.0,
        stability_window_ms=400,
        warmup_frames=0,
        startup_delay_ms=0,
        clock=clock,
    )

    sharp_1 = _make_sharp_frame()
    # Slightly softer (still sharp above threshold) for comparison of best_frame selection
    sharp_2 = cv2.GaussianBlur(sharp_1, (3, 3), 0.5)

    # Frame 1: no previous frame -> motion is infinite, cannot trigger yet
    s1 = detector.evaluate(sharp_1)
    assert s1.is_motion_stable is False
    assert s1.is_focused is True
    assert s1.triggered is False
    assert s1.stable_elapsed_ms == 0

    # Frame 2 (t = 0 ms of stable window)
    clock.advance_ms(50)
    s2 = detector.evaluate(sharp_2)
    assert s2.is_motion_stable is True
    assert s2.is_focused is True
    assert s2.stable_elapsed_ms == 0
    assert s2.triggered is False

    # Frame 3 (t = 200 ms): still stabilizing
    clock.advance_ms(200)
    s3 = detector.evaluate(sharp_1)
    assert s3.stable_elapsed_ms == 200
    assert s3.triggered is False

    # Frame 4 (t = 400 ms): triggers and keeps sharpest frame (sharp_1) + sharp buffer
    clock.advance_ms(200)
    s4 = detector.evaluate(sharp_2)
    assert s4.stable_elapsed_ms == 400
    assert s4.triggered is True
    assert detector.best_frame is sharp_1
    assert len(detector.sharp_frames) == 3
    assert s4.buffered_sharp_frames == 3


def test_stability_detector_resets_on_motion_blur_and_respects_warmup() -> None:
    clock = _FakeClock()
    detector = FrameStabilityDetector(
        motion_threshold=3.0,
        focus_threshold=80.0,
        stability_window_ms=400,
        warmup_frames=2,
        startup_delay_ms=500,
        clock=clock,
    )
    sharp = _make_sharp_frame()
    moved = _make_sharp_frame(seed_offset=35)
    blurry = cv2.GaussianBlur(sharp, (21, 21), 8.0)

    # During warmup_frames and startup_delay_ms (0ms, 200ms) -> warming up
    assert detector.evaluate(sharp).is_warming_up is True
    clock.advance_ms(200)
    assert detector.evaluate(sharp).is_warming_up is True

    # Past warmup frames (2) and past startup_delay_ms (500ms)
    clock.advance_ms(350)
    st = detector.evaluate(sharp)
    assert st.is_warming_up is False
    assert st.triggered is False

    clock.advance_ms(300)
    assert detector.evaluate(sharp).stable_elapsed_ms == 300

    # Sudden motion resets timer to 0
    clock.advance_ms(50)
    st_moved = detector.evaluate(moved)
    assert st_moved.is_motion_stable is False
    assert st_moved.stable_elapsed_ms == 0
    assert st_moved.triggered is False

    # Re-stabilize then blur -> resets timer to 0
    clock.advance_ms(50)
    assert detector.evaluate(moved).stable_elapsed_ms == 0
    clock.advance_ms(250)
    assert detector.evaluate(moved).stable_elapsed_ms == 250
    clock.advance_ms(50)
    st_blur = detector.evaluate(blurry)
    assert st_blur.is_focused is False
    assert st_blur.stable_elapsed_ms == 0
    assert st_blur.triggered is False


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
        patch("src.adapters.opencv_camera_adapter.cv2.imshow") as imshow_mock,
        patch("src.adapters.opencv_camera_adapter.cv2.waitKey", return_value=-1),
        patch("src.adapters.opencv_camera_adapter.cv2.getWindowProperty", return_value=1.0),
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
    assert read_count == 4  # frame1 (no prev), frame2 (t=0), frame3 (t=200), frame4 (t=400 -> trigger)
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
        patch("src.adapters.opencv_camera_adapter.cv2.imshow"),
        patch("src.adapters.opencv_camera_adapter.cv2.waitKey", return_value=-1),
        patch("src.adapters.opencv_camera_adapter.cv2.getWindowProperty", return_value=1.0),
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
