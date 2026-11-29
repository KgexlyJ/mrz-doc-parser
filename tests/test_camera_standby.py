from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from main import build_default_pipeline, main
from src.adapters.camera_auto_trigger import BufferedSharpFrame, FrameStabilityDetector
from src.adapters.opencv_camera_adapter import capture_frames_from_camera
from src.application.camera_standby import StrictChecksumGate
from src.domain.field_validator import describe_checksum_gate_failure, passes_strict_icao_checksums
from src.domain.schemas import MRZData

from tests.document_renderer import render_synthetic_passport


class _FakeClock:
    def __init__(self, start: float = 10.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: int) -> None:
        self.now += ms / 1000.0


def _make_sharp_doc_frame() -> np.ndarray:
    frame = np.full((480, 640, 3), 45, dtype=np.uint8)
    cv2.rectangle(frame, (90, 90), (510, 390), (235, 235, 235), -1)
    cv2.rectangle(frame, (90, 90), (510, 390), (180, 180, 180), 2)
    for idx, y in enumerate(range(130, 370, 35)):
        cv2.putText(
            frame,
            f"P<RUSIVANOV<<IVAN<{idx:04d}<<<<1234567890",
            (110, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    return frame


def test_passes_strict_icao_checksums_and_failure_reasons() -> None:
    assert passes_strict_icao_checksums(None) is False
    assert "MRZ not detected" in describe_checksum_gate_failure(None)

    partial = MRZData(
        format="TD3",
        checksums_valid=True,
        checksum_details={"document_number": True, "optional_data": False, "composite": True},
    )
    assert passes_strict_icao_checksums(partial) is False
    assert "optional_data" in describe_checksum_gate_failure(partial)

    failed = MRZData(
        format="TD3",
        checksums_valid=False,
        checksum_details={"document_number": False, "date_of_birth": True, "composite": False},
    )
    assert passes_strict_icao_checksums(failed) is False
    reason = describe_checksum_gate_failure(failed)
    assert "document_number" in reason
    assert "composite" in reason

    valid = MRZData(
        format="TD3",
        checksums_valid=True,
        checksum_details={
            "document_number": True,
            "date_of_birth": True,
            "expiry_date": True,
            "optional_data": True,
            "composite": True,
        },
    )
    assert passes_strict_icao_checksums(valid) is True


def test_strict_checksum_gate_rejects_blank_then_accepts_valid_passport(tmp_path: Path) -> None:
    passport_path = tmp_path / "valid_passport.png"
    render_synthetic_passport(passport_path)
    valid_frame = cv2.imread(str(passport_path))
    assert valid_frame is not None
    blank_frame = np.full((480, 640, 3), 230, dtype=np.uint8)

    rejections: list[tuple[int, str]] = []
    gate = StrictChecksumGate(
        pipeline=build_default_pipeline(),
        source_label="camera:0",
        use_llm=False,
        on_reject=lambda attempt, msg: rejections.append((attempt, msg)),
    )

    attempt1 = gate.evaluate_images([blank_frame, blank_frame], focus_scores=[100.0, 105.0])
    assert attempt1.passed is False
    assert attempt1.reason is not None
    assert gate.last_valid_result is None
    assert len(rejections) == 1
    assert rejections[0][0] == 1

    attempt2 = gate.evaluate_images([valid_frame, valid_frame], focus_scores=[120.0, 125.0])
    assert attempt2.passed is True
    assert attempt2.reason is None
    assert gate.last_valid_result is attempt2.result
    assert attempt2.result.mrz is not None
    assert attempt2.result.mrz.checksums_valid is True
    assert gate.attempts == 2


def test_strict_checksum_gate_handles_pipeline_exception() -> None:
    failing_pipeline = MagicMock()
    failing_pipeline.parse_frame.side_effect = RuntimeError("OCR crash")
    rejections: list[tuple[int, str]] = []
    gate = StrictChecksumGate(
        pipeline=failing_pipeline,
        source_label="camera:0",
        on_reject=lambda attempt, msg: rejections.append((attempt, msg)),
    )

    attempt = gate.evaluate_images([np.zeros((100, 100, 3), dtype=np.uint8)])
    assert attempt.passed is False
    assert attempt.reason is not None and "OCR error" in attempt.reason
    assert len(rejections) == 1
    assert gate.last_valid_result is None


def test_preview_standby_loop_never_terminates_stream_until_checksums_pass() -> None:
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
    sharp_frame = _make_sharp_doc_frame()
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

    validation_calls = 0

    def _validator(batch: list[BufferedSharpFrame]) -> tuple[bool, str | None]:
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 1:
            return False, "ICAO checksum failed (composite) - rescanning"
        return True, None

    standby_messages_seen: list[str | None] = []

    def _capture_hud(*args, **kwargs):
        standby_messages_seen.append(kwargs.get("standby_message"))
        return sharp_frame

    with (
        patch("src.adapters.opencv_camera_adapter.draw_preview_overlay", side_effect=_capture_hud),
        patch("src.adapters.opencv_camera_adapter.cv2.imshow"),
        patch("src.adapters.opencv_camera_adapter.cv2.waitKey", return_value=-1),
        patch("src.adapters.opencv_camera_adapter.cv2.getWindowProperty", return_value=1.0),
        patch("src.adapters.opencv_camera_adapter.cv2.destroyWindow") as destroy_mock,
    ):
        captured = capture_frames_from_camera(
            camera=fake_camera,
            device_id=0,
            preview=True,
            auto_trigger=True,
            stability_detector=detector,
            consensus_frames=3,
            frame_validator=_validator,
        )

    assert captured is not None
    assert len(captured) == 3
    assert validation_calls == 2
    fake_camera.open.assert_called_once()
    fake_camera.release.assert_called_once()
    destroy_mock.assert_called_once()
    assert "ICAO checksum failed (composite) - rescanning" in standby_messages_seen


def test_manual_preview_standby_loop_allows_cancel_after_rejected_scan() -> None:
    raw_frame = _make_sharp_doc_frame()
    fake_camera = MagicMock()
    fake_camera.open.return_value = True
    fake_camera.read_frame.return_value = (True, raw_frame)

    validator = MagicMock(return_value=(False, "MRZ not detected"))

    with (
        patch("src.adapters.opencv_camera_adapter.cv2.imshow"),
        patch("src.adapters.opencv_camera_adapter.cv2.waitKey", side_effect=[32, 27, 1]),
        patch("src.adapters.opencv_camera_adapter.cv2.getWindowProperty", return_value=1.0),
        patch("src.adapters.opencv_camera_adapter.cv2.destroyWindow"),
    ):
        cancelled = capture_frames_from_camera(
            camera=fake_camera,
            device_id=0,
            preview=True,
            auto_trigger=False,
            consensus_frames=1,
            frame_validator=validator,
        )

    assert cancelled is None
    validator.assert_called_once()
    fake_camera.open.assert_called_once()
    fake_camera.release.assert_called_once()


def test_headless_standby_loop_keeps_stream_alive_until_valid_batch() -> None:
    bad_frame = np.full((240, 320, 3), 20, dtype=np.uint8)
    good_frame = np.full((240, 320, 3), 220, dtype=np.uint8)

    fake_camera = MagicMock()
    fake_camera.open.return_value = True
    fake_camera.read_frame.side_effect = [
        (True, bad_frame),
        (True, bad_frame),
        (True, good_frame),
        (True, good_frame),
    ]

    attempts = 0

    def _validator(batch: list[BufferedSharpFrame]) -> tuple[bool, str | None]:
        nonlocal attempts
        attempts += 1
        if int(batch[0].frame[0, 0, 0]) < 100:
            return False, "Invalid OCR"
        return True, None

    captured = capture_frames_from_camera(
        camera=fake_camera,
        device_id=0,
        preview=False,
        warmup_frames=1,
        consensus_frames=2,
        frame_validator=_validator,
    )

    assert captured is not None
    assert len(captured) == 2
    assert attempts == 2
    assert int(captured[0].frame[0, 0, 0]) == 220
    fake_camera.open.assert_called_once()
    fake_camera.release.assert_called_once()


def test_cli_camera_continuous_standby_loop_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    passport_path = tmp_path / "e2e_passport.png"
    render_synthetic_passport(passport_path)
    valid_frame = cv2.imread(str(passport_path))
    assert valid_frame is not None
    blank_frame = np.full_like(valid_frame, 235)

    fake_camera = MagicMock()
    fake_camera.open.return_value = True
    fake_camera.read_frame.side_effect = [
        *([(True, blank_frame)] * 6),
        (True, valid_frame),
        (True, valid_frame),
    ]

    with (
        patch("main.OpenCVCameraAdapter", return_value=fake_camera),
        patch.object(
            sys,
            "argv",
            ["main.py", "--camera", "0", "--no-preview", "--no-llm", "--consensus-frames", "2"],
        ),
    ):
        assert main() == 0

    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["mrz"]["checksums_valid"] is True
    assert parsed["fields"]["surname"] == "IVANOV"
    assert "[Standby #1]" in captured.err
    fake_camera.open.assert_called_once()
    fake_camera.release.assert_called_once()


def test_cli_no_strict_checksum_exits_after_first_attempt(
    capsys: pytest.CaptureFixture[str],
) -> None:
    blank_frame = np.full((300, 400, 3), 235, dtype=np.uint8)
    fake_camera = MagicMock()
    fake_camera.open.return_value = True
    fake_camera.read_frame.return_value = (True, blank_frame)

    with (
        patch("main.OpenCVCameraAdapter", return_value=fake_camera),
        patch.object(
            sys,
            "argv",
            [
                "main.py",
                "--camera",
                "0",
                "--no-preview",
                "--no-llm",
                "--consensus-frames",
                "1",
                "--no-strict-checksum",
            ],
        ),
    ):
        assert main() == 0

    parsed = json.loads(capsys.readouterr().out)
    assert parsed["validation"]["is_valid"] is False
    fake_camera.open.assert_called_once()
    fake_camera.release.assert_called_once()
