from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from main import main
from src.adapters.camera_auto_trigger import BufferedSharpFrame
from src.adapters.opencv_camera_adapter import capture_frames_from_camera

from tests.document_renderer import render_synthetic_passport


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
