from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

from src.adapters.camera_auto_trigger import (
    BufferedSharpFrame,
    compute_laplacian_focus,
    extract_guide_roi,
)
from src.ports.camera_port import CameraCapturePort

FrameValidationCallback = Callable[[list[BufferedSharpFrame]], tuple[bool, Optional[str]]]


def score_frame_focus(frame: np.ndarray) -> float:
    """Compute Laplacian focus score on the framing ROI of a raw BGR frame."""
    roi = extract_guide_roi(frame)
    gray = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return compute_laplacian_focus(gray)


def capture_headless_frames(
    camera: CameraCapturePort,
    device_id: int | str,
    warmup_frames: int,
    consensus_frames: int,
) -> list[BufferedSharpFrame]:
    """Read warmup frames then collect up to consensus_frames consecutive frames headlessly."""
    discard_count = max(0, warmup_frames - 1)
    last_warmup: Optional[np.ndarray] = None
    for _ in range(discard_count):
        ok, frame = camera.read_frame()
        if ok and frame is not None:
            last_warmup = frame

    captured: list[BufferedSharpFrame] = []
    for idx in range(max(1, consensus_frames)):
        ok, frame = camera.read_frame()
        if ok and frame is not None:
            captured.append(
                BufferedSharpFrame(
                    frame=frame,
                    focus_score=score_frame_focus(frame),
                    frame_index=discard_count + idx,
                )
            )

    if not captured and last_warmup is not None:
        captured.append(
            BufferedSharpFrame(
                frame=last_warmup,
                focus_score=score_frame_focus(last_warmup),
                frame_index=max(0, discard_count - 1),
            )
        )

    if not captured:
        raise RuntimeError(f"Camera device {device_id} opened, but returned no valid frames")
    return captured


def collect_manual_burst(
    camera: CameraCapturePort,
    first_frame: np.ndarray,
    consensus_frames: int,
) -> list[BufferedSharpFrame]:
    """Collect the triggered manual frame plus optional consecutive burst frames."""
    burst = [
        BufferedSharpFrame(
            frame=first_frame,
            focus_score=score_frame_focus(first_frame),
            frame_index=0,
        )
    ]
    for idx in range(1, max(1, consensus_frames)):
        ok, extra_frame = camera.read_frame()
        if not ok or extra_frame is None:
            break
        burst.append(
            BufferedSharpFrame(
                frame=extra_frame,
                focus_score=score_frame_focus(extra_frame),
                frame_index=idx,
            )
        )
    return burst


def capture_headless_until_valid(
    camera: CameraCapturePort,
    device_id: int | str,
    warmup_frames: int,
    consensus_frames: int,
    frame_validator: Optional[FrameValidationCallback] = None,
) -> list[BufferedSharpFrame]:
    """Keep headless camera stream open until captured frames satisfy frame_validator."""
    current_warmup = warmup_frames
    while True:
        captured = capture_headless_frames(
            camera=camera,
            device_id=device_id,
            warmup_frames=current_warmup,
            consensus_frames=consensus_frames,
        )
        if frame_validator is None:
            return captured
        passed, _ = frame_validator(captured)
        if passed:
            return captured
        current_warmup = 1
