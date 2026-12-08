from __future__ import annotations

import contextlib
import sys
from typing import Any, Optional

import cv2
import numpy as np

from src.adapters.camera_auto_trigger import BufferedSharpFrame, FrameStabilityDetector
from src.adapters.camera_burst_capture import FrameValidationCallback, collect_manual_burst
from src.adapters.camera_preview_hud import draw_preview_overlay
from src.ports.camera_port import CameraCapturePort


def resolve_candidate_frames(
    status: Any,
    detector: Optional[FrameStabilityDetector],
    key: int,
    frame: np.ndarray,
    camera: CameraCapturePort,
    consensus_frames: int,
) -> Optional[list[BufferedSharpFrame]]:
    """Determine whether auto-trigger or manual trigger produced a candidate frame batch."""
    if status is not None and status.triggered:
        if detector is not None and detector.sharp_frames:
            return detector.sharp_frames
        return [BufferedSharpFrame(frame=frame, focus_score=status.focus_score, frame_index=0)]

    if key in (32, 13):  # SPACE or ENTER
        if detector is not None and detector.sharp_frames:
            return detector.sharp_frames
        return collect_manual_burst(camera, frame, consensus_frames=consensus_frames)

    return None


def run_preview_loop(
    camera: CameraCapturePort,
    device_id: int | str,
    window_name: str,
    detector: Optional[FrameStabilityDetector],
    consensus_frames: int,
    motion_threshold: float,
    focus_threshold: float,
    frame_validator: Optional[FrameValidationCallback],
) -> Optional[list[BufferedSharpFrame]]:
    """Execute preview render loop until a validated document frame burst or cancel signal."""
    standby_message: Optional[str] = None
    adapter_mod = sys.modules.get("src.adapters.opencv_camera_adapter")
    cv2_target = getattr(adapter_mod, "cv2", cv2) if adapter_mod is not None else cv2
    overlay_fn = (
        getattr(adapter_mod, "draw_preview_overlay", draw_preview_overlay)
        if adapter_mod is not None
        else draw_preview_overlay
    )

    while True:
        ok, frame = camera.read_frame()
        if not ok or frame is None:
            raise RuntimeError(f"Lost frame stream from camera device: {device_id}")

        status = detector.evaluate(frame) if detector is not None else None
        display = overlay_fn(
            frame,
            auto_trigger_status=status,
            motion_threshold=detector.motion_threshold if detector is not None else motion_threshold,
            focus_threshold=detector.focus_threshold if detector is not None else focus_threshold,
            standby_message=standby_message,
        )
        cv2_target.imshow(window_name, display)

        key = cv2_target.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):  # ESC or Q
            return None

        candidates = resolve_candidate_frames(
            status=status,
            detector=detector,
            key=key,
            frame=frame,
            camera=camera,
            consensus_frames=consensus_frames,
        )
        if candidates is not None:
            if frame_validator is None:
                return candidates
            passed, reason = frame_validator(candidates)
            if passed:
                return candidates
            standby_message = reason or "ICAO 9303 checksum check failed - rescanning"
            if detector is not None:
                detector.reset()

        with contextlib.suppress(cv2_target.error if hasattr(cv2_target, "error") else Exception):
            if cv2_target.getWindowProperty(window_name, cv2_target.WND_PROP_VISIBLE) < 1:
                return None
