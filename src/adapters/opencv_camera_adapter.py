from __future__ import annotations

import contextlib
from typing import Optional

import cv2
import numpy as np

from src.adapters.camera_auto_trigger import (
    DEFAULT_AUTO_TRIGGER_STARTUP_MS,
    DEFAULT_CONSENSUS_FRAMES,
    DEFAULT_FOCUS_THRESHOLD,
    DEFAULT_MOTION_THRESHOLD,
    DEFAULT_STABILITY_WINDOW_MS,
    BufferedSharpFrame,
    FrameStabilityDetector,
)
from src.adapters.camera_burst_capture import (
    FrameValidationCallback,
    capture_headless_until_valid,
)
from src.adapters.camera_device_discovery import (
    list_available_cameras,
    parse_camera_device_id,
)
from src.adapters.camera_preview_hud import draw_preview_overlay
from src.adapters.camera_preview_runner import run_preview_loop
from src.ports.camera_port import CameraCapturePort

DEFAULT_CAMERA_WIDTH = 1920
DEFAULT_CAMERA_HEIGHT = 1080
DEFAULT_WARMUP_FRAMES = 5
PREVIEW_WINDOW_TITLE = "ID Scanner - Auto-Trigger | SPACE: Capture | ESC: Cancel"


class OpenCVCameraAdapter:
    """OpenCV cv2.VideoCapture adapter supporting standard UVC document and web cameras."""

    def __init__(
        self,
        backend: Optional[int] = None,
        fourcc: Optional[str] = "MJPG",
    ) -> None:
        self._backend = backend
        self._fourcc = fourcc
        self._capture: Optional[cv2.VideoCapture] = None

    def __enter__(self) -> OpenCVCameraAdapter:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release()

    def open(
        self,
        device_id: int | str = 0,
        width: Optional[int] = DEFAULT_CAMERA_WIDTH,
        height: Optional[int] = DEFAULT_CAMERA_HEIGHT,
        fps: Optional[int] = None,
    ) -> bool:
        """Open a USB/UVC camera device and apply requested stream settings."""
        self.release()
        normalized_id = parse_camera_device_id(device_id)
        if self._backend is not None:
            capture = cv2.VideoCapture(normalized_id, self._backend)
        else:
            capture = cv2.VideoCapture(normalized_id)

        if not capture or not capture.isOpened():
            if capture:
                capture.release()
            return False

        self._configure_capture(capture, width=width, height=height, fps=fps)
        self._capture = capture
        return self.is_opened()

    def _configure_capture(
        self,
        capture: cv2.VideoCapture,
        width: Optional[int],
        height: Optional[int],
        fps: Optional[int],
    ) -> None:
        if self._fourcc and len(self._fourcc) == 4:
            capture.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*self._fourcc)))
        if width is not None and width > 0:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        if height is not None and height > 0:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        if fps is not None and fps > 0:
            capture.set(cv2.CAP_PROP_FPS, float(fps))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

    def is_opened(self) -> bool:
        """Return True when the underlying VideoCapture handle is open."""
        return self._capture is not None and bool(self._capture.isOpened())

    def read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame from the active camera stream."""
        if not self.is_opened() or self._capture is None:
            return False, None
        ok, frame = self._capture.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return False, None
        return True, frame

    def get_resolution(self) -> tuple[int, int]:
        """Return the active stream resolution as (width, height)."""
        if not self.is_opened() or self._capture is None:
            return 0, 0
        width = int(round(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return max(0, width), max(0, height)

    def release(self) -> None:
        """Release the active VideoCapture handle."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def capture_frames_from_camera(
    camera: CameraCapturePort,
    device_id: int | str = 0,
    width: Optional[int] = DEFAULT_CAMERA_WIDTH,
    height: Optional[int] = DEFAULT_CAMERA_HEIGHT,
    fps: Optional[int] = None,
    preview: bool = True,
    warmup_frames: int = DEFAULT_WARMUP_FRAMES,
    window_name: str = PREVIEW_WINDOW_TITLE,
    auto_trigger: bool = True,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    focus_threshold: float = DEFAULT_FOCUS_THRESHOLD,
    stability_window_ms: int = DEFAULT_STABILITY_WINDOW_MS,
    startup_delay_ms: int = DEFAULT_AUTO_TRIGGER_STARTUP_MS,
    require_document_presence: bool = True,
    stability_detector: Optional[FrameStabilityDetector] = None,
    consensus_frames: int = DEFAULT_CONSENSUS_FRAMES,
    frame_validator: Optional[FrameValidationCallback] = None,
) -> Optional[list[BufferedSharpFrame]]:
    """Capture 1 or more consecutive sharp frames from a UVC camera for consensus parsing."""
    if consensus_frames < 1:
        raise ValueError("consensus_frames must be >= 1")
    if not camera.open(device_id=device_id, width=width, height=height, fps=fps):
        raise RuntimeError(f"Failed to open USB camera device: {device_id}")

    try:
        if not preview:
            return capture_headless_until_valid(
                camera=camera,
                device_id=device_id,
                warmup_frames=warmup_frames,
                consensus_frames=consensus_frames,
                frame_validator=frame_validator,
            )

        detector = stability_detector
        if auto_trigger and detector is None:
            detector = FrameStabilityDetector(
                motion_threshold=motion_threshold,
                focus_threshold=focus_threshold,
                stability_window_ms=stability_window_ms,
                warmup_frames=warmup_frames,
                startup_delay_ms=startup_delay_ms,
                require_document_presence=require_document_presence,
                consensus_frames=consensus_frames,
            )

        return run_preview_loop(
            camera=camera,
            device_id=device_id,
            window_name=window_name,
            detector=detector,
            consensus_frames=consensus_frames,
            motion_threshold=motion_threshold,
            focus_threshold=focus_threshold,
            frame_validator=frame_validator,
        )
    finally:
        if preview:
            with contextlib.suppress(cv2.error):
                cv2.destroyWindow(window_name)
                cv2.waitKey(1)
        camera.release()


def capture_frame_from_camera(
    camera: CameraCapturePort,
    device_id: int | str = 0,
    width: Optional[int] = DEFAULT_CAMERA_WIDTH,
    height: Optional[int] = DEFAULT_CAMERA_HEIGHT,
    fps: Optional[int] = None,
    preview: bool = True,
    warmup_frames: int = DEFAULT_WARMUP_FRAMES,
    window_name: str = PREVIEW_WINDOW_TITLE,
    auto_trigger: bool = True,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    focus_threshold: float = DEFAULT_FOCUS_THRESHOLD,
    stability_window_ms: int = DEFAULT_STABILITY_WINDOW_MS,
    startup_delay_ms: int = DEFAULT_AUTO_TRIGGER_STARTUP_MS,
    require_document_presence: bool = True,
    stability_detector: Optional[FrameStabilityDetector] = None,
    frame_validator: Optional[FrameValidationCallback] = None,
) -> Optional[np.ndarray]:
    """Open a UVC camera, capture a document frame (auto-trigger, manual, or headless), and release."""
    frames = capture_frames_from_camera(
        camera=camera,
        device_id=device_id,
        width=width,
        height=height,
        fps=fps,
        preview=preview,
        warmup_frames=warmup_frames,
        window_name=window_name,
        auto_trigger=auto_trigger,
        motion_threshold=motion_threshold,
        focus_threshold=focus_threshold,
        stability_window_ms=stability_window_ms,
        startup_delay_ms=startup_delay_ms,
        require_document_presence=require_document_presence,
        stability_detector=stability_detector,
        consensus_frames=1,
        frame_validator=frame_validator,
    )
    if not frames:
        return None
    if stability_detector is not None and stability_detector.best_frame is not None:
        return stability_detector.best_frame
    best = max(frames, key=lambda item: item.focus_score)
    return best.frame


__all__ = [
    "DEFAULT_CAMERA_HEIGHT",
    "DEFAULT_CAMERA_WIDTH",
    "DEFAULT_WARMUP_FRAMES",
    "OpenCVCameraAdapter",
    "PREVIEW_WINDOW_TITLE",
    "capture_frame_from_camera",
    "capture_frames_from_camera",
    "draw_preview_overlay",
    "list_available_cameras",
    "parse_camera_device_id",
]
