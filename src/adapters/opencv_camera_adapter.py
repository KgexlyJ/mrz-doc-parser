from __future__ import annotations

from typing import Any, Optional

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
    collect_manual_burst,
)
from src.adapters.camera_preview_hud import draw_preview_overlay
from src.ports.camera_port import CameraCapturePort

DEFAULT_CAMERA_WIDTH = 1920
DEFAULT_CAMERA_HEIGHT = 1080
DEFAULT_WARMUP_FRAMES = 5
PREVIEW_WINDOW_TITLE = "ID Scanner - Auto-Trigger | SPACE: Capture | ESC: Cancel"


def parse_camera_device_id(raw_device: int | str) -> int | str:
    """Convert numeric string identifiers like '0' into integer device indices."""
    if isinstance(raw_device, int):
        return raw_device
    stripped = raw_device.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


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

        standby_message: Optional[str] = None
        while True:
            ok, frame = camera.read_frame()
            if not ok or frame is None:
                raise RuntimeError(f"Lost frame stream from camera device: {device_id}")

            status = detector.evaluate(frame) if detector is not None else None
            display = draw_preview_overlay(
                frame,
                auto_trigger_status=status,
                motion_threshold=detector.motion_threshold if detector is not None else motion_threshold,
                focus_threshold=detector.focus_threshold if detector is not None else focus_threshold,
                standby_message=standby_message,
            )
            cv2.imshow(window_name, display)

            candidate_frames: Optional[list[BufferedSharpFrame]] = None
            if status is not None and status.triggered:
                if detector is not None and detector.sharp_frames:
                    candidate_frames = detector.sharp_frames
                else:
                    candidate_frames = [
                        BufferedSharpFrame(frame=frame, focus_score=status.focus_score, frame_index=0)
                    ]

            key = cv2.waitKey(1) & 0xFF
            if key in (32, 13) and candidate_frames is None:  # SPACE or ENTER
                if detector is not None and detector.sharp_frames:
                    candidate_frames = detector.sharp_frames
                else:
                    candidate_frames = collect_manual_burst(camera, frame, consensus_frames=consensus_frames)
            if key in (27, ord("q"), ord("Q")):  # ESC or Q
                return None

            if candidate_frames is not None:
                if frame_validator is None:
                    return candidate_frames
                passed, reason = frame_validator(candidate_frames)
                if passed:
                    return candidate_frames
                standby_message = reason or "ICAO 9303 checksum check failed - rescanning"
                if detector is not None:
                    detector.reset()

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    return None
            except cv2.error:
                return None
    finally:
        if preview:
            try:
                cv2.destroyWindow(window_name)
                cv2.waitKey(1)
            except cv2.error:
                pass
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


def list_available_cameras(
    max_index: int = 5,
    camera_factory: Optional[type[OpenCVCameraAdapter]] = None,
) -> list[dict[str, Any]]:
    """Probe local USB/UVC camera indices and return metadata for available devices."""
    factory = camera_factory or OpenCVCameraAdapter
    devices: list[dict[str, Any]] = []
    for idx in range(max(0, max_index)):
        cam = factory()
        try:
            if cam.open(device_id=idx, width=None, height=None):
                width, height = cam.get_resolution()
                devices.append({"device_id": idx, "width": width, "height": height})
        finally:
            cam.release()
    return devices
