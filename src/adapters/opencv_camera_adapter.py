from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import numpy as np

from src.adapters.camera_auto_trigger import (
    DEFAULT_AUTO_TRIGGER_STARTUP_MS,
    DEFAULT_FOCUS_THRESHOLD,
    DEFAULT_MOTION_THRESHOLD,
    DEFAULT_STABILITY_WINDOW_MS,
    ROI_MARGIN_X_RATIO,
    ROI_MARGIN_Y_RATIO,
    AutoTriggerStatus,
    FrameStabilityDetector,
)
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


def _draw_auto_trigger_hud(
    display: np.ndarray,
    status: AutoTriggerStatus,
    motion_threshold: float,
    focus_threshold: float,
) -> tuple[int, int, int]:
    """Render live motion/focus metrics and stability progress bar on preview frame."""
    h, w = display.shape[:2]
    motion_str = f"{status.motion_score:.1f}" if math.isfinite(status.motion_score) else "--"
    metrics_text = (
        f"Focus: {status.focus_score:.0f} (min {focus_threshold:.0f}) | "
        f"Motion: {motion_str} (max {motion_threshold:.1f})"
    )

    if status.is_warming_up:
        guide_color = (0, 215, 255)
        state_text = "Auto-Trigger: Position passport inside frame..."
    elif not status.is_document_present:
        guide_color = (0, 165, 255)
        state_text = "Document Gate: Place ID/Passport in frame (>20%, AR ~1.4/1.58)"
    elif status.is_motion_stable and status.is_focused:
        guide_color = (0, 255, 0)
        state_text = f"Auto-Trigger: Hold steady ({status.stable_elapsed_ms}/{status.stability_window_ms} ms)"
    elif not status.is_focused and not status.is_motion_stable:
        guide_color = (0, 140, 255)
        state_text = "Auto-Trigger: Hold steady & focus document"
    elif not status.is_focused:
        guide_color = (0, 140, 255)
        state_text = "Auto-Trigger: Out of focus (adjust distance/light)"
    else:
        guide_color = (0, 140, 255)
        state_text = "Auto-Trigger: Motion detected (hold still)"

    if status.is_document_present:
        fmt = status.document_format_hint or "DOC"
        ar_str = f"{status.document_aspect_ratio:.2f}" if status.document_aspect_ratio else "--"
        doc_info = f"Doc: {fmt} ({status.document_area_ratio * 100:.0f}%, AR {ar_str})"
    else:
        reason = status.document_rejection_reason or "missing"
        doc_info = f"Doc: None ({reason})"
    metrics_text = f"{metrics_text} | {doc_info}"

    bar_x1, bar_x2 = 20, min(w - 20, 380)
    bar_y1, bar_y2 = max(10, h - 68), max(22, h - 56)
    cv2.rectangle(display, (bar_x1, bar_y1), (bar_x2, bar_y2), (80, 80, 80), 1)
    if status.stability_window_ms > 0 and status.stable_elapsed_ms > 0:
        ratio = min(1.0, status.stable_elapsed_ms / float(status.stability_window_ms))
        fill_x = bar_x1 + int((bar_x2 - bar_x1) * ratio)
        cv2.rectangle(display, (bar_x1, bar_y1), (fill_x, bar_y2), (0, 255, 0), -1)

    cv2.putText(
        display,
        state_text,
        (20, max(36, h - 32)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        guide_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        metrics_text,
        (20, max(54, h - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return guide_color


def _draw_preview_overlay(
    frame: np.ndarray,
    auto_trigger_status: Optional[AutoTriggerStatus] = None,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    focus_threshold: float = DEFAULT_FOCUS_THRESHOLD,
) -> np.ndarray:
    """Create a display copy with framing guide, auto-trigger HUD, and hotkey hints."""
    display = frame.copy()
    h, w = display.shape[:2]

    guide_color = (0, 220, 120)
    if auto_trigger_status is not None:
        guide_color = _draw_auto_trigger_hud(
            display,
            status=auto_trigger_status,
            motion_threshold=motion_threshold,
            focus_threshold=focus_threshold,
        )

    margin_x = int(w * ROI_MARGIN_X_RATIO)
    margin_y = int(h * ROI_MARGIN_Y_RATIO)
    cv2.rectangle(display, (margin_x, margin_y), (w - margin_x, h - margin_y), guide_color, 2)

    if auto_trigger_status is not None and auto_trigger_status.document_contour_points:
        contour_pts = np.array(auto_trigger_status.document_contour_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(display, [contour_pts], isClosed=True, color=(0, 255, 0), thickness=2)

    mrz_y = int(h * 0.65)
    cv2.line(display, (margin_x, mrz_y), (w - margin_x, mrz_y), (0, 180, 255), 1)
    cv2.putText(
        display,
        "Place document inside frame | SPACE/ENTER: Capture | ESC/Q: Cancel",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 160),
        2,
        cv2.LINE_AA,
    )
    return display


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
) -> Optional[np.ndarray]:
    """Open a UVC camera, capture a document frame (auto-trigger, manual, or headless), and release."""
    if not camera.open(device_id=device_id, width=width, height=height, fps=fps):
        raise RuntimeError(f"Failed to open USB camera device: {device_id}")

    try:
        if not preview:
            last_frame: Optional[np.ndarray] = None
            attempts = max(1, warmup_frames)
            for _ in range(attempts):
                ok, frame = camera.read_frame()
                if ok and frame is not None:
                    last_frame = frame
            if last_frame is None:
                raise RuntimeError(f"Camera device {device_id} opened, but returned no valid frames")
            return last_frame

        detector = stability_detector
        if auto_trigger and detector is None:
            detector = FrameStabilityDetector(
                motion_threshold=motion_threshold,
                focus_threshold=focus_threshold,
                stability_window_ms=stability_window_ms,
                warmup_frames=warmup_frames,
                startup_delay_ms=startup_delay_ms,
                require_document_presence=require_document_presence,
            )

        while True:
            ok, frame = camera.read_frame()
            if not ok or frame is None:
                raise RuntimeError(f"Lost frame stream from camera device: {device_id}")

            status = detector.evaluate(frame) if detector is not None else None
            display = _draw_preview_overlay(
                frame,
                auto_trigger_status=status,
                motion_threshold=detector.motion_threshold if detector is not None else motion_threshold,
                focus_threshold=detector.focus_threshold if detector is not None else focus_threshold,
            )
            cv2.imshow(window_name, display)
            if status is not None and status.triggered:
                return detector.best_frame if detector and detector.best_frame is not None else frame

            key = cv2.waitKey(1) & 0xFF
            if key in (32, 13):  # SPACE or ENTER
                return frame
            if key in (27, ord("q"), ord("Q")):  # ESC or Q
                return None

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
