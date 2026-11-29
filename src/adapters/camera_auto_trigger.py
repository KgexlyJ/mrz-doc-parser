from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from src.adapters.document_presence_gate import (
    DEFAULT_MAX_DOCUMENT_AREA_RATIO,
    DEFAULT_MAX_DOCUMENT_ASPECT_RATIO,
    DEFAULT_MIN_DOCUMENT_AREA_RATIO,
    DEFAULT_MIN_DOCUMENT_ASPECT_RATIO,
    DocumentPresenceResult,
    validate_document_presence,
)

ROI_MARGIN_X_RATIO = 0.08
ROI_MARGIN_Y_RATIO = 0.10

DEFAULT_MOTION_THRESHOLD = 8.0
DEFAULT_FOCUS_THRESHOLD = 50.0
DEFAULT_STABILITY_WINDOW_MS = 400
DEFAULT_AUTO_TRIGGER_STARTUP_MS = 800
DEFAULT_CONSENSUS_FRAMES = 4
_METRIC_MAX_WIDTH = 640


@dataclass(frozen=True)
class BufferedSharpFrame:
    """Sharp, motion-stable frame captured during the auto-trigger stability window."""

    frame: np.ndarray
    focus_score: float
    frame_index: int


@dataclass(frozen=True)
class AutoTriggerStatus:
    """Snapshot of frame motion, focus quality, document gate, and stability progress."""

    motion_score: float
    focus_score: float
    is_motion_stable: bool
    is_focused: bool
    stable_elapsed_ms: int
    stability_window_ms: int
    triggered: bool
    is_warming_up: bool
    is_document_present: bool = True
    document_area_ratio: float = 0.0
    document_aspect_ratio: Optional[float] = None
    document_format_hint: Optional[str] = None
    document_rejection_reason: Optional[str] = None
    document_contour_points: Optional[tuple[tuple[int, int], ...]] = None
    buffered_sharp_frames: int = 0


def extract_guide_roi(frame: np.ndarray) -> np.ndarray:
    """Extract the central document framing region matching the preview overlay."""
    if frame is None or frame.ndim < 2 or frame.size == 0:
        raise ValueError("Input frame is empty")

    h, w = frame.shape[:2]
    margin_x = int(w * ROI_MARGIN_X_RATIO)
    margin_y = int(h * ROI_MARGIN_Y_RATIO)
    if (w - 2 * margin_x) < 8 or (h - 2 * margin_y) < 8:
        return frame
    return frame[margin_y : h - margin_y, margin_x : w - margin_x]


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _downscale_for_metrics(gray: np.ndarray, max_width: int = _METRIC_MAX_WIDTH) -> np.ndarray:
    """Normalize high-res frames to ~640px width so Laplacian focus and motion scale consistently."""
    h, w = gray.shape[:2]
    if w <= max_width or w == 0 or h == 0:
        return gray
    scale = max_width / float(w)
    return cv2.resize(gray, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def compute_laplacian_focus(gray_roi: np.ndarray) -> float:
    """Compute Laplacian variance as a fast CPU-only focus sharpness metric."""
    if gray_roi.size == 0:
        return 0.0
    laplacian = cv2.Laplacian(gray_roi, cv2.CV_64F)
    return float(laplacian.var())


def compute_motion_score(
    prev_gray_blurred: np.ndarray,
    curr_gray_blurred: np.ndarray,
) -> float:
    """Compute mean absolute frame-to-frame pixel difference inside the ROI."""
    if prev_gray_blurred.shape != curr_gray_blurred.shape or curr_gray_blurred.size == 0:
        return math.inf
    diff = cv2.absdiff(prev_gray_blurred, curr_gray_blurred)
    return float(np.mean(diff))


class FrameStabilityDetector:
    """Zero-click auto-trigger combining motion, focus, and document presence over a time window."""

    def __init__(
        self,
        motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
        focus_threshold: float = DEFAULT_FOCUS_THRESHOLD,
        stability_window_ms: int = DEFAULT_STABILITY_WINDOW_MS,
        warmup_frames: int = 5,
        startup_delay_ms: int = 0,
        clock: Optional[Callable[[], float]] = None,
        require_document_presence: bool = True,
        min_document_area_ratio: float = DEFAULT_MIN_DOCUMENT_AREA_RATIO,
        max_document_area_ratio: float = DEFAULT_MAX_DOCUMENT_AREA_RATIO,
        min_document_aspect_ratio: float = DEFAULT_MIN_DOCUMENT_ASPECT_RATIO,
        max_document_aspect_ratio: float = DEFAULT_MAX_DOCUMENT_ASPECT_RATIO,
        consensus_frames: int = DEFAULT_CONSENSUS_FRAMES,
    ) -> None:
        if motion_threshold < 0:
            raise ValueError("motion_threshold must be non-negative")
        if focus_threshold < 0:
            raise ValueError("focus_threshold must be non-negative")
        if stability_window_ms < 0:
            raise ValueError("stability_window_ms must be non-negative")
        if warmup_frames < 0:
            raise ValueError("warmup_frames must be non-negative")
        if startup_delay_ms < 0:
            raise ValueError("startup_delay_ms must be non-negative")
        if consensus_frames < 1:
            raise ValueError("consensus_frames must be >= 1")

        self.motion_threshold = float(motion_threshold)
        self.focus_threshold = float(focus_threshold)
        self.stability_window_ms = int(stability_window_ms)
        self.warmup_frames = int(warmup_frames)
        self.startup_delay_ms = int(startup_delay_ms)
        self.consensus_frames = int(consensus_frames)
        self._clock: Callable[[], float] = clock or time.monotonic
        self.require_document_presence = bool(require_document_presence)
        self.min_document_area_ratio = float(min_document_area_ratio)
        self.max_document_area_ratio = float(max_document_area_ratio)
        self.min_document_aspect_ratio = float(min_document_aspect_ratio)
        self.max_document_aspect_ratio = float(max_document_aspect_ratio)

        self._prev_gray_blurred: Optional[np.ndarray] = None
        self._frames_seen: int = 0
        self._started_at: Optional[float] = None
        self._stable_since: Optional[float] = None
        self._best_frame: Optional[np.ndarray] = None
        self._best_focus: float = -1.0
        self._sharp_buffer: deque[BufferedSharpFrame] = deque(maxlen=self.consensus_frames)

    @property
    def best_frame(self) -> Optional[np.ndarray]:
        """Return the sharpest frame observed within the current stability window."""
        return self._best_frame

    @property
    def sharp_frames(self) -> list[BufferedSharpFrame]:
        """Return consecutive sharp frames accumulated within the current stability window."""
        return list(self._sharp_buffer)

    def reset(self) -> None:
        """Reset all accumulated frame history and stability timers."""
        self._prev_gray_blurred = None
        self._frames_seen = 0
        self._started_at = None
        self._stable_since = None
        self._best_frame = None
        self._best_focus = -1.0
        self._sharp_buffer.clear()

    def _reset_stability_window(self) -> None:
        self._stable_since = None
        self._best_frame = None
        self._best_focus = -1.0
        self._sharp_buffer.clear()

    def evaluate(self, frame: np.ndarray) -> AutoTriggerStatus:
        """Evaluate a raw BGR frame and return updated stability and trigger status."""
        now = self._clock()
        if self._started_at is None:
            self._started_at = now
        self._frames_seen += 1

        roi = extract_guide_roi(frame)
        gray_roi = _downscale_for_metrics(_to_grayscale(roi))
        focus_score = compute_laplacian_focus(gray_roi)

        blurred_gray = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        if self._prev_gray_blurred is None:
            motion_score = math.inf
        else:
            motion_score = compute_motion_score(self._prev_gray_blurred, blurred_gray)
        self._prev_gray_blurred = blurred_gray

        is_motion_stable = math.isfinite(motion_score) and motion_score <= self.motion_threshold
        is_focused = focus_score >= self.focus_threshold

        if self.require_document_presence:
            doc_presence = validate_document_presence(
                frame,
                min_area_ratio=self.min_document_area_ratio,
                max_area_ratio=self.max_document_area_ratio,
                min_aspect_ratio=self.min_document_aspect_ratio,
                max_aspect_ratio=self.max_document_aspect_ratio,
            )
        else:
            doc_presence = DocumentPresenceResult(
                is_present=True,
                area_ratio=1.0,
                aspect_ratio=None,
                document_format_hint=None,
                bounding_box=None,
                contour_points=None,
                rejection_reason=None,
            )

        startup_elapsed_ms = (now - self._started_at) * 1000.0
        is_warming_up = self._frames_seen <= self.warmup_frames or startup_elapsed_ms < self.startup_delay_ms

        if is_warming_up:
            self._reset_stability_window()
            return AutoTriggerStatus(
                motion_score=motion_score,
                focus_score=focus_score,
                is_motion_stable=is_motion_stable,
                is_focused=is_focused,
                stable_elapsed_ms=0,
                stability_window_ms=self.stability_window_ms,
                triggered=False,
                is_warming_up=True,
                is_document_present=doc_presence.is_present,
                document_area_ratio=doc_presence.area_ratio,
                document_aspect_ratio=doc_presence.aspect_ratio,
                document_format_hint=doc_presence.document_format_hint,
                document_rejection_reason=doc_presence.rejection_reason,
                document_contour_points=doc_presence.contour_points,
            )

        if is_motion_stable and is_focused and doc_presence.is_present:
            if self._stable_since is None:
                self._stable_since = now
                self._best_frame = frame
                self._best_focus = focus_score
            elif focus_score >= self._best_focus:
                self._best_frame = frame
                self._best_focus = focus_score

            self._sharp_buffer.append(
                BufferedSharpFrame(
                    frame=frame,
                    focus_score=focus_score,
                    frame_index=self._frames_seen,
                )
            )
            stable_elapsed_ms = max(0, int(round((now - self._stable_since) * 1000.0)))
            triggered = stable_elapsed_ms >= self.stability_window_ms
        else:
            self._reset_stability_window()
            stable_elapsed_ms = 0
            triggered = False

        return AutoTriggerStatus(
            motion_score=motion_score,
            focus_score=focus_score,
            is_motion_stable=is_motion_stable,
            is_focused=is_focused,
            stable_elapsed_ms=stable_elapsed_ms,
            stability_window_ms=self.stability_window_ms,
            triggered=triggered,
            is_warming_up=False,
            is_document_present=doc_presence.is_present,
            document_area_ratio=doc_presence.area_ratio,
            document_aspect_ratio=doc_presence.aspect_ratio,
            document_format_hint=doc_presence.document_format_hint,
            document_rejection_reason=doc_presence.rejection_reason,
            document_contour_points=doc_presence.contour_points,
            buffered_sharp_frames=len(self._sharp_buffer),
        )
