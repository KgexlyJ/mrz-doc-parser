from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from src.adapters.camera_auto_trigger import (
    DEFAULT_FOCUS_THRESHOLD,
    DEFAULT_MOTION_THRESHOLD,
    ROI_MARGIN_X_RATIO,
    ROI_MARGIN_Y_RATIO,
    AutoTriggerStatus,
)


def _build_hud_state_text(status: AutoTriggerStatus) -> tuple[str, tuple[int, int, int]]:
    if status.is_warming_up:
        return "Auto-Trigger: Position passport inside frame...", (0, 215, 255)
    if not status.is_document_present:
        return "Document Gate: Place ID/Passport in frame (>20%, AR ~1.4/1.58)", (0, 165, 255)
    if status.is_motion_stable and status.is_focused:
        buffer_suffix = f" | {status.buffered_sharp_frames}f" if status.buffered_sharp_frames > 0 else ""
        return (
            f"Auto-Trigger: Hold steady ({status.stable_elapsed_ms}/{status.stability_window_ms} ms"
            f"{buffer_suffix})",
            (0, 255, 0),
        )
    if not status.is_focused and not status.is_motion_stable:
        return "Auto-Trigger: Hold steady & focus document", (0, 140, 255)
    if not status.is_focused:
        return "Auto-Trigger: Out of focus (adjust distance/light)", (0, 140, 255)
    return "Auto-Trigger: Motion detected (hold still)", (0, 140, 255)


def _build_hud_metrics_text(
    status: AutoTriggerStatus, motion_threshold: float, focus_threshold: float
) -> str:
    motion_str = f"{status.motion_score:.1f}" if math.isfinite(status.motion_score) else "--"
    metrics_text = (
        f"Focus: {status.focus_score:.0f} (min {focus_threshold:.0f}) | "
        f"Motion: {motion_str} (max {motion_threshold:.1f})"
    )
    if status.is_document_present:
        fmt = status.document_format_hint or "DOC"
        ar_str = f"{status.document_aspect_ratio:.2f}" if status.document_aspect_ratio else "--"
        doc_info = f"Doc: {fmt} ({status.document_area_ratio * 100:.0f}%, AR {ar_str})"
    else:
        reason = status.document_rejection_reason or "missing"
        doc_info = f"Doc: None ({reason})"
    return f"{metrics_text} | {doc_info}"


def _draw_stability_progress_bar(display: np.ndarray, status: AutoTriggerStatus, w: int, h: int) -> None:
    bar_x1, bar_x2 = 20, min(w - 20, 380)
    bar_y1, bar_y2 = max(10, h - 68), max(22, h - 56)
    cv2.rectangle(display, (bar_x1, bar_y1), (bar_x2, bar_y2), (80, 80, 80), 1)
    if status.stability_window_ms > 0 and status.stable_elapsed_ms > 0:
        ratio = min(1.0, status.stable_elapsed_ms / float(status.stability_window_ms))
        fill_x = bar_x1 + int((bar_x2 - bar_x1) * ratio)
        cv2.rectangle(display, (bar_x1, bar_y1), (fill_x, bar_y2), (0, 255, 0), -1)


def draw_auto_trigger_hud(
    display: np.ndarray,
    status: AutoTriggerStatus,
    motion_threshold: float,
    focus_threshold: float,
) -> tuple[int, int, int]:
    """Render live motion/focus metrics, consensus buffer count, and stability bar on preview."""
    h, w = display.shape[:2]
    state_text, guide_color = _build_hud_state_text(status)
    metrics_text = _build_hud_metrics_text(status, motion_threshold, focus_threshold)
    _draw_stability_progress_bar(display, status, w, h)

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


def draw_preview_overlay(
    frame: np.ndarray,
    auto_trigger_status: Optional[AutoTriggerStatus] = None,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    focus_threshold: float = DEFAULT_FOCUS_THRESHOLD,
    standby_message: Optional[str] = None,
) -> np.ndarray:
    """Create a display copy with framing guide, auto-trigger HUD, and hotkey hints."""
    display = frame.copy()
    h, w = display.shape[:2]

    guide_color = (0, 220, 120)
    if auto_trigger_status is not None:
        guide_color = draw_auto_trigger_hud(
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
    if standby_message:
        cv2.putText(
            display,
            f"Standby: {standby_message}",
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
    return display
