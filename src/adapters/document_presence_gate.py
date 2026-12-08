from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

DEFAULT_MIN_DOCUMENT_AREA_RATIO = 0.20
DEFAULT_MAX_DOCUMENT_AREA_RATIO = 0.98
DEFAULT_MIN_DOCUMENT_ASPECT_RATIO = 1.15
DEFAULT_MAX_DOCUMENT_ASPECT_RATIO = 1.85
DEFAULT_MIN_HULL_RECTANGULARITY = 0.68

TD3_TARGET_ASPECT_RATIO = 125.0 / 88.0  # ~1.42 (ICAO 9303 TD3 passport)
TD1_TARGET_ASPECT_RATIO = 85.60 / 53.98  # ~1.586 (ISO/IEC 7810 ID-1 / TD1)
_PROCESSING_MAX_DIM = 640
_MAX_CANDIDATE_CONTOURS = 15


@dataclass(frozen=True)
class DocumentPresenceResult:
    """Result of contour-based document presence and aspect-ratio validation."""

    is_present: bool
    area_ratio: float
    aspect_ratio: Optional[float]
    document_format_hint: Optional[str]
    bounding_box: Optional[tuple[int, int, int, int]]
    contour_points: Optional[tuple[tuple[int, int], ...]]
    rejection_reason: Optional[str]


def _classify_document_format(aspect_ratio: float) -> str:
    """Classify an accepted aspect ratio as TD3 (~1.42) or TD1 (~1.586)."""
    if abs(aspect_ratio - TD3_TARGET_ASPECT_RATIO) <= abs(aspect_ratio - TD1_TARGET_ASPECT_RATIO):
        return "TD3"
    return "TD1"


def _scale_box_points(
    rect: tuple[tuple[float, float], tuple[float, float], float],
    scale: float,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...]]:
    """Scale rotated minAreaRect vertices back to original frame coordinates."""
    pts = cv2.boxPoints(rect) / scale
    pts[:, 0] = np.clip(np.round(pts[:, 0]), 0, max(0, frame_width - 1))
    pts[:, 1] = np.clip(np.round(pts[:, 1]), 0, max(0, frame_height - 1))
    pts_int = pts.astype(np.int32)
    x, y, bw, bh = cv2.boundingRect(pts_int)
    point_tuple = tuple((int(px), int(py)) for px, py in pts_int)
    return (int(x), int(y), int(bw), int(bh)), point_tuple


def _prepare_work_image(frame: np.ndarray) -> tuple[np.ndarray, float, float]:
    orig_h, orig_w = frame.shape[:2]
    longest = max(orig_h, orig_w)
    if longest > _PROCESSING_MAX_DIM:
        scale = _PROCESSING_MAX_DIM / float(longest)
        work = cv2.resize(
            frame,
            (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scale = 1.0
        work = frame
    work_area = float(work.shape[0] * work.shape[1])
    return work, scale, work_area


def _find_candidate_contours(work: np.ndarray) -> list[np.ndarray]:
    gray = work if work.ndim == 2 else cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 25, 90)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed_edges = cv2.dilate(edged, dilate_kernel, iterations=1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed_edges = cv2.morphologyEx(closed_edges, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(closed_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    return sorted(
        contours,
        key=lambda c: cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3],
        reverse=True,
    )[:_MAX_CANDIDATE_CONTOURS]


def _evaluate_candidate_contour(
    contour: np.ndarray,
    work_area: float,
    min_area_ratio: float,
    max_area_ratio: float,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
) -> tuple[bool, float, float, str | None, Any]:
    rect = cv2.minAreaRect(contour)
    _, (rect_w, rect_h), _ = rect
    if rect_w <= 1.0 or rect_h <= 1.0:
        return False, 0.0, 0.0, "no_contour", None

    box_area = float(rect_w * rect_h)
    area_ratio = box_area / work_area
    if area_ratio > max_area_ratio:
        return False, 0.0, 0.0, "area_too_large", None

    aspect_ratio = float(max(rect_w, rect_h) / min(rect_w, rect_h))
    hull = cv2.convexHull(contour)
    hull_extent = float(cv2.contourArea(hull)) / box_area
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.03 * peri, True) if peri > 0 else np.empty((0,))
    is_rectangular = hull_extent >= DEFAULT_MIN_HULL_RECTANGULARITY and 4 <= len(approx) <= 10

    if not is_rectangular:
        return False, area_ratio, aspect_ratio, "non_rectangular", None
    if area_ratio <= min_area_ratio:
        return False, area_ratio, aspect_ratio, "area_too_small", None
    if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
        return False, area_ratio, aspect_ratio, "invalid_aspect_ratio", None

    return True, area_ratio, aspect_ratio, None, rect


def validate_document_presence(
    frame: np.ndarray,
    min_area_ratio: float = DEFAULT_MIN_DOCUMENT_AREA_RATIO,
    max_area_ratio: float = DEFAULT_MAX_DOCUMENT_AREA_RATIO,
    min_aspect_ratio: float = DEFAULT_MIN_DOCUMENT_ASPECT_RATIO,
    max_aspect_ratio: float = DEFAULT_MAX_DOCUMENT_ASPECT_RATIO,
) -> DocumentPresenceResult:
    """Detect a document contour and validate minimum area (>20%) and TD1/TD3 aspect ratio."""
    if frame is None or frame.ndim < 2 or frame.size == 0:
        raise ValueError("Input frame is empty")
    if not (0.0 < min_area_ratio < max_area_ratio <= 1.0):
        raise ValueError("Area ratios must satisfy 0 < min_area_ratio < max_area_ratio <= 1")
    if min_aspect_ratio < 1.0 or max_aspect_ratio < min_aspect_ratio:
        raise ValueError("Aspect ratios must satisfy 1.0 <= min_aspect_ratio <= max_aspect_ratio")

    work, scale, work_area = _prepare_work_image(frame)
    candidates = _find_candidate_contours(work)
    if not candidates:
        return DocumentPresenceResult(
            is_present=False,
            area_ratio=0.0,
            aspect_ratio=None,
            document_format_hint=None,
            bounding_box=None,
            contour_points=None,
            rejection_reason="no_contour",
        )

    orig_h, orig_w = frame.shape[:2]
    best_area, best_aspect, best_rejection = 0.0, None, "no_contour"
    for contour in candidates:
        passed, area_r, aspect_r, rejection, rect = _evaluate_candidate_contour(
            contour, work_area, min_area_ratio, max_area_ratio, min_aspect_ratio, max_aspect_ratio
        )
        if area_r > best_area:
            best_area, best_aspect, best_rejection = area_r, aspect_r, (rejection or best_rejection)
        if passed and rect is not None:
            bbox, pts = _scale_box_points(rect, scale=scale, frame_width=orig_w, frame_height=orig_h)
            return DocumentPresenceResult(
                is_present=True,
                area_ratio=area_r,
                aspect_ratio=aspect_r,
                document_format_hint=_classify_document_format(aspect_r),
                bounding_box=bbox,
                contour_points=pts,
                rejection_reason=None,
            )

    return DocumentPresenceResult(
        is_present=False,
        area_ratio=best_area,
        aspect_ratio=best_aspect,
        document_format_hint=None,
        bounding_box=None,
        contour_points=None,
        rejection_reason=best_rejection,
    )
