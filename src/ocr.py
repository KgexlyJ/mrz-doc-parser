from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class OCRBox:
    text: str
    confidence: float
    bbox: list[list[float]]

    @property
    def x_min(self) -> float:
        return min(pt[0] for pt in self.bbox)

    @property
    def y_min(self) -> float:
        return min(pt[1] for pt in self.bbox)

    @property
    def y_max(self) -> float:
        return max(pt[1] for pt in self.bbox)

    @property
    def y_center(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y_max - self.y_min)


class LocalOCREngine:
    """Lazy-loaded local ONNX OCR engine using RapidOCR (100% offline)."""

    def __init__(self) -> None:
        self._engine: Any = None

    def _ensure_loaded(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image: np.ndarray) -> list[OCRBox]:
        engine = self._ensure_loaded()
        result, _ = engine(image)
        if not result:
            return []

        boxes: list[OCRBox] = []
        for item in result:
            bbox, text, conf = item
            if text and str(text).strip():
                boxes.append(
                    OCRBox(
                        text=str(text).strip(),
                        confidence=float(conf),
                        bbox=[[float(p[0]), float(p[1])] for p in bbox],
                    )
                )
        boxes.sort(key=lambda b: (b.y_center, b.x_min))
        return boxes


def merge_boxes_into_lines(boxes: list[OCRBox]) -> list[str]:
    """Group OCR boxes that share the same horizontal text row."""
    if not boxes:
        return []

    sorted_boxes = sorted(boxes, key=lambda b: (b.y_center, b.x_min))
    rows: list[list[OCRBox]] = [[sorted_boxes[0]]]

    for box in sorted_boxes[1:]:
        current_row = rows[-1]
        avg_y = sum(b.y_center for b in current_row) / len(current_row)
        avg_h = sum(b.height for b in current_row) / len(current_row)
        if abs(box.y_center - avg_y) <= max(10.0, 0.55 * avg_h):
            current_row.append(box)
        else:
            rows.append([box])

    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda b: b.x_min)
        joined = " ".join(b.text for b in row).strip()
        if joined:
            lines.append(joined)
    return lines


def extract_visual_hints(ocr_lines: list[str]) -> dict[str, Optional[str]]:
    """Extract fallback date and document number hints from visual OCR text."""
    all_text = "\n".join(ocr_lines)
    current_year = dt.date.today().year

    # Find dates in DD.MM.YYYY, DD/MM/YYYY, DD-MM-YYYY, or DD MM YYYY
    date_candidates: list[dt.date] = []
    for match in re.finditer(r"\b(\d{2})[./\-\s](\d{2})[./\-\s]((?:19|20)\d{2})\b", all_text):
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        try:
            parsed = dt.date(year, month, day)
            if 1900 <= parsed.year <= current_year + 30:
                date_candidates.append(parsed)
        except ValueError:
            continue

    birth_date_hint: Optional[str] = None
    past_dates = [d for d in date_candidates if d <= dt.date.today() and d.year <= current_year - 1]
    if past_dates:
        # Earliest plausible date on a passport/ID is almost always birth date (before issue date)
        birth_date_hint = min(past_dates).isoformat()

    # Detect Russian-style series + number (e.g., "75 1234567" or "75 № 1234567")
    series_hint: Optional[str] = None
    number_hint: Optional[str] = None
    ru_match = re.search(r"\b(\d{2})\s*(?:№|N|#)?\s*(\d{7})\b", all_text)
    if ru_match:
        series_hint = ru_match.group(1)
        number_hint = ru_match.group(2)

    return {
        "date_of_birth": birth_date_hint,
        "document_series": series_hint,
        "document_number": number_hint,
    }
