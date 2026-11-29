from __future__ import annotations

import datetime as dt
import re
from typing import Optional

from src.domain.schemas import OCRBox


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
