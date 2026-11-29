from __future__ import annotations

from typing import Any

import numpy as np


class FastMRZAdapter:
    """Lazy-loaded FastMRZ detector adapter implementing MRZDetectorPort."""

    def __init__(self) -> None:
        self._fastmrz: Any = None

    def _get_detector(self) -> Any:
        if self._fastmrz is None:
            try:
                from fastmrz import FastMRZ

                self._fastmrz = FastMRZ()
            except Exception:
                self._fastmrz = False
        return self._fastmrz if self._fastmrz is not False else None

    def detect_lines(self, image: np.ndarray) -> list[str]:
        detector = self._get_detector()
        if detector is None:
            return []
        try:
            raw_text = detector.get_details(image, input_type="numpy", ignore_parse=True)
            if isinstance(raw_text, str) and raw_text.strip():
                return [line.strip() for line in raw_text.splitlines() if line.strip()]
        except Exception:
            return []
        return []
