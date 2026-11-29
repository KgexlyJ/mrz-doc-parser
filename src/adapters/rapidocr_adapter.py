from __future__ import annotations

from typing import Any

import numpy as np

from src.domain.schemas import OCRBox


class RapidOCRAdapter:
    """Lazy-loaded local ONNX OCR adapter using RapidOCR (100% offline)."""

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
