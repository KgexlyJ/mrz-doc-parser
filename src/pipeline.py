from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.local_llm import (
    DEFAULT_OLLAMA_URL,
    deterministic_validate,
    validate_with_local_llm,
)
from src.mrz_parser import extract_mrz_from_ocr_lines, parse_mrz_lines
from src.ocr import LocalOCREngine, extract_visual_hints, merge_boxes_into_lines
from src.preprocessing import preprocess_pipeline
from src.schemas import DocumentType, MRZData, PassportParseResult


class PassportParsingPipeline:
    """End-to-end 100% local pipeline for passports and EU identity cards."""

    def __init__(self) -> None:
        self._ocr_engine = LocalOCREngine()
        self._fastmrz: Any = None

    def _get_fastmrz(self) -> Any:
        if self._fastmrz is None:
            try:
                from fastmrz import FastMRZ

                self._fastmrz = FastMRZ()
            except Exception:
                self._fastmrz = False
        return self._fastmrz if self._fastmrz is not False else None

    def _score_mrz(self, mrz: Optional[MRZData]) -> int:
        if mrz is None:
            return -1
        score = sum(1 for v in mrz.checksum_details.values() if v)
        if mrz.checksums_valid:
            score += 10
        return score

    def _detect_mrz_with_fastmrz(self, variants: dict[str, np.ndarray]) -> Optional[MRZData]:
        detector = self._get_fastmrz()
        if detector is None:
            return None

        best: Optional[MRZData] = None
        best_score = -1
        for key in ("deskewed", "oriented", "enhanced"):
            img = variants.get(key)
            if img is None:
                continue
            try:
                raw_text = detector.get_details(img, input_type="numpy", ignore_parse=True)
                if isinstance(raw_text, str) and raw_text.strip():
                    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
                    parsed = parse_mrz_lines(lines)
                    score = self._score_mrz(parsed)
                    if score > best_score:
                        best_score = score
                        best = parsed
                        if parsed and parsed.checksums_valid:
                            return parsed
            except Exception:
                continue
        return best

    @staticmethod
    def _infer_document_type(mrz: Optional[MRZData]) -> DocumentType:
        if mrz is None:
            return DocumentType.UNKNOWN
        if mrz.format == "TD3":
            return DocumentType.PASSPORT_TD3
        if mrz.format == "TD1":
            return DocumentType.ID_CARD_TD1
        if mrz.format == "TD2":
            return DocumentType.ID_CARD_TD2
        return DocumentType.UNKNOWN

    def parse_image(
        self,
        image_path: str | Path,
        use_llm: bool = True,
        llm_model: Optional[str] = "auto",
        ollama_url: str = DEFAULT_OLLAMA_URL,
        save_debug_dir: Optional[str | Path] = None,
    ) -> PassportParseResult:
        """Parse passport or EU ID card image into validated structured JSON."""
        path = Path(image_path)
        variants = preprocess_pipeline(path, save_debug_dir=save_debug_dir)

        # 1. Visual OCR on enhanced image (and fallback to deskewed if empty)
        ocr_boxes = self._ocr_engine.recognize(variants["enhanced"])
        if not ocr_boxes:
            ocr_boxes = self._ocr_engine.recognize(variants["deskewed"])
        ocr_lines = merge_boxes_into_lines(ocr_boxes)

        # 2. MRZ extraction via specialized FastMRZ + RapidOCR fallback
        fastmrz_result = self._detect_mrz_with_fastmrz(variants)
        ocr_mrz_result = extract_mrz_from_ocr_lines(ocr_lines)

        if self._score_mrz(fastmrz_result) >= self._score_mrz(ocr_mrz_result):
            best_mrz = fastmrz_result
        else:
            best_mrz = ocr_mrz_result

        # If enhanced OCR missed MRZ, try oriented OCR lines for MRZ fallback
        if best_mrz is None or not best_mrz.checksums_valid:
            alt_boxes = self._ocr_engine.recognize(variants["oriented"])
            alt_lines = merge_boxes_into_lines(alt_boxes)
            alt_mrz = extract_mrz_from_ocr_lines(alt_lines)
            if self._score_mrz(alt_mrz) > self._score_mrz(best_mrz):
                best_mrz = alt_mrz

        # 3. Extract visual hints and determine document type
        visual_hints = extract_visual_hints(ocr_lines)
        doc_type = self._infer_document_type(best_mrz)

        # 4. Validate (local LLM via Ollama or deterministic fallback)
        if use_llm:
            fields, validation = validate_with_local_llm(
                document_type=doc_type,
                mrz=best_mrz,
                ocr_lines=ocr_lines,
                visual_hints=visual_hints,
                model=llm_model,
                ollama_url=ollama_url,
            )
        else:
            fields, validation = deterministic_validate(
                document_type=doc_type,
                mrz=best_mrz,
                ocr_lines=ocr_lines,
                visual_hints=visual_hints,
            )

        return PassportParseResult(
            source_file=str(path),
            document_type=doc_type,
            fields=fields,
            mrz=best_mrz,
            ocr_text_lines=ocr_lines,
            validation=validation,
        )
