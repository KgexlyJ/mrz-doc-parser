from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.domain.field_validator import deterministic_validate
from src.domain.mrz_extractor import (
    extract_mrz_from_ocr_lines,
    infer_document_type,
    parse_mrz_lines,
    score_mrz,
)
from src.domain.ocr_text_analyzer import extract_visual_hints, merge_boxes_into_lines
from src.domain.schemas import MRZData, PassportParseResult
from src.ports.image_preprocessor import ImagePreprocessorPort
from src.ports.llm_validator import LLMValidatorPort
from src.ports.mrz_detector import MRZDetectorPort
from src.ports.ocr_engine import OCREnginePort


class PassportParsingPipeline:
    """End-to-end 100% local pipeline for passports and EU identity cards."""

    def __init__(
        self,
        preprocessor: ImagePreprocessorPort,
        ocr_engine: OCREnginePort,
        mrz_detector: MRZDetectorPort,
        llm_validator: LLMValidatorPort,
    ) -> None:
        self._preprocessor = preprocessor
        self._ocr_engine = ocr_engine
        self._mrz_detector = mrz_detector
        self._llm_validator = llm_validator

    def _detect_mrz_with_detector(self, variants: dict[str, Any]) -> Optional[MRZData]:
        best: Optional[MRZData] = None
        best_score = -1
        for key in ("deskewed", "oriented", "enhanced"):
            img = variants.get(key)
            if img is None:
                continue
            lines = self._mrz_detector.detect_lines(img)
            if not lines:
                continue
            parsed = parse_mrz_lines(lines)
            score = score_mrz(parsed)
            if score > best_score:
                best_score = score
                best = parsed
                if parsed and parsed.checksums_valid:
                    return parsed
        return best

    def _detect_mrz_first(self, variants: dict[str, Any]) -> tuple[Optional[MRZData], list[str]]:
        """Stage 1 (MRZ-First): run OCR only on the cropped bottom MRZ zone."""
        best_mrz: Optional[MRZData] = None
        best_lines: list[str] = []
        best_score = -1

        crop_candidates: list[Any] = []
        if "mrz_crop" in variants:
            crop_candidates.append(variants["mrz_crop"])
        elif "enhanced" in variants:
            crop_candidates.append(self._preprocessor.crop_mrz(variants["enhanced"]))

        if "deskewed" in variants:
            crop_candidates.append(self._preprocessor.crop_mrz(variants["deskewed"]))

        for mrz_crop in crop_candidates:
            boxes = self._ocr_engine.recognize(mrz_crop)
            if not boxes:
                continue
            lines = merge_boxes_into_lines(boxes)
            parsed = extract_mrz_from_ocr_lines(lines)
            score = score_mrz(parsed)
            if score > best_score:
                best_score = score
                best_mrz = parsed
                best_lines = lines
            elif not best_lines:
                best_lines = lines

            if parsed is not None and parsed.checksums_valid:
                return parsed, lines

        return best_mrz, best_lines

    def _run_multipass_fallback(
        self,
        base_image: Any,
        prefix: str,
        best_mrz: Optional[MRZData],
        best_lines: list[str],
        save_debug_dir: Optional[str | Path] = None,
        debug_stem: Optional[str] = None,
    ) -> tuple[Optional[MRZData], list[str]]:
        """Deterministic Pass 2: sharpen + Otsu / adaptive binarization when checksums fail."""
        best_score = score_mrz(best_mrz)
        fallback_variants = self._preprocessor.build_multipass(base_image)

        for variant_name, variant_img in fallback_variants.items():
            if save_debug_dir is not None and debug_stem is not None:
                self._preprocessor.save_debug_image(
                    variant_img,
                    Path(save_debug_dir) / f"{debug_stem}_{prefix}_{variant_name}.png",
                )

            boxes = self._ocr_engine.recognize(variant_img)
            if not boxes:
                continue
            lines = merge_boxes_into_lines(boxes)
            parsed = extract_mrz_from_ocr_lines(lines)
            score = score_mrz(parsed)
            if score > best_score:
                best_score = score
                best_mrz = parsed
                if lines:
                    best_lines = lines
                if parsed is not None and parsed.checksums_valid:
                    parsed.corrections.append(
                        f"Multi-pass deterministic fallback ({prefix}_{variant_name}): "
                        "recovered valid MRZ checksums"
                    )
                    return parsed, best_lines

        return best_mrz, best_lines

    def _run_full_page_fallback(
        self,
        variants: dict[str, Any],
        best_mrz: Optional[MRZData],
        ocr_lines: list[str],
        save_debug_dir: Optional[str | Path],
        debug_stem: str,
    ) -> tuple[Optional[MRZData], list[str]]:
        """Stage 2c: Run full-page OCR and full-page multi-pass when bottom-crop methods fail."""
        full_boxes = self._ocr_engine.recognize(variants["enhanced"])
        if not full_boxes:
            full_boxes = self._ocr_engine.recognize(variants["deskewed"])
        full_lines = merge_boxes_into_lines(full_boxes)
        if full_lines:
            ocr_lines = full_lines
        full_mrz = extract_mrz_from_ocr_lines(full_lines)
        if score_mrz(full_mrz) > score_mrz(best_mrz):
            best_mrz = full_mrz

        if best_mrz is None or not best_mrz.checksums_valid:
            alt_boxes = self._ocr_engine.recognize(variants["oriented"])
            alt_lines = merge_boxes_into_lines(alt_boxes)
            alt_mrz = extract_mrz_from_ocr_lines(alt_lines)
            if score_mrz(alt_mrz) > score_mrz(best_mrz):
                best_mrz = alt_mrz
                if alt_lines:
                    ocr_lines = alt_lines

        if best_mrz is None or not best_mrz.checksums_valid:
            best_mrz, ocr_lines = self._run_multipass_fallback(
                base_image=variants["deskewed"],
                prefix="full_multipass",
                best_mrz=best_mrz,
                best_lines=ocr_lines,
                save_debug_dir=save_debug_dir,
                debug_stem=debug_stem,
            )
        return best_mrz, ocr_lines

    def _parse_variants(
        self,
        variants: dict[str, Any],
        source_file: str,
        debug_stem: str,
        use_llm: bool = True,
        llm_model: Optional[str] = "auto",
        ollama_url: Optional[str] = None,
        save_debug_dir: Optional[str | Path] = None,
    ) -> PassportParseResult:
        """Run MRZ detection, deterministic fallbacks, and validation on preprocessed variants."""
        best_mrz, ocr_lines = self._detect_mrz_first(variants)

        if best_mrz is None or not best_mrz.checksums_valid:
            detector_mrz = self._detect_mrz_with_detector(variants)
            if score_mrz(detector_mrz) > score_mrz(best_mrz):
                best_mrz = detector_mrz

        if best_mrz is None or not best_mrz.checksums_valid:
            mrz_base = self._preprocessor.crop_mrz(variants["deskewed"])
            best_mrz, ocr_lines = self._run_multipass_fallback(
                base_image=mrz_base,
                prefix="mrz_multipass",
                best_mrz=best_mrz,
                best_lines=ocr_lines,
                save_debug_dir=save_debug_dir,
                debug_stem=debug_stem,
            )

        if best_mrz is None or not best_mrz.checksums_valid:
            best_mrz, ocr_lines = self._run_full_page_fallback(
                variants=variants,
                best_mrz=best_mrz,
                ocr_lines=ocr_lines,
                save_debug_dir=save_debug_dir,
                debug_stem=debug_stem,
            )

        visual_hints = extract_visual_hints(ocr_lines)
        doc_type = infer_document_type(best_mrz)

        if use_llm:
            fields, validation = self._llm_validator.validate(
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
            source_file=source_file,
            document_type=doc_type,
            fields=fields,
            mrz=best_mrz,
            ocr_text_lines=ocr_lines,
            validation=validation,
        )

    def parse_image(
        self,
        image_path: str | Path,
        use_llm: bool = True,
        llm_model: Optional[str] = "auto",
        ollama_url: Optional[str] = None,
        save_debug_dir: Optional[str | Path] = None,
    ) -> PassportParseResult:
        """Parse passport or EU ID card image file into validated structured JSON."""
        path = Path(image_path)
        variants = self._preprocessor.preprocess(path, save_debug_dir=save_debug_dir)
        return self._parse_variants(
            variants=variants,
            source_file=str(path),
            debug_stem=path.stem,
            use_llm=use_llm,
            llm_model=llm_model,
            ollama_url=ollama_url,
            save_debug_dir=save_debug_dir,
        )

    def parse_frame(
        self,
        image: Any,
        source_label: str = "camera:0",
        use_llm: bool = True,
        llm_model: Optional[str] = "auto",
        ollama_url: Optional[str] = None,
        save_debug_dir: Optional[str | Path] = None,
    ) -> PassportParseResult:
        """Parse an in-memory camera frame into validated structured JSON."""
        debug_stem = source_label.replace(":", "_").replace("/", "_")
        variants = self._preprocessor.preprocess_frame(
            image,
            save_debug_dir=save_debug_dir,
            debug_stem=debug_stem,
        )
        return self._parse_variants(
            variants=variants,
            source_file=source_label,
            debug_stem=debug_stem,
            use_llm=use_llm,
            llm_model=llm_model,
            ollama_url=ollama_url,
            save_debug_dir=save_debug_dir,
        )
