from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.application.frame_consensus import extract_consensus_mrz_across_frames
from src.application.mrz_fallback_stages import (
    detect_mrz_first,
    detect_mrz_with_detector,
    run_full_page_fallback,
    run_multipass_fallback,
)
from src.domain.field_validator import deterministic_validate
from src.domain.mrz_extractor import infer_document_type, score_mrz
from src.domain.ocr_text_analyzer import extract_visual_hints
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

    def _resolve_mrz_fallbacks(
        self,
        variants: dict[str, Any],
        best_mrz: Optional[MRZData],
        ocr_lines: list[str],
        debug_stem: str,
        save_debug_dir: Optional[str | Path] = None,
    ) -> tuple[Optional[MRZData], list[str]]:
        """Run FastMRZ, MRZ multipass, and full-page fallback until valid checksums are reached."""
        if best_mrz is None or not best_mrz.checksums_valid:
            detector_mrz = detect_mrz_with_detector(self._mrz_detector, variants)
            if score_mrz(detector_mrz) > score_mrz(best_mrz):
                best_mrz = detector_mrz

        if best_mrz is None or not best_mrz.checksums_valid:
            mrz_base = self._preprocessor.crop_mrz(variants["deskewed"])
            best_mrz, ocr_lines = run_multipass_fallback(
                preprocessor=self._preprocessor,
                ocr_engine=self._ocr_engine,
                base_image=mrz_base,
                prefix="mrz_multipass",
                best_mrz=best_mrz,
                best_lines=ocr_lines,
                save_debug_dir=save_debug_dir,
                debug_stem=debug_stem,
            )

        if best_mrz is None or not best_mrz.checksums_valid:
            best_mrz, ocr_lines = run_full_page_fallback(
                preprocessor=self._preprocessor,
                ocr_engine=self._ocr_engine,
                variants=variants,
                best_mrz=best_mrz,
                ocr_lines=ocr_lines,
                save_debug_dir=save_debug_dir,
                debug_stem=debug_stem,
            )
        return best_mrz, ocr_lines

    def _build_parse_result(
        self,
        source_file: str,
        best_mrz: Optional[MRZData],
        ocr_lines: list[str],
        use_llm: bool,
        llm_model: Optional[str],
        ollama_url: Optional[str],
    ) -> PassportParseResult:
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
        best_mrz, ocr_lines = detect_mrz_first(self._preprocessor, self._ocr_engine, variants)
        best_mrz, ocr_lines = self._resolve_mrz_fallbacks(
            variants=variants,
            best_mrz=best_mrz,
            ocr_lines=ocr_lines,
            debug_stem=debug_stem,
            save_debug_dir=save_debug_dir,
        )
        return self._build_parse_result(
            source_file=source_file,
            best_mrz=best_mrz,
            ocr_lines=ocr_lines,
            use_llm=use_llm,
            llm_model=llm_model,
            ollama_url=ollama_url,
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

    def parse_frames(
        self,
        images: list[Any],
        focus_scores: Optional[list[float]] = None,
        source_label: str = "camera:0",
        use_llm: bool = True,
        llm_model: Optional[str] = "auto",
        ollama_url: Optional[str] = None,
        save_debug_dir: Optional[str | Path] = None,
    ) -> PassportParseResult:
        """Parse multiple consecutive sharp frames with character-level MRZ temporal consensus."""
        if not images:
            raise ValueError("Input frame list cannot be empty")
        if len(images) == 1:
            return self.parse_frame(
                image=images[0],
                source_label=source_label,
                use_llm=use_llm,
                llm_model=llm_model,
                ollama_url=ollama_url,
                save_debug_dir=save_debug_dir,
            )

        debug_stem = source_label.replace(":", "_").replace("/", "_")
        best_mrz, ocr_lines, sharpest_variants, sharpest_idx = extract_consensus_mrz_across_frames(
            preprocessor=self._preprocessor,
            ocr_engine=self._ocr_engine,
            images=images,
            focus_scores=focus_scores,
            debug_stem=debug_stem,
            save_debug_dir=save_debug_dir,
        )

        if (best_mrz is None or not best_mrz.checksums_valid) and sharpest_variants is not None:
            best_mrz, ocr_lines = self._resolve_mrz_fallbacks(
                variants=sharpest_variants,
                best_mrz=best_mrz,
                ocr_lines=ocr_lines,
                debug_stem=f"{debug_stem}_f{sharpest_idx}",
                save_debug_dir=save_debug_dir,
            )

        return self._build_parse_result(
            source_file=source_label,
            best_mrz=best_mrz,
            ocr_lines=ocr_lines,
            use_llm=use_llm,
            llm_model=llm_model,
            ollama_url=ollama_url,
        )
