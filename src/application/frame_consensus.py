from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.application.mrz_fallback_stages import detect_mrz_first
from src.domain.mrz_consensus import (
    MRZFrameCandidate,
    build_candidate_from_mrz,
    resolve_mrz_consensus,
)
from src.domain.schemas import MRZData
from src.ports.image_preprocessor import ImagePreprocessorPort
from src.ports.ocr_engine import OCREnginePort


def extract_consensus_mrz_across_frames(
    preprocessor: ImagePreprocessorPort,
    ocr_engine: OCREnginePort,
    images: list[Any],
    focus_scores: Optional[list[float]],
    debug_stem: str,
    save_debug_dir: Optional[str | Path] = None,
) -> tuple[Optional[MRZData], list[str], Optional[dict[str, Any]], int]:
    """Run MRZ-first OCR across multiple sharp frames and aggregate via character majority voting."""
    candidates: list[MRZFrameCandidate] = []
    sharpest_idx = 0
    sharpest_focus = -1.0
    sharpest_variants: Optional[dict[str, Any]] = None
    sharpest_ocr_lines: list[str] = []

    for idx, image in enumerate(images):
        focus = focus_scores[idx] if focus_scores and idx < len(focus_scores) else 0.0
        variants = preprocessor.preprocess_frame(
            image,
            save_debug_dir=save_debug_dir,
            debug_stem=f"{debug_stem}_f{idx}",
        )
        frame_mrz, frame_lines = detect_mrz_first(preprocessor, ocr_engine, variants)
        if sharpest_variants is None or focus > sharpest_focus:
            sharpest_focus = focus
            sharpest_idx = idx
            sharpest_variants = variants
            sharpest_ocr_lines = frame_lines

        candidate = build_candidate_from_mrz(frame_mrz, focus_score=focus, frame_index=idx)
        if candidate is not None:
            candidates.append(candidate)

    consensus = resolve_mrz_consensus(candidates)
    return consensus.mrz, sharpest_ocr_lines, sharpest_variants, sharpest_idx
