from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.domain.mrz_extractor import extract_mrz_from_ocr_lines, parse_mrz_lines, score_mrz
from src.domain.ocr_text_analyzer import merge_boxes_into_lines
from src.domain.schemas import MRZData
from src.ports.image_preprocessor import ImagePreprocessorPort
from src.ports.mrz_detector import MRZDetectorPort
from src.ports.ocr_engine import OCREnginePort


def detect_mrz_first(
    preprocessor: ImagePreprocessorPort,
    ocr_engine: OCREnginePort,
    variants: dict[str, Any],
) -> tuple[Optional[MRZData], list[str]]:
    """Stage 1 (MRZ-First): run OCR only on the cropped bottom MRZ zone."""
    best_mrz: Optional[MRZData] = None
    best_lines: list[str] = []
    best_score = -1

    crop_candidates: list[Any] = []
    if "mrz_crop" in variants:
        crop_candidates.append(variants["mrz_crop"])
    elif "enhanced" in variants:
        crop_candidates.append(preprocessor.crop_mrz(variants["enhanced"]))

    if "deskewed" in variants:
        crop_candidates.append(preprocessor.crop_mrz(variants["deskewed"]))

    for mrz_crop in crop_candidates:
        boxes = ocr_engine.recognize(mrz_crop)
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


def detect_mrz_with_detector(
    mrz_detector: MRZDetectorPort,
    variants: dict[str, Any],
) -> Optional[MRZData]:
    """Stage 2a: run dedicated MRZ detector across oriented/deskewed/enhanced variants."""
    best: Optional[MRZData] = None
    best_score = -1
    for key in ("deskewed", "oriented", "enhanced"):
        img = variants.get(key)
        if img is None:
            continue
        lines = mrz_detector.detect_lines(img)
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


def run_multipass_fallback(
    preprocessor: ImagePreprocessorPort,
    ocr_engine: OCREnginePort,
    base_image: Any,
    prefix: str,
    best_mrz: Optional[MRZData],
    best_lines: list[str],
    save_debug_dir: Optional[str | Path] = None,
    debug_stem: Optional[str] = None,
) -> tuple[Optional[MRZData], list[str]]:
    """Stage 2b: sharpen + Otsu / adaptive / Sauvola binarization when checksums fail."""
    best_score = score_mrz(best_mrz)
    fallback_variants = preprocessor.build_multipass(base_image)

    for variant_name, variant_img in fallback_variants.items():
        if save_debug_dir is not None and debug_stem is not None:
            preprocessor.save_debug_image(
                variant_img,
                Path(save_debug_dir) / f"{debug_stem}_{prefix}_{variant_name}.png",
            )

        boxes = ocr_engine.recognize(variant_img)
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


def run_full_page_fallback(
    preprocessor: ImagePreprocessorPort,
    ocr_engine: OCREnginePort,
    variants: dict[str, Any],
    best_mrz: Optional[MRZData],
    ocr_lines: list[str],
    save_debug_dir: Optional[str | Path],
    debug_stem: str,
) -> tuple[Optional[MRZData], list[str]]:
    """Stage 2c: run full-page OCR and full-page multi-pass when bottom-crop methods fail."""
    full_boxes = ocr_engine.recognize(variants["enhanced"])
    if not full_boxes:
        full_boxes = ocr_engine.recognize(variants["deskewed"])
    full_lines = merge_boxes_into_lines(full_boxes)
    if full_lines:
        ocr_lines = full_lines
    full_mrz = extract_mrz_from_ocr_lines(full_lines)
    if score_mrz(full_mrz) > score_mrz(best_mrz):
        best_mrz = full_mrz

    if best_mrz is None or not best_mrz.checksums_valid:
        alt_boxes = ocr_engine.recognize(variants["oriented"])
        alt_lines = merge_boxes_into_lines(alt_boxes)
        alt_mrz = extract_mrz_from_ocr_lines(alt_lines)
        if score_mrz(alt_mrz) > score_mrz(best_mrz):
            best_mrz = alt_mrz
            if alt_lines:
                ocr_lines = alt_lines

    if best_mrz is None or not best_mrz.checksums_valid:
        best_mrz, ocr_lines = run_multipass_fallback(
            preprocessor=preprocessor,
            ocr_engine=ocr_engine,
            base_image=variants["deskewed"],
            prefix="full_multipass",
            best_mrz=best_mrz,
            best_lines=ocr_lines,
            save_debug_dir=save_debug_dir,
            debug_stem=debug_stem,
        )
    return best_mrz, ocr_lines
