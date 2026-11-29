from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from main import build_default_pipeline
from PIL import Image, ImageDraw, ImageFont
from src.domain.mrz_checksums import compute_check_digit
from src.domain.schemas import OCRBox

from tests.document_renderer import render_synthetic_passport


def test_mrz_first_falls_back_to_full_page_when_mrz_not_in_bottom_crop(tmp_path: Path) -> None:
    img_path = tmp_path / "top_mrz_passport.png"
    img = Image.new("RGB", (1200, 820), color=(248, 248, 245))
    draw = ImageDraw.Draw(img)

    try:
        font_mrz = ImageFont.truetype("consola.ttf", 30)
    except OSError:
        font_mrz = ImageFont.load_default()

    doc_num, dob, exp = "751234567", "900515", "300515"
    doc_chk = compute_check_digit(doc_num)
    dob_chk = compute_check_digit(dob)
    exp_chk = compute_check_digit(exp)
    opt = "<" * 14
    comp_chk = compute_check_digit(doc_num + doc_chk + dob + dob_chk + exp + exp_chk + opt + "<")
    l1 = "P<RUSPETROV<<IVAN" + "<" * (44 - len("P<RUSPETROV<<IVAN"))
    l2 = f"{doc_num}{doc_chk}RUS{dob}{dob_chk}M{exp}{exp_chk}{opt}<{comp_chk}"

    draw.text((40, 120), l1, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 180), l2, fill=(0, 0, 0), font=font_mrz)
    img.save(img_path)

    pipeline = build_default_pipeline()
    recorded_shapes: list[tuple[int, int]] = []
    original_recognize = pipeline._ocr_engine.recognize

    def spy_recognize(image):
        recorded_shapes.append(image.shape[:2])
        return original_recognize(image)

    with patch.object(pipeline._ocr_engine, "recognize", side_effect=spy_recognize):
        result_fastmrz = pipeline.parse_image(img_path, use_llm=False)

    assert result_fastmrz.mrz is not None
    assert result_fastmrz.mrz.checksums_valid is True
    assert result_fastmrz.fields.surname == "PETROV"
    assert len(recorded_shapes) == 2
    assert all(h < 400 for h, _ in recorded_shapes)

    recorded_shapes.clear()
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=spy_recognize),
        patch.object(pipeline._mrz_detector, "detect_lines", return_value=[]),
    ):
        result_full = pipeline.parse_image(img_path, use_llm=False)

    assert result_full.mrz is not None
    assert result_full.mrz.checksums_valid is True
    assert result_full.fields.surname == "PETROV"
    assert any(h >= 800 for h, _ in recorded_shapes)


def test_pipeline_ocr_b_twin_correction_without_llm(tmp_path: Path) -> None:
    img_path = tmp_path / "twin_corrupted_passport.png"
    l1, l2 = render_synthetic_passport(img_path)

    corrupted_l2 = "7SI234567" + l2[9:13] + "9OO515" + l2[19:]
    fake_boxes = [
        OCRBox(text=l1, confidence=0.99, bbox=[[10, 10], [500, 10], [500, 40], [10, 40]]),
        OCRBox(text=corrupted_l2, confidence=0.98, bbox=[[10, 60], [500, 60], [500, 90], [10, 90]]),
    ]

    pipeline = build_default_pipeline()
    with patch.object(pipeline._ocr_engine, "recognize", return_value=fake_boxes):
        result = pipeline.parse_image(img_path, use_llm=False)

    assert result.validation.used_llm is False
    assert result.validation.is_valid is True
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.full_document_number == "751234567"
    assert result.fields.document_series == "75"
    assert result.fields.document_number == "1234567"
    assert result.fields.date_of_birth == "1990-05-15"
    assert any("OCR-B twin correction" in c for c in result.validation.corrections)


def test_multipass_fallback_recovers_checksums_without_llm(tmp_path: Path) -> None:
    img_path = tmp_path / "degraded_passport.png"
    l1, l2 = render_synthetic_passport(img_path)

    broken_l2 = "999999999" + l2[9:13] + "000000" + l2[19:]
    bad_boxes = [
        OCRBox(text=l1, confidence=0.70, bbox=[[10, 10], [500, 10], [500, 40], [10, 40]]),
        OCRBox(text=broken_l2, confidence=0.65, bbox=[[10, 60], [500, 60], [500, 90], [10, 90]]),
    ]
    clean_boxes = [
        OCRBox(text=l1, confidence=0.99, bbox=[[10, 10], [500, 10], [500, 40], [10, 40]]),
        OCRBox(text=l2, confidence=0.98, bbox=[[10, 60], [500, 60], [500, 90], [10, 90]]),
    ]

    call_count = 0
    recorded_shapes: list[tuple[int, int]] = []

    def staged_recognize(image):
        nonlocal call_count
        call_count += 1
        recorded_shapes.append(image.shape[:2])
        if call_count <= 3:
            return bad_boxes
        return clean_boxes

    debug_dir = tmp_path / "debug_multipass"
    pipeline = build_default_pipeline()
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=staged_recognize),
        patch.object(pipeline._mrz_detector, "detect_lines", return_value=[]),
        patch.object(
            pipeline._llm_validator,
            "validate",
            side_effect=AssertionError("LLM must not be called"),
        ),
    ):
        result = pipeline.parse_image(img_path, use_llm=False, save_debug_dir=debug_dir)

    assert call_count == 4
    assert all(h < w * 0.45 for h, w in recorded_shapes)
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.full_document_number == "751234567"
    assert result.validation.is_valid is True
    assert result.validation.used_llm is False
    assert any(
        "Multi-pass deterministic fallback (mrz_multipass_otsu)" in c for c in result.validation.corrections
    )
    assert (debug_dir / "degraded_passport_mrz_multipass_sharpened.png").exists()
    assert (debug_dir / "degraded_passport_mrz_multipass_otsu.png").exists()


def test_multipass_fallback_real_ocr_on_shadowed_low_contrast_mrz(tmp_path: Path) -> None:
    img_path = tmp_path / "shadowed_low_contrast.png"
    l1, l2 = render_synthetic_passport(img_path)

    img = cv2.imread(str(img_path))
    assert img is not None
    h, w = img.shape[:2]
    gradient = np.tile(np.linspace(0.95, 0.35, w, dtype=np.float32), (h, 1))
    for ch in range(3):
        img[:, :, ch] = np.clip(img[:, :, ch].astype(np.float32) * gradient + 20.0, 0, 255).astype(np.uint8)
    img[int(h * 0.6) :, :] = cv2.GaussianBlur(img[int(h * 0.6) :, :], (3, 3), 0.8)
    cv2.imwrite(str(img_path), img)

    pipeline = build_default_pipeline()
    result = pipeline.parse_image(img_path, use_llm=False)

    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.mrz.raw_lines == [l1, l2]
    assert result.fields.surname == "IVANOV"
    assert result.fields.full_document_number == "751234567"
    assert result.validation.is_valid is True
    assert result.validation.used_llm is False


def test_full_page_multipass_fallback_recovers_checksums(tmp_path: Path) -> None:
    img_path = tmp_path / "full_multipass_passport.png"
    l1, l2 = render_synthetic_passport(img_path)

    broken_l2 = "999999999" + l2[9:13] + "000000" + l2[19:]
    bad_boxes = [
        OCRBox(text=l1, confidence=0.60, bbox=[[10, 10], [500, 10], [500, 40], [10, 40]]),
        OCRBox(text=broken_l2, confidence=0.60, bbox=[[10, 60], [500, 60], [500, 90], [10, 90]]),
    ]
    clean_boxes = [
        OCRBox(text=l1, confidence=0.99, bbox=[[10, 10], [500, 10], [500, 40], [10, 40]]),
        OCRBox(text=l2, confidence=0.98, bbox=[[10, 60], [500, 60], [500, 90], [10, 90]]),
    ]

    call_count = 0

    def staged_recognize(_image):
        nonlocal call_count
        call_count += 1
        if call_count <= 10:
            return bad_boxes
        return clean_boxes

    pipeline = build_default_pipeline()
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=staged_recognize),
        patch.object(pipeline._mrz_detector, "detect_lines", return_value=[]),
    ):
        result = pipeline.parse_image(img_path, use_llm=False)

    assert call_count == 11
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.validation.is_valid is True
    assert any(
        "Multi-pass deterministic fallback (full_multipass_otsu)" in c for c in result.validation.corrections
    )


def test_glare_and_shadow_suppression_real_ocr_on_laminated_mrz(tmp_path: Path) -> None:
    img_path = tmp_path / "glare_shadow_passport.png"
    l1, l2 = render_synthetic_passport(img_path)

    img = cv2.imread(str(img_path))
    assert img is not None
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]

    # Strong uneven ambient light (bright left -> deep shadow right)
    ambient = np.tile(np.linspace(1.0, 0.14, w, dtype=np.float32), (h, 1))
    degraded = img.astype(np.float32) * ambient[:, :, None]

    # Specular lamination glare hotspots across the MRZ zone
    blob1 = np.exp(-(((xx - 260.0) / 140.0) ** 2 + ((yy - 635.0) / 45.0) ** 2))
    blob2 = np.exp(-(((xx - 520.0) / 160.0) ** 2 + ((yy - 690.0) / 45.0) ** 2))
    glare_mask = np.clip(0.92 * np.maximum(blob1, blob2), 0.0, 0.92)
    degraded = degraded * (1.0 - glare_mask[:, :, None]) + 252.0 * glare_mask[:, :, None]
    degraded_u8 = np.clip(degraded, 0, 255).astype(np.uint8)
    cv2.imwrite(str(img_path), degraded_u8)

    pipeline = build_default_pipeline()
    result = pipeline.parse_image(img_path, use_llm=False)

    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.mrz.raw_lines == [l1, l2]
    assert result.fields.surname == "IVANOV"
    assert result.fields.full_document_number == "751234567"
    assert result.validation.is_valid is True
    assert result.validation.used_llm is False
