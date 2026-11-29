from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image, ImageDraw, ImageFont

from src.local_llm import _validate_local_url, validate_with_local_llm
from src.mrz_parser import compute_check_digit
from src.pipeline import PassportParsingPipeline
from src.schemas import DocumentType, MRZData


def _render_synthetic_passport(output_path: Path) -> tuple[str, str]:
    img = Image.new("RGB", (1200, 820), color=(248, 248, 245))
    draw = ImageDraw.Draw(img)

    try:
        font_hdr = ImageFont.truetype("arial.ttf", 28)
        font_val = ImageFont.truetype("arial.ttf", 32)
        font_mrz = ImageFont.truetype("consola.ttf", 30)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_val = ImageFont.load_default()
        font_mrz = ImageFont.load_default()

    draw.text((60, 40), "PASSPORT / PASPORT", fill=(20, 40, 90), font=font_hdr)
    draw.text((60, 120), "Surname: IVANOV", fill=(10, 10, 10), font=font_val)
    draw.text((60, 175), "Given names: IVAN", fill=(10, 10, 10), font=font_val)
    draw.text((60, 230), "Date of birth: 15.05.1990", fill=(10, 10, 10), font=font_val)
    draw.text((60, 285), "Passport No: 75 1234567", fill=(10, 10, 10), font=font_val)

    doc_num = "751234567"
    dob = "900515"
    exp = "300515"
    doc_chk = compute_check_digit(doc_num)
    dob_chk = compute_check_digit(dob)
    exp_chk = compute_check_digit(exp)
    opt = "<" * 14
    comp_chk = compute_check_digit(doc_num + doc_chk + dob + dob_chk + exp + exp_chk + opt + "<")

    l1 = "P<RUSIVANOV<<IVAN" + "<" * (44 - len("P<RUSIVANOV<<IVAN"))
    l2 = f"{doc_num}{doc_chk}RUS{dob}{dob_chk}M{exp}{exp_chk}{opt}<{comp_chk}"

    draw.text((40, 620), l1, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 680), l2, fill=(0, 0, 0), font=font_mrz)

    img.save(output_path)
    return l1, l2


def test_local_url_security_policy() -> None:
    assert _validate_local_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert _validate_local_url("http://localhost:11434") == "http://localhost:11434"
    with pytest.raises(ValueError, match="Privacy violation"):
        _validate_local_url("https://api.openai.com/v1")


def test_end_to_end_synthetic_passport_pipeline(tmp_path: Path) -> None:
    img_path = tmp_path / "synthetic_passport.png"
    l1, l2 = _render_synthetic_passport(img_path)

    pipeline = PassportParsingPipeline()
    result = pipeline.parse_image(img_path, use_llm=False)

    assert result.document_type == DocumentType.PASSPORT_TD3
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.surname == "IVANOV"
    assert result.fields.given_names == "IVAN"
    assert result.fields.full_name == "IVANOV IVAN"
    assert result.fields.date_of_birth == "1990-05-15"
    assert result.fields.document_series == "75"
    assert result.fields.document_number == "1234567"
    assert result.fields.full_document_number == "751234567"
    assert result.fields.mrz_raw == f"{l1}\n{l2}"
    assert result.validation.is_valid is True
    assert result.validation.used_llm is False


def test_local_llm_validation_with_mock_ollama() -> None:
    mrz = MRZData(
        format="TD3",
        raw_lines=["P<RUSIVANOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<", "7512345670RUS9005152M3005155<<<<<<<<<<<<<<02"],
        issuing_country="RUS",
        surname="IVANOV",
        given_names="IVAN",
        document_number="751234567",
        date_of_birth="1990-05-15",
        checksums_valid=True,
        checksum_details={"document_number": True, "date_of_birth": True, "expiry_date": True, "composite": True},
    )

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {
        "response": (
            '{"surname": "ИВАНОВ", "given_names": "ИВАН", "patronymic": "ИВАНОВИЧ", '
            '"full_name": "ИВАНОВ ИВАН ИВАНОВИЧ", "date_of_birth": "1990-05-15", '
            '"document_series": "75", "document_number": "1234567", "full_document_number": "751234567", '
            '"warnings": [], "corrections": ["Restored Cyrillic FIO from visual OCR"]}'
        )
    }
    mock_post_resp.raise_for_status.return_value = None

    with (
        patch("src.local_llm.list_local_ollama_models", return_value=["qwen2.5:3b"]),
        patch("src.local_llm.httpx.post", return_value=mock_post_resp),
    ):
        fields, report = validate_with_local_llm(
            document_type=DocumentType.PASSPORT_TD3,
            mrz=mrz,
            ocr_lines=["ИВАНОВ ИВАН ИВАНОВИЧ", "15.05.1990", "75 1234567"],
            visual_hints={"date_of_birth": "1990-05-15", "document_series": "75", "document_number": "1234567"},
            model="auto",
        )

    assert report.used_llm is True
    assert report.llm_model == "qwen2.5:3b"
    assert fields.full_name == "ИВАНОВ ИВАН ИВАНОВИЧ"
    assert fields.patronymic == "ИВАНОВИЧ"
    assert fields.document_series == "75"
    assert fields.document_number == "1234567"


def _render_synthetic_eu_id_card(output_path: Path) -> list[str]:
    img = Image.new("RGB", (1050, 680), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)

    try:
        font_hdr = ImageFont.truetype("arial.ttf", 24)
        font_val = ImageFont.truetype("arial.ttf", 28)
        font_mrz = ImageFont.truetype("consola.ttf", 28)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_val = ImageFont.load_default()
        font_mrz = ImageFont.load_default()

    draw.text((50, 35), "PERSONALAUSWEIS / IDENTITY CARD", fill=(20, 40, 90), font=font_hdr)
    draw.text((50, 100), "MUSTERMANN", fill=(10, 10, 10), font=font_val)
    draw.text((50, 145), "ERIKA", fill=(10, 10, 10), font=font_val)
    draw.text((50, 195), "12.08.1985", fill=(10, 10, 10), font=font_val)
    draw.text((50, 245), "T22000129", fill=(10, 10, 10), font=font_val)

    doc_num = "T22000129"
    doc_chk = compute_check_digit(doc_num)
    l1 = f"IDDEU{doc_num}{doc_chk}" + "<" * 15

    dob = "850812"
    exp = "311031"
    dob_chk = compute_check_digit(dob)
    exp_chk = compute_check_digit(exp)
    opt2 = "<" * 11
    comp_chk = compute_check_digit(l1[5:30] + dob + dob_chk + exp + exp_chk + opt2)
    l2 = f"{dob}{dob_chk}F{exp}{exp_chk}DEU{opt2}{comp_chk}"
    l3 = "MUSTERMANN<<ERIKA<<<<<<<<<<<<<"

    draw.text((40, 440), l1, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 490), l2, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 540), l3, fill=(0, 0, 0), font=font_mrz)

    img.save(output_path)
    return [l1, l2, l3]


def test_end_to_end_synthetic_eu_id_card_pipeline(tmp_path: Path) -> None:
    img_path = tmp_path / "synthetic_eu_id.png"
    mrz_lines = _render_synthetic_eu_id_card(img_path)

    pipeline = PassportParsingPipeline()
    result = pipeline.parse_image(img_path, use_llm=False)

    assert result.document_type == DocumentType.ID_CARD_TD1
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.surname == "MUSTERMANN"
    assert result.fields.given_names == "ERIKA"
    assert result.fields.full_name == "MUSTERMANN ERIKA"
    assert result.fields.date_of_birth == "1985-08-12"
    assert result.fields.document_series is None
    assert result.fields.document_number == "T22000129"
    assert result.fields.full_document_number == "T22000129"
    assert result.fields.mrz_raw == "\n".join(mrz_lines)
    assert result.validation.is_valid is True


def test_mrz_first_runs_ocr_only_on_bottom_crop(tmp_path: Path) -> None:
    img_path = tmp_path / "passport_with_watermarks.png"
    _render_synthetic_passport(img_path)

    # Add noisy watermark-like lines in the upper visual zone
    img = Image.open(img_path)
    draw = ImageDraw.Draw(img)
    draw.text((200, 80), "WATERMARK SPECIMEN 12345", fill=(140, 140, 140))
    draw.text((200, 340), "SECURITY HOLOGRAM OVERLAY", fill=(140, 140, 140))
    img.save(img_path)

    pipeline = PassportParsingPipeline()
    recorded_shapes: list[tuple[int, int]] = []
    original_recognize = pipeline._ocr_engine.recognize

    def spy_recognize(image):
        recorded_shapes.append(image.shape[:2])
        return original_recognize(image)

    fastmrz_spy = MagicMock(side_effect=AssertionError("FastMRZ should not run when MRZ-First succeeds"))
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=spy_recognize),
        patch.object(pipeline, "_detect_mrz_with_fastmrz", fastmrz_spy),
    ):
        result = pipeline.parse_image(img_path, use_llm=False)

    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.surname == "IVANOV"
    assert len(recorded_shapes) == 1
    # Full preprocessed image height is ~820 (or scaled up to 900w -> 615h); crop is ~40% of height
    crop_h, crop_w = recorded_shapes[0]
    assert crop_h < crop_w * 0.40
    assert "WATERMARK SPECIMEN" not in "\n".join(result.ocr_text_lines)


def test_mrz_first_falls_back_to_full_page_when_mrz_not_in_bottom_crop(tmp_path: Path) -> None:
    img_path = tmp_path / "top_mrz_passport.png"
    img = Image.new("RGB", (1200, 820), color=(248, 248, 245))
    draw = ImageDraw.Draw(img)

    try:
        font_mrz = ImageFont.truetype("consola.ttf", 30)
    except OSError:
        font_mrz = ImageFont.load_default()

    doc_num = "751234567"
    dob = "900515"
    exp = "300515"
    doc_chk = compute_check_digit(doc_num)
    dob_chk = compute_check_digit(dob)
    exp_chk = compute_check_digit(exp)
    opt = "<" * 14
    comp_chk = compute_check_digit(doc_num + doc_chk + dob + dob_chk + exp + exp_chk + opt + "<")
    l1 = "P<RUSPETROV<<IVAN" + "<" * (44 - len("P<RUSPETROV<<IVAN"))
    l2 = f"{doc_num}{doc_chk}RUS{dob}{dob_chk}M{exp}{exp_chk}{opt}<{comp_chk}"

    # Place MRZ in the upper half so Stage 1 bottom crop misses it and Stage 2 fallback is exercised
    draw.text((40, 120), l1, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 180), l2, fill=(0, 0, 0), font=font_mrz)
    img.save(img_path)

    pipeline = PassportParsingPipeline()
    recorded_shapes: list[tuple[int, int]] = []
    original_recognize = pipeline._ocr_engine.recognize

    def spy_recognize(image):
        recorded_shapes.append(image.shape[:2])
        return original_recognize(image)

    # First verify Stage 2 FastMRZ fallback recovers MRZ when bottom crop misses it
    with patch.object(pipeline._ocr_engine, "recognize", side_effect=spy_recognize):
        result_fastmrz = pipeline.parse_image(img_path, use_llm=False)

    assert result_fastmrz.mrz is not None
    assert result_fastmrz.mrz.checksums_valid is True
    assert result_fastmrz.fields.surname == "PETROV"
    assert len(recorded_shapes) == 2
    assert all(h < 400 for h, _ in recorded_shapes)

    # Then verify Stage 2 full-page RapidOCR fallback runs if FastMRZ also returns None
    recorded_shapes.clear()
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=spy_recognize),
        patch.object(pipeline, "_detect_mrz_with_fastmrz", return_value=None),
    ):
        result_full = pipeline.parse_image(img_path, use_llm=False)

    assert result_full.mrz is not None
    assert result_full.mrz.checksums_valid is True
    assert result_full.fields.surname == "PETROV"
    # Stage 1 ran on cropped bottom strips, then Stage 2 ran on full image (height == 820)
    assert any(h >= 800 for h, _ in recorded_shapes)


def test_pipeline_ocr_b_twin_correction_without_llm(tmp_path: Path) -> None:
    from src.ocr import OCRBox

    img_path = tmp_path / "twin_corrupted_passport.png"
    l1, l2 = _render_synthetic_passport(img_path)

    # Simulate RapidOCR misreading '751234567' as '7SI234567' and '900515' as '9OO515'
    corrupted_l2 = "7SI234567" + l2[9:13] + "9OO515" + l2[19:]
    fake_boxes = [
        OCRBox(text=l1, confidence=0.99, bbox=[[10, 10], [500, 10], [500, 40], [10, 40]]),
        OCRBox(text=corrupted_l2, confidence=0.98, bbox=[[10, 60], [500, 60], [500, 90], [10, 90]]),
    ]

    pipeline = PassportParsingPipeline()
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
    from src.ocr import OCRBox

    img_path = tmp_path / "degraded_passport.png"
    l1, l2 = _render_synthetic_passport(img_path)

    # Corrupt multiple non-twin characters so Pass 1 + twin correction cannot pass checksums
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
        # Calls 1-2: Stage 1 MRZ-First (mrz_crop, deskewed crop) fail checksums
        # Call 3: mrz_multipass sharpened still fails checksums
        # Call 4: mrz_multipass otsu recovers valid MRZ
        if call_count <= 3:
            return bad_boxes
        return clean_boxes

    debug_dir = tmp_path / "debug_multipass"
    pipeline = PassportParsingPipeline()
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=staged_recognize),
        patch.object(pipeline, "_detect_mrz_with_fastmrz", return_value=None),
        patch("src.pipeline.validate_with_local_llm", side_effect=AssertionError("LLM must not be called")),
    ):
        result = pipeline.parse_image(img_path, use_llm=False, save_debug_dir=debug_dir)

    assert call_count == 4
    # All 4 calls ran on cropped bottom MRZ zone, avoiding expensive full-page OCR
    assert all(h < w * 0.45 for h, w in recorded_shapes)
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.full_document_number == "751234567"
    assert result.validation.is_valid is True
    assert result.validation.used_llm is False
    assert any("Multi-pass deterministic fallback (mrz_multipass_otsu)" in c for c in result.validation.corrections)
    assert (debug_dir / "degraded_passport_mrz_multipass_sharpened.png").exists()
    assert (debug_dir / "degraded_passport_mrz_multipass_otsu.png").exists()


def test_multipass_fallback_real_ocr_on_shadowed_low_contrast_mrz(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    img_path = tmp_path / "shadowed_low_contrast.png"
    l1, l2 = _render_synthetic_passport(img_path)

    # Apply severe uneven shadow + low contrast + slight blur to the MRZ region
    img = cv2.imread(str(img_path))
    assert img is not None
    h, w = img.shape[:2]
    gradient = np.tile(np.linspace(0.95, 0.35, w, dtype=np.float32), (h, 1))
    for ch in range(3):
        img[:, :, ch] = np.clip(img[:, :, ch].astype(np.float32) * gradient + 20.0, 0, 255).astype(np.uint8)
    img[int(h * 0.6) :, :] = cv2.GaussianBlur(img[int(h * 0.6) :, :], (3, 3), 0.8)
    cv2.imwrite(str(img_path), img)

    pipeline = PassportParsingPipeline()
    result = pipeline.parse_image(img_path, use_llm=False)

    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.mrz.raw_lines == [l1, l2]
    assert result.fields.surname == "IVANOV"
    assert result.fields.full_document_number == "751234567"
    assert result.validation.is_valid is True
    assert result.validation.used_llm is False


def test_full_page_multipass_fallback_recovers_checksums(tmp_path: Path) -> None:
    from src.ocr import OCRBox

    img_path = tmp_path / "full_multipass_passport.png"
    l1, l2 = _render_synthetic_passport(img_path)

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
        # Calls 1-2: Stage 1 (mrz_crop, deskewed crop)
        # Calls 3-5: Stage 2b (mrz_multipass sharpened, otsu, adaptive)
        # Calls 6-7: Stage 2c full-page (enhanced, oriented)
        # Call 8: Stage 2c full_multipass sharpened
        # Call 9: Stage 2c full_multipass otsu -> succeeds!
        if call_count <= 8:
            return bad_boxes
        return clean_boxes

    pipeline = PassportParsingPipeline()
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=staged_recognize),
        patch.object(pipeline, "_detect_mrz_with_fastmrz", return_value=None),
    ):
        result = pipeline.parse_image(img_path, use_llm=False)

    assert call_count == 9
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.validation.is_valid is True
    assert any("Multi-pass deterministic fallback (full_multipass_otsu)" in c for c in result.validation.corrections)

