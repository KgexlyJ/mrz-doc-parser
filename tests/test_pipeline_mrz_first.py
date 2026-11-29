from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from main import build_default_pipeline
from PIL import Image, ImageDraw
from src.adapters.ollama_llm_adapter import validate_local_url, validate_with_local_llm
from src.domain.schemas import DocumentType, MRZData

from tests.document_renderer import render_synthetic_eu_id_card, render_synthetic_passport


def test_local_url_security_policy() -> None:
    assert validate_local_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_local_url("http://localhost:11434") == "http://localhost:11434"
    with pytest.raises(ValueError, match="Privacy violation"):
        validate_local_url("https://api.openai.com/v1")


def test_end_to_end_synthetic_passport_pipeline(tmp_path: Path) -> None:
    img_path = tmp_path / "synthetic_passport.png"
    l1, l2 = render_synthetic_passport(img_path)

    pipeline = build_default_pipeline()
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
        raw_lines=[
            "P<RUSIVANOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<",
            "7512345670RUS9005152M3005155<<<<<<<<<<<<<<02",
        ],
        issuing_country="RUS",
        surname="IVANOV",
        given_names="IVAN",
        document_number="751234567",
        date_of_birth="1990-05-15",
        checksums_valid=True,
        checksum_details={
            "document_number": True,
            "date_of_birth": True,
            "expiry_date": True,
            "composite": True,
        },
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
        patch("src.adapters.ollama_llm_adapter.list_local_ollama_models", return_value=["qwen2.5:3b"]),
        patch("src.adapters.ollama_llm_adapter.httpx.post", return_value=mock_post_resp),
    ):
        fields, report = validate_with_local_llm(
            document_type=DocumentType.PASSPORT_TD3,
            mrz=mrz,
            ocr_lines=["ИВАНОВ ИВАН ИВАНОВИЧ", "15.05.1990", "75 1234567"],
            visual_hints={
                "date_of_birth": "1990-05-15",
                "document_series": "75",
                "document_number": "1234567",
            },
            model="auto",
        )

    assert report.used_llm is True
    assert report.llm_model == "qwen2.5:3b"
    assert fields.full_name == "ИВАНОВ ИВАН ИВАНОВИЧ"
    assert fields.patronymic == "ИВАНОВИЧ"
    assert fields.document_series == "75"
    assert fields.document_number == "1234567"


def test_end_to_end_synthetic_eu_id_card_pipeline(tmp_path: Path) -> None:
    img_path = tmp_path / "synthetic_eu_id.png"
    mrz_lines = render_synthetic_eu_id_card(img_path)

    pipeline = build_default_pipeline()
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
    render_synthetic_passport(img_path)

    img = Image.open(img_path)
    draw = ImageDraw.Draw(img)
    draw.text((200, 80), "WATERMARK SPECIMEN 12345", fill=(140, 140, 140))
    draw.text((200, 340), "SECURITY HOLOGRAM OVERLAY", fill=(140, 140, 140))
    img.save(img_path)

    pipeline = build_default_pipeline()
    recorded_shapes: list[tuple[int, int]] = []
    original_recognize = pipeline._ocr_engine.recognize

    def spy_recognize(image):
        recorded_shapes.append(image.shape[:2])
        return original_recognize(image)

    detector_spy = MagicMock(
        side_effect=AssertionError("MRZ detector should not run when MRZ-First succeeds")
    )
    with (
        patch.object(pipeline._ocr_engine, "recognize", side_effect=spy_recognize),
        patch.object(pipeline._mrz_detector, "detect_lines", detector_spy),
    ):
        result = pipeline.parse_image(img_path, use_llm=False)

    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.surname == "IVANOV"
    assert len(recorded_shapes) == 1
    crop_h, crop_w = recorded_shapes[0]
    assert crop_h < crop_w * 0.40
    assert "WATERMARK SPECIMEN" not in "\n".join(result.ocr_text_lines)
