from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from src.adapters.opencv_preprocessor import OpenCVPreprocessor
from src.application.parsing_pipeline import PassportParsingPipeline
from src.domain.mrz_checksums import compute_check_digit
from src.domain.mrz_consensus import MRZFrameCandidate, resolve_mrz_consensus
from src.domain.schemas import DocumentType, OCRBox


def _build_valid_td3() -> tuple[str, str]:
    doc_num = "751234567"
    dob = "900515"
    exp = "300515"
    doc_chk = compute_check_digit(doc_num)
    dob_chk = compute_check_digit(dob)
    exp_chk = compute_check_digit(exp)
    opt = "<" * 14
    comp_chk = compute_check_digit(doc_num + doc_chk + dob + dob_chk + exp + exp_chk + opt + "<")
    l1 = "P<RUSIVANOV<<IVAN" + "<" * 27
    l2 = f"{doc_num}{doc_chk}RUS{dob}{dob_chk}M{exp}{exp_chk}{opt}<{comp_chk}"
    return l1, l2


def _build_valid_td1() -> tuple[str, str, str]:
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
    return l1, l2, l3


_VALID_TD3_L1, _VALID_TD3_L2 = _build_valid_td3()
_VALID_TD1_L1, _VALID_TD1_L2, _VALID_TD1_L3 = _build_valid_td1()


def _make_ocr_boxes(lines: list[str]) -> list[OCRBox]:
    boxes: list[OCRBox] = []
    for idx, line in enumerate(lines):
        y1 = 10.0 + idx * 30.0
        y2 = y1 + 20.0
        boxes.append(
            OCRBox(
                text=line,
                confidence=0.95,
                bbox=[[10.0, y1], [500.0, y1], [500.0, y2], [10.0, y2]],
            )
        )
    return boxes


def test_consensus_recovers_valid_td3_when_no_single_frame_passes_checksums() -> None:
    candidates = [
        MRZFrameCandidate(
            lines=["P<RUSIVAMOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<", _VALID_TD3_L2],
            focus_score=110.0,
            frame_index=0,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD3_L1, "7512349" + _VALID_TD3_L2[7:]],
            focus_score=115.0,
            frame_index=1,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD3_L1, _VALID_TD3_L2[:15] + "9" + _VALID_TD3_L2[16:]],
            focus_score=120.0,
            frame_index=2,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD3_L1, _VALID_TD3_L2[:23] + "9" + _VALID_TD3_L2[24:]],
            focus_score=105.0,
            frame_index=3,
        ),
    ]

    result = resolve_mrz_consensus(candidates)
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.mrz.raw_lines == [_VALID_TD3_L1, _VALID_TD3_L2]
    assert result.mrz.surname == "IVANOV"
    assert result.mrz.document_number == "751234567"
    assert result.mrz.date_of_birth == "1990-05-15"
    assert result.frames_used == 4
    assert result.disagreements_resolved == 4
    assert any("temporal consensus" in c.lower() for c in result.mrz.corrections)


def test_consensus_supports_td1_and_ignores_format_outlier() -> None:
    candidates = [
        MRZFrameCandidate(
            lines=[_VALID_TD1_L1, _VALID_TD1_L2, "MUSTERMANM<<ERIKA<<<<<<<<<<<<<"],
            focus_score=95.0,
            frame_index=0,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD1_L1, _VALID_TD1_L2[:3] + "9" + _VALID_TD1_L2[4:], _VALID_TD1_L3],
            focus_score=98.0,
            frame_index=1,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD1_L1, _VALID_TD1_L2, _VALID_TD1_L3],
            focus_score=102.0,
            frame_index=2,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD3_L1, _VALID_TD3_L2],
            focus_score=80.0,
            frame_index=3,
        ),
    ]

    result = resolve_mrz_consensus(candidates)
    assert result.mrz is not None
    assert result.mrz.format == "TD1"
    assert result.mrz.checksums_valid is True
    assert result.mrz.surname == "MUSTERMANN"
    assert result.frames_used == 3


def test_consensus_tie_breaker_prefers_higher_focus_and_valid_checksums() -> None:
    candidates = [
        MRZFrameCandidate(
            lines=["P<RUSIVAMOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<", _VALID_TD3_L2],
            focus_score=60.0,
            frame_index=0,
        ),
        MRZFrameCandidate(
            lines=["P<RUSIVAMOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<", _VALID_TD3_L2],
            focus_score=65.0,
            frame_index=1,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD3_L1, _VALID_TD3_L2],
            focus_score=140.0,
            frame_index=2,
        ),
        MRZFrameCandidate(
            lines=[_VALID_TD3_L1, _VALID_TD3_L2],
            focus_score=150.0,
            frame_index=3,
        ),
    ]

    result = resolve_mrz_consensus(candidates)
    assert result.mrz is not None
    assert result.mrz.surname == "IVANOV"


def test_consensus_aligns_leading_clipped_character() -> None:
    clipped_l1 = _VALID_TD3_L1[1:]  # Missing leading 'P' -> 43 chars
    candidates = [
        MRZFrameCandidate(lines=[_VALID_TD3_L1, _VALID_TD3_L2], focus_score=120.0, frame_index=0),
        MRZFrameCandidate(lines=[clipped_l1, _VALID_TD3_L2], focus_score=100.0, frame_index=1),
        MRZFrameCandidate(lines=[_VALID_TD3_L1, _VALID_TD3_L2], focus_score=115.0, frame_index=2),
    ]

    result = resolve_mrz_consensus(candidates)
    assert result.mrz is not None
    assert result.mrz.raw_lines == [_VALID_TD3_L1, _VALID_TD3_L2]
    assert result.mrz.checksums_valid is True


def test_pipeline_parse_frames_resolves_noisy_frames_without_multipass() -> None:
    dummy_frame = np.full((300, 450, 3), 240, dtype=np.uint8)
    per_frame_ocr = [
        _make_ocr_boxes(
            ["P<RUSIVAMOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<", _VALID_TD3_L2[:23] + "9" + _VALID_TD3_L2[24:]]
        ),
        _make_ocr_boxes([_VALID_TD3_L1, "7512349" + _VALID_TD3_L2[7:]]),
        _make_ocr_boxes([_VALID_TD3_L1, _VALID_TD3_L2[:15] + "9" + _VALID_TD3_L2[16:]]),
        _make_ocr_boxes([_VALID_TD3_L1, _VALID_TD3_L2[:-1] + "9"]),
    ]

    ocr_mock = MagicMock()
    # Every frame individually fails checksums, so Stage 1 evaluates both mrz_crop and deskewed crop per frame
    ocr_mock.recognize.side_effect = [
        per_frame_ocr[0],
        per_frame_ocr[0],
        per_frame_ocr[1],
        per_frame_ocr[1],
        per_frame_ocr[2],
        per_frame_ocr[2],
        per_frame_ocr[3],
        per_frame_ocr[3],
    ]
    preprocessor = OpenCVPreprocessor()
    preprocessor.build_multipass = MagicMock(  # type: ignore[method-assign]
        side_effect=AssertionError("Multipass should not run when consensus succeeds")
    )
    detector_mock = MagicMock()
    detector_mock.detect_lines.side_effect = AssertionError("FastMRZ should not run when consensus succeeds")

    pipeline = PassportParsingPipeline(
        preprocessor=preprocessor,
        ocr_engine=ocr_mock,
        mrz_detector=detector_mock,
        llm_validator=MagicMock(),
    )

    result = pipeline.parse_frames(
        images=[dummy_frame, dummy_frame, dummy_frame, dummy_frame],
        focus_scores=[100.0, 110.0, 120.0, 130.0],
        source_label="camera:0",
        use_llm=False,
    )

    assert result.document_type == DocumentType.PASSPORT_TD3
    assert result.mrz is not None
    assert result.mrz.checksums_valid is True
    assert result.fields.surname == "IVANOV"
    assert result.fields.document_number == "1234567"
    assert result.validation.is_valid is True

    with pytest.raises(ValueError, match="cannot be empty"):
        pipeline.parse_frames(images=[], use_llm=False)
