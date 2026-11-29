from __future__ import annotations

import re
from typing import Optional

from src.domain.mrz_checksums import clean_mrz_line
from src.domain.mrz_td1_parser import parse_td1
from src.domain.mrz_td2_parser import parse_td2
from src.domain.mrz_td3_parser import parse_td3
from src.domain.schemas import DocumentType, MRZData


def score_mrz(mrz: Optional[MRZData]) -> int:
    """Rank MRZ candidates by checksum validity and count of passing check digits."""
    if mrz is None:
        return -1
    score = sum(1 for v in mrz.checksum_details.values() if v)
    if mrz.checksums_valid:
        score += 10
    return score


def infer_document_type(mrz: Optional[MRZData]) -> DocumentType:
    """Map parsed MRZ format into domain DocumentType enum."""
    if mrz is None:
        return DocumentType.UNKNOWN
    if mrz.format == "TD3":
        return DocumentType.PASSPORT_TD3
    if mrz.format == "TD1":
        return DocumentType.ID_CARD_TD1
    if mrz.format == "TD2":
        return DocumentType.ID_CARD_TD2
    return DocumentType.UNKNOWN


def parse_mrz_lines(raw_lines: list[str]) -> Optional[MRZData]:
    """Parse 2-line (TD3/TD2) or 3-line (TD1) ICAO 9303 MRZ strings."""
    cleaned = [clean_mrz_line(line) for line in raw_lines if line and line.strip()]
    if len(cleaned) == 2:
        avg_len = (len(cleaned[0]) + len(cleaned[1])) / 2.0
        if avg_len >= 40:
            return parse_td3(cleaned)
        if 32 <= avg_len < 40:
            return parse_td2(cleaned)
    elif len(cleaned) == 3:
        avg_len = sum(len(line) for line in cleaned) / 3.0
        if 26 <= avg_len <= 34:
            return parse_td1(cleaned)
    return None


def _is_mrz_like_line(line: str) -> bool:
    cleaned = clean_mrz_line(line)
    if len(cleaned) < 25:
        return False
    if "<" in cleaned:
        return True
    return bool(re.fullmatch(r"[A-Z0-9<]{28,46}", cleaned))


def extract_mrz_from_ocr_lines(ocr_lines: list[str]) -> Optional[MRZData]:
    """Find and parse the highest-scoring MRZ block from general OCR lines."""
    candidates = [clean_mrz_line(line) for line in ocr_lines if _is_mrz_like_line(line)]
    if len(candidates) < 2:
        return None

    best_result: Optional[MRZData] = None
    best_score = -1

    for i in range(len(candidates) - 2):
        parsed = parse_mrz_lines(candidates[i : i + 3])
        score = score_mrz(parsed)
        if score > best_score:
            best_score = score
            best_result = parsed

    for i in range(len(candidates) - 1):
        parsed = parse_mrz_lines(candidates[i : i + 2])
        score = score_mrz(parsed)
        if score > best_score:
            best_score = score
            best_result = parsed

    return best_result
