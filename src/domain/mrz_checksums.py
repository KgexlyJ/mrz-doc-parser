from __future__ import annotations

import datetime as dt
import re
from typing import Optional

_MRZ_WEIGHTS = (7, 3, 1)

DIGIT_CONFUSIONS = str.maketrans(
    {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "Z": "2",
        "S": "5",
        "G": "6",
        "B": "8",
    }
)

ALPHA_CONFUSIONS = str.maketrans(
    {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "8": "B",
    }
)


def mrz_char_value(ch: str) -> int:
    """Return ICAO 9303 numeric weight value for a single MRZ character."""
    if ch == "<":
        return 0
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    return 0


def compute_check_digit(field: str) -> str:
    """Compute ICAO 9303 modulo-10 check digit using 7-3-1 weights."""
    total = sum(mrz_char_value(ch) * _MRZ_WEIGHTS[idx % 3] for idx, ch in enumerate(field))
    return str(total % 10)


def verify_check_digit(field: str, check_char: str) -> bool:
    """Verify ICAO 9303 check digit against a field, allowing '<' when field is all fillers."""
    norm_check = check_char.translate(DIGIT_CONFUSIONS)
    if norm_check == "<" and all(c == "<" for c in field):
        return True
    if not ("0" <= norm_check <= "9"):
        return False
    return compute_check_digit(field) == norm_check


def clean_mrz_line(line: str) -> str:
    """Normalize MRZ OCR line by stripping whitespace and unifying filler chevrons."""
    cleaned = line.strip().upper()
    cleaned = cleaned.replace("«", "<").replace("»", "<").replace("‹", "<").replace("›", "<").replace(" ", "")
    return re.sub(r"[^A-Z0-9<]", "<", cleaned)


def normalize_digits(value: str) -> str:
    return value.translate(DIGIT_CONFUSIONS)


def normalize_alpha(value: str) -> str:
    return value.translate(ALPHA_CONFUSIONS)


def parse_names(name_field: str) -> tuple[Optional[str], Optional[str]]:
    """Split ICAO 9303 name field ('SURNAME<<GIVEN<NAMES') into surname and given names."""
    normalized = normalize_alpha(name_field)
    parts = normalized.split("<<", maxsplit=1)
    surname = parts[0].replace("<", " ").strip() or None
    given = None
    if len(parts) > 1:
        given = re.sub(r"\s+", " ", parts[1].replace("<", " ").strip()) or None
    if surname:
        surname = re.sub(r"\s+", " ", surname)
    return surname, given


def parse_mrz_date(yymmdd: str, is_birth_date: bool) -> Optional[str]:
    """Convert YYMMDD MRZ date into ISO 8601 YYYY-MM-DD with century disambiguation."""
    digits = normalize_digits(yymmdd)
    if not re.fullmatch(r"\d{6}", digits):
        return None
    yy, mm, dd = int(digits[0:2]), int(digits[2:4]), int(digits[4:6])

    current_year = dt.date.today().year
    current_yy = current_year % 100
    current_century = (current_year // 100) * 100

    if is_birth_date:
        year = (current_century - 100 + yy) if yy > current_yy else (current_century + yy)
    else:
        year = (current_century - 100 + yy) if yy > current_yy + 40 else (current_century + yy)

    try:
        return dt.date(year, mm, dd).isoformat()
    except ValueError:
        return None


def fit_line_length(line: str, target_len: int) -> str:
    """Pad with '<' or truncate an MRZ line to exact ICAO length."""
    if len(line) == target_len:
        return line
    if len(line) < target_len:
        return line + ("<" * (target_len - len(line)))
    return line[:target_len]
