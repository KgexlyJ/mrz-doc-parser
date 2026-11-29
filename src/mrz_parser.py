from __future__ import annotations

import datetime as dt
import itertools
import re
from typing import Callable, Iterator, Optional

from src.schemas import MRZData

_MRZ_WEIGHTS = (7, 3, 1)

_DIGIT_CONFUSIONS = str.maketrans(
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

_ALPHA_CONFUSIONS = str.maketrans(
    {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "8": "B",
    }
)

_OCR_B_TWIN_PAIRS: dict[str, str] = {
    "O": "0",
    "0": "O",
    "I": "1",
    "1": "I",
    "S": "5",
    "5": "S",
    "B": "8",
    "8": "B",
}


def mrz_char_value(ch: str) -> int:
    if ch == "<":
        return 0
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    return 0


def compute_check_digit(field: str) -> str:
    total = sum(mrz_char_value(ch) * _MRZ_WEIGHTS[idx % 3] for idx, ch in enumerate(field))
    return str(total % 10)


def verify_check_digit(field: str, check_char: str) -> bool:
    norm_check = check_char.translate(_DIGIT_CONFUSIONS)
    if norm_check == "<" and all(c == "<" for c in field):
        return True
    if not ("0" <= norm_check <= "9"):
        return False
    return compute_check_digit(field) == norm_check


def clean_mrz_line(line: str) -> str:
    cleaned = line.strip().upper()
    cleaned = (
        cleaned.replace("«", "<")
        .replace("»", "<")
        .replace("‹", "<")
        .replace("›", "<")
        .replace(" ", "")
    )
    return re.sub(r"[^A-Z0-9<]", "<", cleaned)


def _normalize_digits(value: str) -> str:
    return value.translate(_DIGIT_CONFUSIONS)


def _normalize_alpha(value: str) -> str:
    return value.translate(_ALPHA_CONFUSIONS)


def _parse_names(name_field: str) -> tuple[Optional[str], Optional[str]]:
    normalized = _normalize_alpha(name_field)
    parts = normalized.split("<<", maxsplit=1)
    surname = parts[0].replace("<", " ").strip() or None
    given = None
    if len(parts) > 1:
        given = re.sub(r"\s+", " ", parts[1].replace("<", " ").strip()) or None
    if surname:
        surname = re.sub(r"\s+", " ", surname)
    return surname, given


def _parse_mrz_date(yymmdd: str, is_birth_date: bool) -> Optional[str]:
    digits = _normalize_digits(yymmdd)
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


def _fit_line_length(line: str, target_len: int) -> str:
    if len(line) == target_len:
        return line
    if len(line) < target_len:
        return line + ("<" * (target_len - len(line)))
    return line[:target_len]


def _is_plausible_twin_combo(chars: list[str], positions: tuple[int, ...]) -> bool:
    """Allow multiple letter->digit fixes, but restrict digit->letter fixes to avoid spurious mod-10 collisions."""
    d2l_positions = [pos for pos in positions if chars[pos].isdigit()]
    if len(d2l_positions) <= 1:
        return True
    return len(d2l_positions) == 2 and all(pos < 2 for pos in d2l_positions)


def generate_twin_variants(
    value: str,
    max_edits: int = 5,
    plausible_only: bool = False,
) -> Iterator[tuple[str, int]]:
    """Yield OCR-B twin substitution candidates (O<->0, I<->1, S<->5, B<->8) ordered by edit distance."""
    ambiguous_indices = [idx for idx, ch in enumerate(value) if ch in _OCR_B_TWIN_PAIRS]
    if not ambiguous_indices or max_edits <= 0:
        return

    limit = min(max_edits, len(ambiguous_indices))
    chars = list(value)
    for num_edits in range(1, limit + 1):
        for positions in itertools.combinations(ambiguous_indices, num_edits):
            if plausible_only and not _is_plausible_twin_combo(chars, positions):
                continue
            candidate = chars.copy()
            for pos in positions:
                candidate[pos] = _OCR_B_TWIN_PAIRS[candidate[pos]]
            yield "".join(candidate), num_edits


def _twin_candidate_score(original: str, candidate: str) -> tuple[int, int]:
    """Prefer letter->digit replacements and higher digit density on checksum ties."""
    letter_to_digit = sum(
        1 for orig, cand in zip(original, candidate) if orig != cand and orig.isalpha() and cand.isdigit()
    )
    digit_count = sum(1 for ch in candidate if ch.isdigit())
    return (letter_to_digit, digit_count)


def correct_field_with_checksum(
    field: str,
    check_char: str,
    max_edits: int = 5,
    extra_validator: Optional[Callable[[str, str], bool]] = None,
) -> tuple[str, str, bool]:
    """Heuristically correct OCR-B twin confusions in a field until its ICAO check digit passes."""
    norm_check = check_char.translate(_DIGIT_CONFUSIONS)
    if verify_check_digit(field, norm_check):
        return field, norm_check, False

    if norm_check == "<" or not ("0" <= norm_check <= "9"):
        return field, norm_check, False

    best_fallback: Optional[str] = None
    best_fallback_edits: Optional[int] = None
    best_fallback_score: tuple[int, int] = (-1, -1)

    best_extra: Optional[str] = None
    best_extra_edits: Optional[int] = None
    best_extra_score: tuple[int, int] = (-1, -1)

    for candidate, num_edits in generate_twin_variants(field, max_edits=max_edits, plausible_only=True):
        if best_extra_edits is not None and num_edits > best_extra_edits:
            break
        if not verify_check_digit(candidate, norm_check):
            continue

        score = _twin_candidate_score(field, candidate)
        if extra_validator is not None and extra_validator(candidate, norm_check):
            if best_extra is None or score > best_extra_score:
                best_extra = candidate
                best_extra_edits = num_edits
                best_extra_score = score
        elif best_fallback_edits is None or num_edits == best_fallback_edits:
            if best_fallback is None or score > best_fallback_score:
                best_fallback = candidate
                best_fallback_edits = num_edits
                best_fallback_score = score

    if best_extra is not None:
        return best_extra, norm_check, True
    if best_fallback is not None:
        return best_fallback, norm_check, True
    return field, norm_check, False


def _correct_against_composite(
    field: str,
    build_composite_fn: Callable[[str], str],
    composite_check: str,
    max_edits: int = 4,
) -> tuple[str, bool]:
    """Heuristically correct OCR-B twins in a field covered only by the composite check digit."""
    if all(ch == "<" for ch in field):
        return field, False

    best_candidate: Optional[str] = None
    best_edits: Optional[int] = None
    best_score: tuple[int, int] = (-1, -1)

    for candidate, num_edits in generate_twin_variants(field, max_edits=max_edits, plausible_only=True):
        if best_edits is not None and num_edits > best_edits:
            break
        if verify_check_digit(build_composite_fn(candidate), composite_check):
            score = _twin_candidate_score(field, candidate)
            if best_candidate is None or score > best_score:
                best_candidate = candidate
                best_edits = num_edits
                best_score = score

    if best_candidate is not None:
        return best_candidate, True
    return field, False


def _parse_td3(lines: list[str]) -> MRZData:
    l1 = _fit_line_length(lines[0], 44)
    l2 = _fit_line_length(lines[1], 44)
    corrections: list[str] = []

    doc_code = _normalize_alpha(l1[0:2]).replace("<", "") or None
    issuing_country = _normalize_alpha(l1[2:5]).replace("<", "") or None
    surname, given_names = _parse_names(l1[5:44])

    raw_doc_num = l2[0:9]
    doc_num_check = l2[9]
    nationality = _normalize_alpha(l2[10:13]).replace("<", "") or None
    raw_dob_orig = l2[13:19]
    raw_dob = _normalize_digits(raw_dob_orig)
    dob_check = l2[19]
    sex_raw = l2[20]
    sex = sex_raw if sex_raw in {"M", "F"} else None
    raw_exp_orig = l2[21:27]
    raw_exp = _normalize_digits(raw_exp_orig)
    exp_check = l2[27]
    optional_raw = l2[28:42]
    opt_check = l2[42]
    composite_check = l2[43]

    dob_valid = verify_check_digit(raw_dob, dob_check)
    if dob_valid and raw_dob != raw_dob_orig:
        corrections.append(f"OCR-B twin correction in date_of_birth: '{raw_dob_orig}' -> '{raw_dob}'")

    exp_valid = verify_check_digit(raw_exp, exp_check)
    if exp_valid and raw_exp != raw_exp_orig:
        corrections.append(f"OCR-B twin correction in expiry_date: '{raw_exp_orig}' -> '{raw_exp}'")

    doc_num_valid = verify_check_digit(raw_doc_num, doc_num_check)
    if not doc_num_valid:
        orig_doc = raw_doc_num
        corrected_doc, _, was_fixed = correct_field_with_checksum(
            raw_doc_num,
            doc_num_check,
            max_edits=5,
            extra_validator=lambda cand, chk: verify_check_digit(
                cand
                + chk
                + raw_dob
                + _normalize_digits(dob_check)
                + raw_exp
                + _normalize_digits(exp_check)
                + optional_raw
                + _normalize_digits(opt_check),
                composite_check,
            ),
        )
        if was_fixed:
            raw_doc_num = corrected_doc
            doc_num_valid = True
            corrections.append(f"OCR-B twin correction in document_number: '{orig_doc}' -> '{raw_doc_num}'")

    opt_valid = verify_check_digit(optional_raw, opt_check)
    if not opt_valid:
        orig_opt = optional_raw
        corrected_opt, _, was_fixed = correct_field_with_checksum(
            optional_raw,
            opt_check,
            max_edits=4,
            extra_validator=lambda cand, chk: verify_check_digit(
                raw_doc_num
                + _normalize_digits(doc_num_check)
                + raw_dob
                + _normalize_digits(dob_check)
                + raw_exp
                + _normalize_digits(exp_check)
                + cand
                + chk,
                composite_check,
            ),
        )
        if was_fixed:
            optional_raw = corrected_opt
            opt_valid = True
            corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt}' -> '{optional_raw}'")

    def _build_td3_composite(opt_val: str) -> str:
        return (
            raw_doc_num
            + _normalize_digits(doc_num_check)
            + raw_dob
            + _normalize_digits(dob_check)
            + raw_exp
            + _normalize_digits(exp_check)
            + opt_val
            + _normalize_digits(opt_check)
        )

    composite_input = _build_td3_composite(optional_raw)
    composite_valid = verify_check_digit(composite_input, composite_check)

    if not composite_valid and doc_num_valid and dob_valid and exp_valid and opt_check == "<":
        orig_opt = optional_raw
        corrected_opt, was_fixed = _correct_against_composite(
            optional_raw,
            _build_td3_composite,
            composite_check,
            max_edits=4,
        )
        if was_fixed:
            optional_raw = corrected_opt
            composite_valid = True
            corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt}' -> '{optional_raw}'")

    l2_corrected = (
        raw_doc_num
        + doc_num_check
        + l2[10:13]
        + raw_dob
        + dob_check
        + sex_raw
        + raw_exp
        + exp_check
        + optional_raw
        + opt_check
        + composite_check
    )

    checksum_details = {
        "document_number": doc_num_valid,
        "date_of_birth": dob_valid,
        "expiry_date": exp_valid,
        "optional_data": opt_valid,
        "composite": composite_valid,
    }
    core_valid = doc_num_valid and dob_valid and exp_valid and composite_valid

    return MRZData(
        format="TD3",
        raw_lines=[l1, l2_corrected],
        document_code=doc_code,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        document_number=raw_doc_num.replace("<", "") or None,
        nationality=nationality,
        date_of_birth=_parse_mrz_date(raw_dob, is_birth_date=True),
        sex=sex,
        expiry_date=_parse_mrz_date(raw_exp, is_birth_date=False),
        optional_data=optional_raw.replace("<", "") or None,
        checksums_valid=core_valid,
        checksum_details=checksum_details,
        corrections=corrections,
    )


def _parse_td1(lines: list[str]) -> MRZData:
    l1 = _fit_line_length(lines[0], 30)
    l2 = _fit_line_length(lines[1], 30)
    l3 = _fit_line_length(lines[2], 30)
    corrections: list[str] = []

    doc_code = _normalize_alpha(l1[0:2]).replace("<", "") or None
    issuing_country = _normalize_alpha(l1[2:5]).replace("<", "") or None

    raw_doc_num = l1[5:14]
    doc_num_check = l1[14]
    optional_1 = l1[15:30]

    raw_dob_orig = l2[0:6]
    raw_dob = _normalize_digits(raw_dob_orig)
    dob_check = l2[6]
    sex_raw = l2[7]
    sex = sex_raw if sex_raw in {"M", "F"} else None
    raw_exp_orig = l2[8:14]
    raw_exp = _normalize_digits(raw_exp_orig)
    exp_check = l2[14]
    nationality = _normalize_alpha(l2[15:18]).replace("<", "") or None
    optional_2 = l2[18:29]
    composite_check = l2[29]

    dob_valid = verify_check_digit(raw_dob, dob_check)
    if dob_valid and raw_dob != raw_dob_orig:
        corrections.append(f"OCR-B twin correction in date_of_birth: '{raw_dob_orig}' -> '{raw_dob}'")

    exp_valid = verify_check_digit(raw_exp, exp_check)
    if exp_valid and raw_exp != raw_exp_orig:
        corrections.append(f"OCR-B twin correction in expiry_date: '{raw_exp_orig}' -> '{raw_exp}'")

    doc_number_clean = raw_doc_num.replace("<", "")
    doc_num_valid = verify_check_digit(raw_doc_num, doc_num_check)
    if not doc_num_valid and doc_num_check != "<":
        orig_doc = raw_doc_num
        corrected_doc, _, was_fixed = correct_field_with_checksum(
            raw_doc_num,
            doc_num_check,
            max_edits=5,
            extra_validator=lambda cand, chk: verify_check_digit(
                cand + chk + optional_1 + raw_dob + _normalize_digits(dob_check) + raw_exp + _normalize_digits(exp_check) + optional_2,
                composite_check,
            ),
        )
        if was_fixed:
            raw_doc_num = corrected_doc
            doc_number_clean = raw_doc_num.replace("<", "")
            doc_num_valid = True
            corrections.append(f"OCR-B twin correction in document_number: '{orig_doc}' -> '{raw_doc_num}'")

    if not doc_num_valid and doc_num_check == "<" and "<" in optional_1:
        ext_end = optional_1.index("<")
        if ext_end > 1:
            extended_field = raw_doc_num + optional_1[: ext_end - 1]
            extended_check = optional_1[ext_end - 1]
            if verify_check_digit(extended_field, extended_check):
                doc_number_clean = extended_field.replace("<", "")
                doc_num_valid = True
            else:
                corrected_ext, _, was_fixed = correct_field_with_checksum(
                    extended_field,
                    extended_check,
                    max_edits=5,
                    extra_validator=lambda cand, chk: verify_check_digit(
                        cand[:9] + "<" + cand[9:] + chk + optional_1[ext_end:] + raw_dob + _normalize_digits(dob_check) + raw_exp + _normalize_digits(exp_check) + optional_2,
                        composite_check,
                    ),
                )
                if was_fixed:
                    raw_doc_num = corrected_ext[:9]
                    optional_1 = corrected_ext[9:] + optional_1[ext_end - 1 :]
                    doc_number_clean = corrected_ext.replace("<", "")
                    doc_num_valid = True
                    corrections.append(
                        f"OCR-B twin correction in document_number: '{extended_field}' -> '{corrected_ext}'"
                    )

    def _build_td1_composite(opt1_val: str, opt2_val: str) -> str:
        return (
            raw_doc_num
            + _normalize_digits(doc_num_check)
            + opt1_val
            + raw_dob
            + _normalize_digits(dob_check)
            + raw_exp
            + _normalize_digits(exp_check)
            + opt2_val
        )

    composite_input = _build_td1_composite(optional_1, optional_2)
    composite_valid = verify_check_digit(composite_input, composite_check)

    if not composite_valid and doc_num_valid and dob_valid and exp_valid:
        orig_opt2 = optional_2
        corrected_opt2, was_fixed_2 = _correct_against_composite(
            optional_2,
            lambda cand: _build_td1_composite(optional_1, cand),
            composite_check,
            max_edits=4,
        )
        if was_fixed_2:
            optional_2 = corrected_opt2
            composite_valid = True
            corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt2}' -> '{optional_2}'")
        elif doc_num_check != "<":
            orig_opt1 = optional_1
            corrected_opt1, was_fixed_1 = _correct_against_composite(
                optional_1,
                lambda cand: _build_td1_composite(cand, optional_2),
                composite_check,
                max_edits=4,
            )
            if was_fixed_1:
                optional_1 = corrected_opt1
                composite_valid = True
                corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt1}' -> '{optional_1}'")

    l1_corrected = l1[0:5] + raw_doc_num + doc_num_check + optional_1
    l2_corrected = raw_dob + dob_check + sex_raw + raw_exp + exp_check + l2[15:18] + optional_2 + composite_check

    surname, given_names = _parse_names(l3)
    optional_combined = (optional_1 + optional_2).replace("<", "") or None

    checksum_details = {
        "document_number": doc_num_valid,
        "date_of_birth": dob_valid,
        "expiry_date": exp_valid,
        "composite": composite_valid,
    }
    core_valid = doc_num_valid and dob_valid and exp_valid and composite_valid

    return MRZData(
        format="TD1",
        raw_lines=[l1_corrected, l2_corrected, l3],
        document_code=doc_code,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        document_number=doc_number_clean or None,
        nationality=nationality,
        date_of_birth=_parse_mrz_date(raw_dob, is_birth_date=True),
        sex=sex,
        expiry_date=_parse_mrz_date(raw_exp, is_birth_date=False),
        optional_data=optional_combined,
        checksums_valid=core_valid,
        checksum_details=checksum_details,
        corrections=corrections,
    )



def _parse_td2(lines: list[str]) -> MRZData:
    l1 = _fit_line_length(lines[0], 36)
    l2 = _fit_line_length(lines[1], 36)
    corrections: list[str] = []

    doc_code = _normalize_alpha(l1[0:2]).replace("<", "") or None
    issuing_country = _normalize_alpha(l1[2:5]).replace("<", "") or None
    surname, given_names = _parse_names(l1[5:36])

    raw_doc_num = l2[0:9]
    doc_num_check = l2[9]
    nationality = _normalize_alpha(l2[10:13]).replace("<", "") or None
    raw_dob_orig = l2[13:19]
    raw_dob = _normalize_digits(raw_dob_orig)
    dob_check = l2[19]
    sex_raw = l2[20]
    sex = sex_raw if sex_raw in {"M", "F"} else None
    raw_exp_orig = l2[21:27]
    raw_exp = _normalize_digits(raw_exp_orig)
    exp_check = l2[27]
    optional_raw = l2[28:35]
    composite_check = l2[35]

    dob_valid = verify_check_digit(raw_dob, dob_check)
    if dob_valid and raw_dob != raw_dob_orig:
        corrections.append(f"OCR-B twin correction in date_of_birth: '{raw_dob_orig}' -> '{raw_dob}'")

    exp_valid = verify_check_digit(raw_exp, exp_check)
    if exp_valid and raw_exp != raw_exp_orig:
        corrections.append(f"OCR-B twin correction in expiry_date: '{raw_exp_orig}' -> '{raw_exp}'")

    doc_num_valid = verify_check_digit(raw_doc_num, doc_num_check)
    if not doc_num_valid:
        orig_doc = raw_doc_num
        corrected_doc, _, was_fixed = correct_field_with_checksum(
            raw_doc_num,
            doc_num_check,
            max_edits=5,
            extra_validator=lambda cand, chk: verify_check_digit(
                cand
                + chk
                + raw_dob
                + _normalize_digits(dob_check)
                + raw_exp
                + _normalize_digits(exp_check)
                + optional_raw,
                composite_check,
            ),
        )
        if was_fixed:
            raw_doc_num = corrected_doc
            doc_num_valid = True
            corrections.append(f"OCR-B twin correction in document_number: '{orig_doc}' -> '{raw_doc_num}'")

    def _build_td2_composite(opt_val: str) -> str:
        return (
            raw_doc_num
            + _normalize_digits(doc_num_check)
            + raw_dob
            + _normalize_digits(dob_check)
            + raw_exp
            + _normalize_digits(exp_check)
            + opt_val
        )

    composite_input = _build_td2_composite(optional_raw)
    composite_valid = verify_check_digit(composite_input, composite_check)

    if not composite_valid and doc_num_valid and dob_valid and exp_valid:
        orig_opt = optional_raw
        corrected_opt, was_fixed = _correct_against_composite(
            optional_raw,
            _build_td2_composite,
            composite_check,
            max_edits=4,
        )
        if was_fixed:
            optional_raw = corrected_opt
            composite_valid = True
            corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt}' -> '{optional_raw}'")

    l2_corrected = (
        raw_doc_num
        + doc_num_check
        + l2[10:13]
        + raw_dob
        + dob_check
        + sex_raw
        + raw_exp
        + exp_check
        + optional_raw
        + composite_check
    )

    checksum_details = {
        "document_number": doc_num_valid,
        "date_of_birth": dob_valid,
        "expiry_date": exp_valid,
        "composite": composite_valid,
    }
    core_valid = doc_num_valid and dob_valid and exp_valid and composite_valid

    return MRZData(
        format="TD2",
        raw_lines=[l1, l2_corrected],
        document_code=doc_code,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        document_number=raw_doc_num.replace("<", "") or None,
        nationality=nationality,
        date_of_birth=_parse_mrz_date(raw_dob, is_birth_date=True),
        sex=sex,
        expiry_date=_parse_mrz_date(raw_exp, is_birth_date=False),
        optional_data=optional_raw.replace("<", "") or None,
        checksums_valid=core_valid,
        checksum_details=checksum_details,
        corrections=corrections,
    )


def parse_mrz_lines(raw_lines: list[str]) -> Optional[MRZData]:
    """Parse 2-line (TD3/TD2) or 3-line (TD1) ICAO 9303 MRZ strings."""
    cleaned = [clean_mrz_line(line) for line in raw_lines if line and line.strip()]
    if len(cleaned) == 2:
        avg_len = (len(cleaned[0]) + len(cleaned[1])) / 2.0
        if avg_len >= 40:
            return _parse_td3(cleaned)
        if 32 <= avg_len < 40:
            return _parse_td2(cleaned)
    elif len(cleaned) == 3:
        avg_len = sum(len(l) for l in cleaned) / 3.0
        if 26 <= avg_len <= 34:
            return _parse_td1(cleaned)
    return None


def _is_mrz_like_line(line: str) -> bool:
    cleaned = clean_mrz_line(line)
    if len(cleaned) < 25:
        return False
    if "<" in cleaned:
        return True
    return bool(re.fullmatch(r"[A-Z0-9<]{28,46}", cleaned))


def extract_mrz_from_ocr_lines(ocr_lines: list[str]) -> Optional[MRZData]:
    """Find and parse MRZ block from general OCR lines."""
    candidates = [clean_mrz_line(line) for line in ocr_lines if _is_mrz_like_line(line)]
    if len(candidates) < 2:
        return None

    best_result: Optional[MRZData] = None
    best_score = -1

    for i in range(len(candidates) - 2):
        parsed = parse_mrz_lines(candidates[i : i + 3])
        if parsed is not None:
            score = sum(1 for v in parsed.checksum_details.values() if v)
            if parsed.checksums_valid:
                score += 10
            if score > best_score:
                best_score = score
                best_result = parsed

    for i in range(len(candidates) - 1):
        parsed = parse_mrz_lines(candidates[i : i + 2])
        if parsed is not None:
            score = sum(1 for v in parsed.checksum_details.values() if v)
            if parsed.checksums_valid:
                score += 10
            if score > best_score:
                best_score = score
                best_result = parsed

    return best_result

