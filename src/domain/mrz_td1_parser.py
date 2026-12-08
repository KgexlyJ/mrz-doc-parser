from __future__ import annotations

from src.domain.mrz_checksums import (
    fit_line_length,
    normalize_alpha,
    normalize_digits,
    parse_mrz_date,
    parse_names,
    verify_check_digit,
)
from src.domain.mrz_twin_corrector import correct_against_composite, correct_field_with_checksum
from src.domain.schemas import MRZData


def _resolve_extended_td1_doc_number(
    raw_doc_num: str,
    optional_1: str,
    raw_dob: str,
    dob_check: str,
    raw_exp: str,
    exp_check: str,
    optional_2: str,
    composite_check: str,
    corrections: list[str],
) -> tuple[str, str, str, bool]:
    """Handle TD1 documents whose number extends into optional field 1 (>9 chars)."""
    doc_number_clean = raw_doc_num.replace("<", "")
    if "<" not in optional_1:
        return raw_doc_num, optional_1, doc_number_clean, False

    ext_end = optional_1.index("<")
    if ext_end <= 1:
        return raw_doc_num, optional_1, doc_number_clean, False

    extended_field = raw_doc_num + optional_1[: ext_end - 1]
    extended_check = optional_1[ext_end - 1]
    if verify_check_digit(extended_field, extended_check):
        return raw_doc_num, optional_1, extended_field.replace("<", ""), True

    corrected_ext, _, was_fixed = correct_field_with_checksum(
        extended_field,
        extended_check,
        max_edits=5,
        extra_validator=lambda cand, chk: verify_check_digit(
            cand[:9]
            + "<"
            + cand[9:]
            + chk
            + optional_1[ext_end:]
            + raw_dob
            + normalize_digits(dob_check)
            + raw_exp
            + normalize_digits(exp_check)
            + optional_2,
            composite_check,
        ),
    )
    if not was_fixed:
        return raw_doc_num, optional_1, doc_number_clean, False

    new_doc = corrected_ext[:9]
    new_opt1 = corrected_ext[9:] + optional_1[ext_end - 1 :]
    corrections.append(f"OCR-B twin correction in document_number: '{extended_field}' -> '{corrected_ext}'")
    return new_doc, new_opt1, corrected_ext.replace("<", ""), True


def _build_td1_composite(
    doc_val: str,
    doc_chk: str,
    opt1_val: str,
    raw_dob: str,
    dob_check: str,
    raw_exp: str,
    exp_check: str,
    opt2_val: str,
) -> str:
    return (
        doc_val
        + normalize_digits(doc_chk)
        + opt1_val
        + raw_dob
        + normalize_digits(dob_check)
        + raw_exp
        + normalize_digits(exp_check)
        + opt2_val
    )


def _correct_td1_doc_number(
    raw_doc_num: str,
    doc_num_check: str,
    optional_1: str,
    raw_dob: str,
    dob_check: str,
    raw_exp: str,
    exp_check: str,
    optional_2: str,
    composite_check: str,
    corrections: list[str],
) -> tuple[str, str, str, bool]:
    doc_number_clean = raw_doc_num.replace("<", "")
    doc_num_valid = verify_check_digit(raw_doc_num, doc_num_check)

    if not doc_num_valid and doc_num_check != "<":
        orig_doc = raw_doc_num
        corrected_doc, _, was_fixed = correct_field_with_checksum(
            raw_doc_num,
            doc_num_check,
            max_edits=5,
            extra_validator=lambda cand, chk: verify_check_digit(
                _build_td1_composite(
                    cand, chk, optional_1, raw_dob, dob_check, raw_exp, exp_check, optional_2
                ),
                composite_check,
            ),
        )
        if was_fixed:
            raw_doc_num = corrected_doc
            doc_number_clean = raw_doc_num.replace("<", "")
            doc_num_valid = True
            corrections.append(f"OCR-B twin correction in document_number: '{orig_doc}' -> '{raw_doc_num}'")

    if not doc_num_valid and doc_num_check == "<":
        raw_doc_num, optional_1, doc_number_clean, doc_num_valid = _resolve_extended_td1_doc_number(
            raw_doc_num,
            optional_1,
            raw_dob,
            dob_check,
            raw_exp,
            exp_check,
            optional_2,
            composite_check,
            corrections,
        )

    return raw_doc_num, optional_1, doc_number_clean, doc_num_valid


def _correct_td1_optional_data(
    raw_doc_num: str,
    doc_num_check: str,
    optional_1: str,
    raw_dob: str,
    dob_check: str,
    raw_exp: str,
    exp_check: str,
    optional_2: str,
    composite_check: str,
    composite_valid: bool,
    fields_valid: bool,
    corrections: list[str],
) -> tuple[str, str, bool]:
    if composite_valid or not fields_valid:
        return optional_1, optional_2, composite_valid

    orig_opt2 = optional_2
    corrected_opt2, was_fixed_2 = correct_against_composite(
        optional_2,
        lambda cand: _build_td1_composite(
            raw_doc_num, doc_num_check, optional_1, raw_dob, dob_check, raw_exp, exp_check, cand
        ),
        composite_check,
        max_edits=4,
    )
    if was_fixed_2:
        corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt2}' -> '{corrected_opt2}'")
        return optional_1, corrected_opt2, True

    if doc_num_check != "<":
        orig_opt1 = optional_1
        corrected_opt1, was_fixed_1 = correct_against_composite(
            optional_1,
            lambda cand: _build_td1_composite(
                raw_doc_num, doc_num_check, cand, raw_dob, dob_check, raw_exp, exp_check, optional_2
            ),
            composite_check,
            max_edits=4,
        )
        if was_fixed_1:
            corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt1}' -> '{corrected_opt1}'")
            return corrected_opt1, optional_2, True

    return optional_1, optional_2, False


def parse_td1(lines: list[str]) -> MRZData:
    """Parse 3-line (30-char) ICAO 9303 TD1 identity card MRZ."""
    l1 = fit_line_length(lines[0], 30)
    l2 = fit_line_length(lines[1], 30)
    l3 = fit_line_length(lines[2], 30)
    corrections: list[str] = []

    doc_code = normalize_alpha(l1[0:2]).replace("<", "") or None
    issuing_country = normalize_alpha(l1[2:5]).replace("<", "") or None
    raw_doc_num, doc_num_check, optional_1 = l1[5:14], l1[14], l1[15:30]

    raw_dob_orig, raw_exp_orig = l2[0:6], l2[8:14]
    raw_dob, raw_exp = normalize_digits(raw_dob_orig), normalize_digits(raw_exp_orig)
    dob_check, sex_raw, exp_check = l2[6], l2[7], l2[14]
    sex = sex_raw if sex_raw in {"M", "F"} else None
    nationality = normalize_alpha(l2[15:18]).replace("<", "") or None
    optional_2, composite_check = l2[18:29], l2[29]

    dob_valid = verify_check_digit(raw_dob, dob_check)
    if dob_valid and raw_dob != raw_dob_orig:
        corrections.append(f"OCR-B twin correction in date_of_birth: '{raw_dob_orig}' -> '{raw_dob}'")

    exp_valid = verify_check_digit(raw_exp, exp_check)
    if exp_valid and raw_exp != raw_exp_orig:
        corrections.append(f"OCR-B twin correction in expiry_date: '{raw_exp_orig}' -> '{raw_exp}'")

    raw_doc_num, optional_1, doc_number_clean, doc_num_valid = _correct_td1_doc_number(
        raw_doc_num,
        doc_num_check,
        optional_1,
        raw_dob,
        dob_check,
        raw_exp,
        exp_check,
        optional_2,
        composite_check,
        corrections,
    )

    composite_str = _build_td1_composite(
        raw_doc_num, doc_num_check, optional_1, raw_dob, dob_check, raw_exp, exp_check, optional_2
    )
    composite_valid = verify_check_digit(composite_str, composite_check)
    fields_valid = doc_num_valid and dob_valid and exp_valid
    optional_1, optional_2, composite_valid = _correct_td1_optional_data(
        raw_doc_num,
        doc_num_check,
        optional_1,
        raw_dob,
        dob_check,
        raw_exp,
        exp_check,
        optional_2,
        composite_check,
        composite_valid,
        fields_valid,
        corrections,
    )

    l1_corrected = l1[0:5] + raw_doc_num + doc_num_check + optional_1
    l2_corrected = (
        raw_dob + dob_check + sex_raw + raw_exp + exp_check + l2[15:18] + optional_2 + composite_check
    )
    surname, given_names = parse_names(l3)
    optional_combined = (optional_1 + optional_2).replace("<", "") or None

    return MRZData(
        format="TD1",
        raw_lines=[l1_corrected, l2_corrected, l3],
        document_code=doc_code,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        document_number=doc_number_clean or None,
        nationality=nationality,
        date_of_birth=parse_mrz_date(raw_dob, is_birth_date=True),
        sex=sex,
        expiry_date=parse_mrz_date(raw_exp, is_birth_date=False),
        optional_data=optional_combined,
        checksums_valid=doc_num_valid and dob_valid and exp_valid and composite_valid,
        checksum_details={
            "document_number": doc_num_valid,
            "date_of_birth": dob_valid,
            "expiry_date": exp_valid,
            "composite": composite_valid,
        },
        corrections=corrections,
    )
