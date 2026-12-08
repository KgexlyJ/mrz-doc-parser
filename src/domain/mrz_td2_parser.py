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


def _build_td2_composite(
    doc_val: str,
    doc_chk: str,
    raw_dob: str,
    dob_check: str,
    raw_exp: str,
    exp_check: str,
    opt_val: str,
) -> str:
    return (
        doc_val
        + normalize_digits(doc_chk)
        + raw_dob
        + normalize_digits(dob_check)
        + raw_exp
        + normalize_digits(exp_check)
        + opt_val
    )


def _correct_td2_doc_number(
    raw_doc_num: str,
    doc_num_check: str,
    raw_dob: str,
    dob_check: str,
    raw_exp: str,
    exp_check: str,
    optional_raw: str,
    composite_check: str,
    corrections: list[str],
) -> tuple[str, bool]:
    doc_num_valid = verify_check_digit(raw_doc_num, doc_num_check)
    if doc_num_valid:
        return raw_doc_num, True

    orig_doc = raw_doc_num
    corrected_doc, _, was_fixed = correct_field_with_checksum(
        raw_doc_num,
        doc_num_check,
        max_edits=5,
        extra_validator=lambda cand, chk: verify_check_digit(
            _build_td2_composite(cand, chk, raw_dob, dob_check, raw_exp, exp_check, optional_raw),
            composite_check,
        ),
    )
    if was_fixed:
        corrections.append(f"OCR-B twin correction in document_number: '{orig_doc}' -> '{corrected_doc}'")
        return corrected_doc, True
    return raw_doc_num, False


def _correct_td2_optional(
    raw_doc_num: str,
    doc_num_check: str,
    raw_dob: str,
    dob_check: str,
    raw_exp: str,
    exp_check: str,
    optional_raw: str,
    composite_check: str,
    fields_valid: bool,
    corrections: list[str],
) -> tuple[str, bool]:
    comp_str = _build_td2_composite(
        raw_doc_num, doc_num_check, raw_dob, dob_check, raw_exp, exp_check, optional_raw
    )
    composite_valid = verify_check_digit(comp_str, composite_check)

    if not composite_valid and fields_valid:
        orig_opt = optional_raw
        corrected_opt, was_fixed = correct_against_composite(
            optional_raw,
            lambda cand: _build_td2_composite(
                raw_doc_num, doc_num_check, raw_dob, dob_check, raw_exp, exp_check, cand
            ),
            composite_check,
            max_edits=4,
        )
        if was_fixed:
            corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt}' -> '{corrected_opt}'")
            return corrected_opt, True

    return optional_raw, composite_valid


def parse_td2(lines: list[str]) -> MRZData:
    """Parse 2-line (36-char) ICAO 9303 TD2 identity document MRZ."""
    l1 = fit_line_length(lines[0], 36)
    l2 = fit_line_length(lines[1], 36)
    corrections: list[str] = []

    doc_code = normalize_alpha(l1[0:2]).replace("<", "") or None
    issuing_country = normalize_alpha(l1[2:5]).replace("<", "") or None
    surname, given_names = parse_names(l1[5:36])

    raw_doc_num, doc_num_check = l2[0:9], l2[9]
    nationality = normalize_alpha(l2[10:13]).replace("<", "") or None
    raw_dob_orig, raw_exp_orig = l2[13:19], l2[21:27]
    raw_dob, raw_exp = normalize_digits(raw_dob_orig), normalize_digits(raw_exp_orig)
    dob_check, sex_raw, exp_check = l2[19], l2[20], l2[27]
    sex = sex_raw if sex_raw in {"M", "F"} else None
    optional_raw, composite_check = l2[28:35], l2[35]

    dob_valid = verify_check_digit(raw_dob, dob_check)
    if dob_valid and raw_dob != raw_dob_orig:
        corrections.append(f"OCR-B twin correction in date_of_birth: '{raw_dob_orig}' -> '{raw_dob}'")

    exp_valid = verify_check_digit(raw_exp, exp_check)
    if exp_valid and raw_exp != raw_exp_orig:
        corrections.append(f"OCR-B twin correction in expiry_date: '{raw_exp_orig}' -> '{raw_exp}'")

    raw_doc_num, doc_num_valid = _correct_td2_doc_number(
        raw_doc_num,
        doc_num_check,
        raw_dob,
        dob_check,
        raw_exp,
        exp_check,
        optional_raw,
        composite_check,
        corrections,
    )

    fields_valid = doc_num_valid and dob_valid and exp_valid
    optional_raw, composite_valid = _correct_td2_optional(
        raw_doc_num,
        doc_num_check,
        raw_dob,
        dob_check,
        raw_exp,
        exp_check,
        optional_raw,
        composite_check,
        fields_valid,
        corrections,
    )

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
    return MRZData(
        format="TD2",
        raw_lines=[l1, l2_corrected],
        document_code=doc_code,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        document_number=raw_doc_num.replace("<", "") or None,
        nationality=nationality,
        date_of_birth=parse_mrz_date(raw_dob, is_birth_date=True),
        sex=sex,
        expiry_date=parse_mrz_date(raw_exp, is_birth_date=False),
        optional_data=optional_raw.replace("<", "") or None,
        checksums_valid=doc_num_valid and dob_valid and exp_valid and composite_valid,
        checksum_details={
            "document_number": doc_num_valid,
            "date_of_birth": dob_valid,
            "expiry_date": exp_valid,
            "composite": composite_valid,
        },
        corrections=corrections,
    )
