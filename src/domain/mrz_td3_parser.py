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


def parse_td3(lines: list[str]) -> MRZData:
    """Parse 2-line (44-char) ICAO 9303 TD3 passport MRZ."""
    l1 = fit_line_length(lines[0], 44)
    l2 = fit_line_length(lines[1], 44)
    corrections: list[str] = []

    doc_code = normalize_alpha(l1[0:2]).replace("<", "") or None
    issuing_country = normalize_alpha(l1[2:5]).replace("<", "") or None
    surname, given_names = parse_names(l1[5:44])

    raw_doc_num = l2[0:9]
    doc_num_check = l2[9]
    nationality = normalize_alpha(l2[10:13]).replace("<", "") or None
    raw_dob_orig = l2[13:19]
    raw_dob = normalize_digits(raw_dob_orig)
    dob_check = l2[19]
    sex_raw = l2[20]
    sex = sex_raw if sex_raw in {"M", "F"} else None
    raw_exp_orig = l2[21:27]
    raw_exp = normalize_digits(raw_exp_orig)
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

    def _build_composite(
        doc_val: str, opt_val: str, doc_chk: str = doc_num_check, opt_chk: str = opt_check
    ) -> str:
        return (
            doc_val
            + normalize_digits(doc_chk)
            + raw_dob
            + normalize_digits(dob_check)
            + raw_exp
            + normalize_digits(exp_check)
            + opt_val
            + normalize_digits(opt_chk)
        )

    doc_num_valid = verify_check_digit(raw_doc_num, doc_num_check)
    if not doc_num_valid:
        orig_doc = raw_doc_num
        corrected_doc, _, was_fixed = correct_field_with_checksum(
            raw_doc_num,
            doc_num_check,
            max_edits=5,
            extra_validator=lambda cand, chk: verify_check_digit(
                _build_composite(cand, optional_raw, doc_chk=chk), composite_check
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
                _build_composite(raw_doc_num, cand, opt_chk=chk), composite_check
            ),
        )
        if was_fixed:
            optional_raw = corrected_opt
            opt_valid = True
            corrections.append(f"OCR-B twin correction in optional_data: '{orig_opt}' -> '{optional_raw}'")

    composite_valid = verify_check_digit(_build_composite(raw_doc_num, optional_raw), composite_check)
    if not composite_valid and doc_num_valid and dob_valid and exp_valid and opt_check == "<":
        orig_opt = optional_raw
        corrected_opt, was_fixed = correct_against_composite(
            optional_raw,
            lambda cand: _build_composite(raw_doc_num, cand),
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
    return MRZData(
        format="TD3",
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
        checksum_details=checksum_details,
        corrections=corrections,
    )
