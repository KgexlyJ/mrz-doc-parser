from __future__ import annotations

from src.mrz_parser import (
    compute_check_digit,
    extract_mrz_from_ocr_lines,
    parse_mrz_lines,
    verify_check_digit,
)


def _build_td3_mrz(
    country: str,
    surname: str,
    given: str,
    doc_num: str,
    nationality: str,
    dob_yymmdd: str,
    sex: str,
    exp_yymmdd: str,
    optional: str = "",
) -> list[str]:
    names = f"{surname}<<{given}".ljust(39, "<")[:39]
    l1 = f"P<{country}{names}"

    doc_field = doc_num.ljust(9, "<")[:9]
    doc_chk = compute_check_digit(doc_field)
    dob_chk = compute_check_digit(dob_yymmdd)
    exp_chk = compute_check_digit(exp_yymmdd)
    opt_field = optional.ljust(14, "<")[:14]
    opt_chk = compute_check_digit(opt_field) if optional else "<"
    comp_in = doc_field + doc_chk + dob_yymmdd + dob_chk + exp_yymmdd + exp_chk + opt_field + opt_chk
    comp_chk = compute_check_digit(comp_in)
    l2 = f"{doc_field}{doc_chk}{nationality}{dob_yymmdd}{dob_chk}{sex}{exp_yymmdd}{exp_chk}{opt_field}{opt_chk}{comp_chk}"
    return [l1, l2]


def _build_td1_mrz(
    country: str,
    doc_num: str,
    dob_yymmdd: str,
    sex: str,
    exp_yymmdd: str,
    nationality: str,
    surname: str,
    given: str,
) -> list[str]:
    doc_field = doc_num.ljust(9, "<")[:9]
    doc_chk = compute_check_digit(doc_field)
    l1 = f"ID{country}{doc_field}{doc_chk}" + "<" * 15

    dob_chk = compute_check_digit(dob_yymmdd)
    exp_chk = compute_check_digit(exp_yymmdd)
    opt2 = "<" * 11
    comp_in = l1[5:30] + dob_yymmdd + dob_chk + exp_yymmdd + exp_chk + opt2
    comp_chk = compute_check_digit(comp_in)
    l2 = f"{dob_yymmdd}{dob_chk}{sex}{exp_yymmdd}{exp_chk}{nationality}{opt2}{comp_chk}"
    l3 = f"{surname}<<{given}".ljust(30, "<")[:30]
    return [l1, l2, l3]


def test_icao_check_digit_reference() -> None:
    # ICAO 9303 example: "520727" -> check digit 3, "AB2134<<<" -> check digit 5
    assert compute_check_digit("520727") == "3"
    assert verify_check_digit("520727", "3")
    assert not verify_check_digit("520727", "9")


def test_parse_td3_passport_valid() -> None:
    lines = _build_td3_mrz(
        country="RUS",
        surname="IVANOV",
        given="IVAN",
        doc_num="751234567",
        nationality="RUS",
        dob_yymmdd="900515",
        sex="M",
        exp_yymmdd="300515",
    )
    mrz = parse_mrz_lines(lines)
    assert mrz is not None
    assert mrz.format == "TD3"
    assert mrz.checksums_valid is True
    assert mrz.surname == "IVANOV"
    assert mrz.given_names == "IVAN"
    assert mrz.document_number == "751234567"
    assert mrz.date_of_birth == "1990-05-15"
    assert mrz.expiry_date == "2030-05-15"
    assert mrz.issuing_country == "RUS"


def test_parse_td1_eu_id_card_valid() -> None:
    lines = _build_td1_mrz(
        country="DEU",
        doc_num="T22000129",
        dob_yymmdd="850812",
        sex="F",
        exp_yymmdd="311031",
        nationality="DEU",
        surname="MUSTERMANN",
        given="ERIKA",
    )
    mrz = parse_mrz_lines(lines)
    assert mrz is not None
    assert mrz.format == "TD1"
    assert mrz.checksums_valid is True
    assert mrz.surname == "MUSTERMANN"
    assert mrz.given_names == "ERIKA"
    assert mrz.document_number == "T22000129"
    assert mrz.date_of_birth == "1985-08-12"
    assert mrz.issuing_country == "DEU"


def test_extract_mrz_from_noisy_ocr_lines() -> None:
    mrz_lines = _build_td3_mrz(
        country="FRA",
        surname="MARTIN",
        given="JEAN<LUC",
        doc_num="19AB12345",
        nationality="FRA",
        dob_yymmdd="880102",
        sex="M",
        exp_yymmdd="290102",
    )
    # Introduce minor OCR noise in spaces / chevrons
    noisy_ocr = [
        "REPUBLIQUE FRANCAISE",
        "PASSEPORT / PASSPORT",
        "MARTIN",
        "Jean Luc",
        mrz_lines[0].replace("<", "«"),
        mrz_lines[1],
    ]
    mrz = extract_mrz_from_ocr_lines(noisy_ocr)
    assert mrz is not None
    assert mrz.checksums_valid is True
    assert mrz.surname == "MARTIN"
    assert mrz.given_names == "JEAN LUC"
    assert mrz.document_number == "19AB12345"
    assert mrz.date_of_birth == "1988-01-02"


def test_invalid_checksum_flagged() -> None:
    lines = _build_td3_mrz(
        country="ESP",
        surname="GARCIA",
        given="MARIA",
        doc_num="X12345678",
        nationality="ESP",
        dob_yymmdd="920310",
        sex="F",
        exp_yymmdd="320310",
    )
    # Corrupt one digit in document number
    corrupted_l2 = "X9" + lines[1][2:]
    mrz = parse_mrz_lines([lines[0], corrupted_l2])
    assert mrz is not None
    assert mrz.checksums_valid is False
    assert mrz.checksum_details["document_number"] is False
