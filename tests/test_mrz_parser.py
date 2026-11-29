from __future__ import annotations

from src.domain.mrz_checksums import compute_check_digit, verify_check_digit
from src.domain.mrz_extractor import extract_mrz_from_ocr_lines, parse_mrz_lines
from src.domain.mrz_twin_corrector import correct_field_with_checksum, generate_twin_variants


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
    l2 = (
        f"{doc_field}{doc_chk}{nationality}{dob_yymmdd}{dob_chk}"
        f"{sex}{exp_yymmdd}{exp_chk}{opt_field}{opt_chk}{comp_chk}"
    )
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


def test_generate_twin_variants_ordered_by_edit_distance() -> None:
    variants = list(generate_twin_variants("A0I", max_edits=2))
    assert variants == [("AOI", 1), ("A01", 1), ("AO1", 2)]


def test_correct_field_with_checksum_bidirectional_twins() -> None:
    # Letter -> digit (O->0, I->1, S->5, B->8)
    chk_num = compute_check_digit("C01X00T47")
    fixed, _, changed = correct_field_with_checksum("COIXOOT47", chk_num)
    assert changed is True
    assert fixed == "C01X00T47"

    # Digit -> letter (0->O)
    chk_o = compute_check_digit("O12345678")
    fixed_o, _, changed_o = correct_field_with_checksum("012345678", chk_o)
    assert changed_o is True
    assert fixed_o == "O12345678"

    # Mixed digit->letter and letter->digit (8->B, S->5)
    chk_mix = compute_check_digit("AB1234567")
    fixed_mix, _, changed_mix = correct_field_with_checksum("A81234S67", chk_mix)
    assert changed_mix is True
    assert fixed_mix == "AB1234567"


def test_td3_ocr_b_twin_correction_doc_number_and_dates() -> None:
    lines = _build_td3_mrz(
        country="RUS",
        surname="IVANOV",
        given="IVAN",
        doc_num="751234567",
        nationality="RUS",
        dob_yymmdd="900515",
        sex="M",
        exp_yymmdd="300815",
    )
    # Corrupt doc_num ('5'->'S', '1'->'I'), dob ('0'->'O', '1'->'I', '5'->'S'),
    # and exp ('0'->'O', '8'->'B', '1'->'I', '5'->'S')
    corrupted_l2 = (
        "7SI234567" + lines[1][9] + "RUS" + "9OO5IS" + lines[1][19] + "M" + "3OOBIS" + lines[1][27:]
    )
    mrz = parse_mrz_lines([lines[0], corrupted_l2])
    assert mrz is not None
    assert mrz.checksums_valid is True
    assert mrz.document_number == "751234567"
    assert mrz.date_of_birth == "1990-05-15"
    assert mrz.expiry_date == "2030-08-15"
    assert len(mrz.corrections) == 3
    assert any("document_number" in c for c in mrz.corrections)
    assert any("date_of_birth" in c for c in mrz.corrections)
    assert any("expiry_date" in c for c in mrz.corrections)


def test_td3_ocr_b_twin_correction_digit_to_letter_prefix() -> None:
    lines = _build_td3_mrz(
        country="DEU",
        surname="MULLER",
        given="HANS",
        doc_num="IB1234567",
        nationality="DEU",
        dob_yymmdd="850101",
        sex="M",
        exp_yymmdd="310101",
    )
    # OCR reads 'IB' prefix as '18'
    corrupted_l2 = "18" + lines[1][2:]
    mrz = parse_mrz_lines([lines[0], corrupted_l2])
    assert mrz is not None
    assert mrz.checksums_valid is True
    assert mrz.document_number == "IB1234567"


def test_td1_ocr_b_twin_correction_and_tie_breaker() -> None:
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
    # Corrupt '0' at pos 3 of doc_num to 'O' (same mod-10 delta as pos 4 '0'->'O')
    corrupted_l1 = "IDDEUT22O00129" + lines[0][14:]
    # Also introduce twin noise in DOB and EXP
    corrupted_l2 = "B5OB12" + lines[1][6:8] + "3IIO3I" + lines[1][14:]
    mrz = parse_mrz_lines([corrupted_l1, corrupted_l2, lines[2]])
    assert mrz is not None
    assert mrz.checksums_valid is True
    assert mrz.document_number == "T22000129"
    assert mrz.date_of_birth == "1985-08-12"
    assert mrz.expiry_date == "2031-10-31"


def test_td2_ocr_b_twin_correction() -> None:
    doc_num = "123456789"
    doc_chk = compute_check_digit(doc_num)
    dob = "800515"
    dob_chk = compute_check_digit(dob)
    exp = "300515"
    exp_chk = compute_check_digit(exp)
    opt = "B510<<<"
    comp_chk = compute_check_digit(doc_num + doc_chk + dob + dob_chk + exp + exp_chk + opt)

    l1 = "I<FRANOVAK<<PETR<<<<<<<<<<<<<<<<<<<<"
    # Corrupt doc_num ('5'->'S', '8'->'B') and optional_data ('B'->'8', '5'->'S')
    l2_corrupted = f"1234S67B9{doc_chk}FRA{dob}{dob_chk}M{exp}{exp_chk}8S10<<<{comp_chk}"

    mrz = parse_mrz_lines([l1, l2_corrupted])
    assert mrz is not None
    assert mrz.format == "TD2"
    assert mrz.checksums_valid is True
    assert mrz.document_number == "123456789"
    assert mrz.optional_data == "B510"
    assert len(mrz.corrections) >= 2
