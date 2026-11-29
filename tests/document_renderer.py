from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from src.domain.mrz_checksums import compute_check_digit


def render_synthetic_passport(output_path: Path) -> tuple[str, str]:
    """Render a synthetic ICAO 9303 TD3 passport image for deterministic tests."""
    img = Image.new("RGB", (1200, 820), color=(248, 248, 245))
    draw = ImageDraw.Draw(img)

    try:
        font_hdr = ImageFont.truetype("arial.ttf", 28)
        font_val = ImageFont.truetype("arial.ttf", 32)
        font_mrz = ImageFont.truetype("consola.ttf", 30)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_val = ImageFont.load_default()
        font_mrz = ImageFont.load_default()

    draw.text((60, 40), "PASSPORT / PASPORT", fill=(20, 40, 90), font=font_hdr)
    draw.text((60, 120), "Surname: IVANOV", fill=(10, 10, 10), font=font_val)
    draw.text((60, 175), "Given names: IVAN", fill=(10, 10, 10), font=font_val)
    draw.text((60, 230), "Date of birth: 15.05.1990", fill=(10, 10, 10), font=font_val)
    draw.text((60, 285), "Passport No: 75 1234567", fill=(10, 10, 10), font=font_val)

    doc_num = "751234567"
    dob = "900515"
    exp = "300515"
    doc_chk = compute_check_digit(doc_num)
    dob_chk = compute_check_digit(dob)
    exp_chk = compute_check_digit(exp)
    opt = "<" * 14
    comp_chk = compute_check_digit(doc_num + doc_chk + dob + dob_chk + exp + exp_chk + opt + "<")

    l1 = "P<RUSIVANOV<<IVAN" + "<" * (44 - len("P<RUSIVANOV<<IVAN"))
    l2 = f"{doc_num}{doc_chk}RUS{dob}{dob_chk}M{exp}{exp_chk}{opt}<{comp_chk}"

    draw.text((40, 620), l1, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 680), l2, fill=(0, 0, 0), font=font_mrz)

    img.save(output_path)
    return l1, l2


def render_synthetic_eu_id_card(output_path: Path) -> list[str]:
    """Render a synthetic ICAO 9303 TD1 EU identity card image for deterministic tests."""
    img = Image.new("RGB", (1050, 680), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)

    try:
        font_hdr = ImageFont.truetype("arial.ttf", 24)
        font_val = ImageFont.truetype("arial.ttf", 28)
        font_mrz = ImageFont.truetype("consola.ttf", 28)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_val = ImageFont.load_default()
        font_mrz = ImageFont.load_default()

    draw.text((50, 35), "PERSONALAUSWEIS / IDENTITY CARD", fill=(20, 40, 90), font=font_hdr)
    draw.text((50, 100), "MUSTERMANN", fill=(10, 10, 10), font=font_val)
    draw.text((50, 145), "ERIKA", fill=(10, 10, 10), font=font_val)
    draw.text((50, 195), "12.08.1985", fill=(10, 10, 10), font=font_val)
    draw.text((50, 245), "T22000129", fill=(10, 10, 10), font=font_val)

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

    draw.text((40, 440), l1, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 490), l2, fill=(0, 0, 0), font=font_mrz)
    draw.text((40, 540), l3, fill=(0, 0, 0), font=font_mrz)

    img.save(output_path)
    return [l1, l2, l3]
