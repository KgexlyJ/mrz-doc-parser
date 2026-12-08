from __future__ import annotations

import json
import re
from typing import Any, Optional

from src.domain.schemas import DocumentType, ExtractedFields, MRZData, ValidationReport


def split_series_and_number(
    doc_number: Optional[str],
    issuing_country: Optional[str],
    visual_hints: dict[str, Optional[str]],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Split passport series and number where applicable (e.g., RU foreign passports)."""
    if not doc_number:
        s_hint = visual_hints.get("document_series")
        n_hint = visual_hints.get("document_number")
        full = f"{s_hint}{n_hint}" if s_hint and n_hint else n_hint
        return s_hint, n_hint, full

    clean_num = doc_number.strip().upper()

    # Russian foreign passports have 2-digit series + 7-digit number (9 digits total)
    if issuing_country == "RUS" and re.fullmatch(r"\d{9}", clean_num):
        return clean_num[:2], clean_num[2:], clean_num

    s_hint = visual_hints.get("document_series")
    n_hint = visual_hints.get("document_number")
    if s_hint and n_hint and clean_num == f"{s_hint}{n_hint}":
        return s_hint, n_hint, clean_num

    return None, clean_num, clean_num


def _validate_with_mrz(
    mrz: MRZData,
    visual_hints: dict[str, Optional[str]],
) -> tuple[ExtractedFields, ValidationReport]:
    warnings: list[str] = []
    corrections = list(mrz.corrections) if mrz.corrections else []

    full_name = " ".join(part for part in [mrz.surname, mrz.given_names] if part) or None
    nationality = mrz.nationality or mrz.issuing_country
    dob = mrz.date_of_birth
    series, number, full_num = split_series_and_number(mrz.document_number, mrz.issuing_country, visual_hints)

    if not mrz.checksums_valid:
        failed = [k for k, ok in mrz.checksum_details.items() if not ok]
        warnings.append(f"MRZ checksum mismatch for: {', '.join(failed)}")

    if dob and visual_hints.get("date_of_birth") and dob != visual_hints["date_of_birth"]:
        warnings.append(
            f"Date of birth differs between MRZ ({dob}) and visual OCR ({visual_hints['date_of_birth']})."
        )
    if not dob and visual_hints.get("date_of_birth"):
        dob = visual_hints["date_of_birth"]
        corrections.append("Filled missing date_of_birth from visual OCR.")

    valid_checks = sum(1 for ok in mrz.checksum_details.values() if ok)
    total_checks = max(1, len(mrz.checksum_details))
    confidence = round(0.4 + 0.6 * (valid_checks / total_checks), 3)
    is_valid = mrz.checksums_valid and bool(full_name and dob and full_num)

    fields = ExtractedFields(
        full_name=full_name,
        surname=mrz.surname,
        given_names=mrz.given_names,
        patronymic=None,
        nationality=nationality,
        date_of_birth=dob,
        document_series=series,
        document_number=number,
        full_document_number=full_num,
        mrz_raw="\n".join(mrz.raw_lines),
    )
    report = ValidationReport(
        is_valid=is_valid,
        used_llm=False,
        llm_model=None,
        confidence=confidence,
        warnings=warnings,
        corrections=corrections,
    )
    return fields, report


def _validate_visual_only(
    visual_hints: dict[str, Optional[str]],
) -> tuple[ExtractedFields, ValidationReport]:
    dob = visual_hints.get("date_of_birth")
    series = visual_hints.get("document_series")
    number = visual_hints.get("document_number")
    full_num = f"{series}{number}" if series and number else number

    fields = ExtractedFields(
        full_name=None,
        surname=None,
        given_names=None,
        patronymic=None,
        nationality=None,
        date_of_birth=dob,
        document_series=series,
        document_number=number,
        full_document_number=full_num,
        mrz_raw=None,
    )
    report = ValidationReport(
        is_valid=False,
        used_llm=False,
        llm_model=None,
        confidence=0.2 if (dob or full_num) else 0.0,
        warnings=["MRZ zone could not be extracted; falling back to visual OCR hints only."],
        corrections=[],
    )
    return fields, report


def deterministic_validate(
    document_type: DocumentType,
    mrz: Optional[MRZData],
    ocr_lines: list[str],
    visual_hints: dict[str, Optional[str]],
) -> tuple[ExtractedFields, ValidationReport]:
    """Perform pure deterministic cross-validation between MRZ (ICAO 9303) and visual OCR hints."""
    _ = (document_type, ocr_lines)
    if mrz is not None:
        return _validate_with_mrz(mrz, visual_hints)
    return _validate_visual_only(visual_hints)


def build_validation_prompt(
    document_type: DocumentType,
    mrz: Optional[MRZData],
    base_fields: ExtractedFields,
    ocr_lines: list[str],
) -> str:
    """Build deterministic English system/task prompt for local LLM validation."""
    return (
        "You are a strict document data validator for passports and EU identity cards.\n"
        "Compare the visual OCR lines with the ICAO 9303 MRZ parsed draft and return ONLY valid JSON.\n"
        "Rules:\n"
        "1. Do NOT invent data. Only use values supported by MRZ or OCR lines.\n"
        "2. If MRZ checksums are valid, trust MRZ for date_of_birth and document number, "
        "unless visual OCR reveals native diacritics or Cyrillic/patronymic for full_name.\n"
        "3. Split document_series and document_number only when document clearly has a separate series "
        "(e.g. 2-digit Russian foreign passport series + 7-digit number).\n"
        "4. Output JSON keys exactly: surname, given_names, patronymic, full_name, nationality, "
        "date_of_birth (YYYY-MM-DD), document_series, document_number, full_document_number, "
        "warnings (list of strings), corrections (list of strings).\n\n"
        f"Document type: {document_type.value}\n"
        f"MRZ parsed draft: {json.dumps(mrz.model_dump() if mrz else None, ensure_ascii=False)}\n"
        f"Current deterministic fields: {json.dumps(base_fields.model_dump(), ensure_ascii=False)}\n"
        f"Visual OCR lines: {json.dumps(ocr_lines, ensure_ascii=False)}\n"
    )


def extract_json_block(text: str) -> Optional[dict[str, Any]]:
    """Extract JSON object from LLM output, handling optional markdown fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def merge_llm_fields(
    base_fields: ExtractedFields,
    base_report: ValidationReport,
    mrz: Optional[MRZData],
    llm_data: dict[str, Any],
    model_name: str,
) -> tuple[ExtractedFields, ValidationReport]:
    """Merge validated LLM JSON payload into deterministic baseline fields."""
    doc_series = (
        llm_data.get("document_series")
        if llm_data.get("document_series") is not None
        else base_fields.document_series
    )
    merged_fields = ExtractedFields(
        surname=llm_data.get("surname") or base_fields.surname,
        given_names=llm_data.get("given_names") or base_fields.given_names,
        patronymic=llm_data.get("patronymic") or base_fields.patronymic,
        full_name=llm_data.get("full_name") or base_fields.full_name,
        nationality=llm_data.get("nationality") or base_fields.nationality,
        date_of_birth=llm_data.get("date_of_birth") or base_fields.date_of_birth,
        document_series=doc_series,
        document_number=llm_data.get("document_number") or base_fields.document_number,
        full_document_number=llm_data.get("full_document_number") or base_fields.full_document_number,
        mrz_raw=base_fields.mrz_raw,
    )
    llm_warnings = [str(w) for w in llm_data.get("warnings", []) if w]
    llm_corrections = [str(c) for c in llm_data.get("corrections", []) if c]

    base_report.used_llm = True
    base_report.llm_model = model_name
    base_report.warnings.extend(llm_warnings)
    base_report.corrections.extend(llm_corrections)
    base_report.is_valid = (mrz.checksums_valid if mrz else False) and bool(
        merged_fields.full_name and merged_fields.date_of_birth and merged_fields.full_document_number
    )
    return merged_fields, base_report


def passes_strict_icao_checksums(mrz: Optional[MRZData]) -> bool:
    """Return True only when MRZ is present and 100% of ICAO 9303 check digits pass."""
    if mrz is None or not mrz.checksums_valid or not mrz.checksum_details:
        return False
    return all(mrz.checksum_details.values())


def describe_checksum_gate_failure(mrz: Optional[MRZData]) -> str:
    """Build a concise diagnostic reason when strict ICAO 9303 checksum gating rejects a scan."""
    if mrz is None:
        return "MRZ not detected - keep document inside frame"
    failed = [name for name, passed in mrz.checksum_details.items() if not passed]
    if failed:
        return f"ICAO checksum failed ({', '.join(failed)}) - rescanning"
    return "ICAO 9303 check digits failed - rescanning"
