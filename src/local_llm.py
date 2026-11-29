from __future__ import annotations

import json
import re
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from src.schemas import DocumentType, ExtractedFields, MRZData, ValidationReport

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _validate_local_url(url: str) -> str:
    """Enforce strict local-only policy: reject any non-loopback endpoint."""
    parsed = urlparse(url)
    if parsed.hostname not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Privacy violation: external host '{parsed.hostname}' is blocked. "
            "Only localhost/127.0.0.1 endpoints are allowed."
        )
    return url.rstrip("/")


def list_local_ollama_models(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 2.0) -> list[str]:
    """Query local Ollama instance for installed models."""
    safe_url = _validate_local_url(base_url)
    try:
        resp = httpx.get(f"{safe_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", []) if "name" in m]
    except Exception:
        return []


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

    # If visual OCR explicitly found 2-digit series + 7-digit number matching MRZ
    s_hint = visual_hints.get("document_series")
    n_hint = visual_hints.get("document_number")
    if s_hint and n_hint and clean_num == f"{s_hint}{n_hint}":
        return s_hint, n_hint, clean_num

    return None, clean_num, clean_num


def deterministic_validate(
    document_type: DocumentType,
    mrz: Optional[MRZData],
    ocr_lines: list[str],
    visual_hints: dict[str, Optional[str]],
) -> tuple[ExtractedFields, ValidationReport]:
    """Deterministic cross-validation between MRZ (ICAO 9303) and visual OCR hints."""
    warnings: list[str] = []
    corrections: list[str] = []

    if mrz is not None:
        surname = mrz.surname
        given_names = mrz.given_names
        full_name = " ".join(part for part in [surname, given_names] if part) or None
        nationality = mrz.nationality or mrz.issuing_country
        dob = mrz.date_of_birth
        series, number, full_num = split_series_and_number(
            mrz.document_number, mrz.issuing_country, visual_hints
        )
        mrz_raw = "\n".join(mrz.raw_lines)
        if mrz.corrections:
            corrections.extend(mrz.corrections)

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
    else:
        warnings.append("MRZ zone could not be extracted; falling back to visual OCR hints only.")
        dob = visual_hints.get("date_of_birth")
        series = visual_hints.get("document_series")
        number = visual_hints.get("document_number")
        full_num = f"{series}{number}" if series and number else number
        surname = None
        given_names = None
        full_name = None
        nationality = None
        mrz_raw = None
        confidence = 0.2 if (dob or full_num) else 0.0
        is_valid = False

    fields = ExtractedFields(
        full_name=full_name,
        surname=surname,
        given_names=given_names,
        patronymic=None,
        nationality=nationality,
        date_of_birth=dob,
        document_series=series,
        document_number=number,
        full_document_number=full_num,
        mrz_raw=mrz_raw,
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


def _extract_json_block(text: str) -> Optional[dict[str, Any]]:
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


def validate_with_local_llm(
    document_type: DocumentType,
    mrz: Optional[MRZData],
    ocr_lines: list[str],
    visual_hints: dict[str, Optional[str]],
    model: Optional[str] = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 45.0,
) -> tuple[ExtractedFields, ValidationReport]:
    """Validate and enrich extracted fields using a 100% local Ollama model."""
    base_fields, base_report = deterministic_validate(
        document_type=document_type,
        mrz=mrz,
        ocr_lines=ocr_lines,
        visual_hints=visual_hints,
    )

    safe_url = _validate_local_url(ollama_url)
    available_models = list_local_ollama_models(safe_url)
    if not available_models:
        base_report.warnings.append(
            "Local Ollama service has no active models (or is not running). Used deterministic validation."
        )
        return base_fields, base_report

    selected_model = model
    if not selected_model or selected_model == "auto":
        selected_model = available_models[0]
    elif selected_model not in available_models:
        base_report.warnings.append(
            f"Requested Ollama model '{selected_model}' not found locally. Available: {available_models}. "
            "Used deterministic validation."
        )
        return base_fields, base_report

    prompt = (
        "You are a strict document data validator for passports and EU identity cards.\n"
        "Compare the visual OCR lines with the ICAO 9303 MRZ parsed draft and return ONLY valid JSON.\n"
        "Rules:\n"
        "1. Do NOT invent data. Only use values supported by MRZ or OCR lines.\n"
        "2. If MRZ checksums are valid, trust MRZ for date_of_birth and document number, "
        "unless visual OCR reveals native diacritics or Cyrillic/patronymic for full_name.\n"
        "3. Split document_series and document_number only when document clearly has a separate series "
        "(e.g. 2-digit Russian foreign passport series + 7-digit number).\n"
        "4. Output JSON keys exactly: surname, given_names, patronymic, full_name, nationality, date_of_birth (YYYY-MM-DD), "
        "document_series, document_number, full_document_number, warnings (list of strings), corrections (list of strings).\n\n"
        f"Document type: {document_type.value}\n"
        f"MRZ parsed draft: {json.dumps(mrz.model_dump() if mrz else None, ensure_ascii=False)}\n"
        f"Current deterministic fields: {json.dumps(base_fields.model_dump(), ensure_ascii=False)}\n"
        f"Visual OCR lines: {json.dumps(ocr_lines, ensure_ascii=False)}\n"
    )

    try:
        resp = httpx.post(
            f"{safe_url}/api/generate",
            json={
                "model": selected_model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        raw_response = resp.json().get("response", "")
        llm_data = _extract_json_block(raw_response)
        if not llm_data:
            base_report.warnings.append("Local LLM returned non-JSON output; kept deterministic fields.")
            return base_fields, base_report

        merged_fields = ExtractedFields(
            surname=llm_data.get("surname") or base_fields.surname,
            given_names=llm_data.get("given_names") or base_fields.given_names,
            patronymic=llm_data.get("patronymic") or base_fields.patronymic,
            full_name=llm_data.get("full_name") or base_fields.full_name,
            nationality=llm_data.get("nationality") or base_fields.nationality,
            date_of_birth=llm_data.get("date_of_birth") or base_fields.date_of_birth,
            document_series=llm_data.get("document_series") if llm_data.get("document_series") is not None else base_fields.document_series,
            document_number=llm_data.get("document_number") or base_fields.document_number,
            full_document_number=llm_data.get("full_document_number") or base_fields.full_document_number,
            mrz_raw=base_fields.mrz_raw,
        )
        llm_warnings = [str(w) for w in llm_data.get("warnings", []) if w]
        llm_corrections = [str(c) for c in llm_data.get("corrections", []) if c]

        base_report.used_llm = True
        base_report.llm_model = selected_model
        base_report.warnings.extend(llm_warnings)
        base_report.corrections.extend(llm_corrections)
        base_report.is_valid = (
            (mrz.checksums_valid if mrz else False)
            and bool(merged_fields.full_name and merged_fields.date_of_birth and merged_fields.full_document_number)
        )
        return merged_fields, base_report
    except Exception as exc:
        base_report.warnings.append(f"Local LLM validation failed ({exc}); used deterministic validation.")
        return base_fields, base_report

