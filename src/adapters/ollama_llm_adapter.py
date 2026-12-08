from __future__ import annotations

from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from src.domain.field_validator import (
    build_validation_prompt,
    deterministic_validate,
    extract_json_block,
    merge_llm_fields,
)
from src.domain.schemas import DocumentType, ExtractedFields, MRZData, ValidationReport

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_local_url(url: str) -> str:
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
    safe_url = validate_local_url(base_url)
    try:
        resp = httpx.get(f"{safe_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", []) if "name" in m]
    except Exception:
        return []


def _resolve_local_model(safe_url: str, model: Optional[str], base_report: ValidationReport) -> Optional[str]:
    available_models = list_local_ollama_models(safe_url)
    if not available_models:
        base_report.warnings.append(
            "Local Ollama service has no active models (or is not running). Used deterministic validation."
        )
        return None

    if not model or model == "auto":
        return available_models[0]
    if model not in available_models:
        base_report.warnings.append(
            f"Requested Ollama model '{model}' not found locally. Available: {available_models}. "
            "Used deterministic validation."
        )
        return None
    return model


def _execute_llm_request(
    safe_url: str, selected_model: str, prompt: str, timeout: float
) -> Optional[dict[str, Any]]:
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
    return extract_json_block(raw_response)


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

    safe_url = validate_local_url(ollama_url)
    selected_model = _resolve_local_model(safe_url, model, base_report)
    if not selected_model:
        return base_fields, base_report

    prompt = build_validation_prompt(
        document_type=document_type,
        mrz=mrz,
        base_fields=base_fields,
        ocr_lines=ocr_lines,
    )

    try:
        llm_data = _execute_llm_request(safe_url, selected_model, prompt, timeout=timeout)
        if not llm_data:
            base_report.warnings.append("Local LLM returned non-JSON output; kept deterministic fields.")
            return base_fields, base_report

        return merge_llm_fields(
            base_fields=base_fields,
            base_report=base_report,
            mrz=mrz,
            llm_data=llm_data,
            model_name=selected_model,
        )
    except Exception as exc:
        base_report.warnings.append(f"Local LLM validation failed ({exc}); used deterministic validation.")
        return base_fields, base_report


class OllamaLLMAdapter:
    """Local Ollama adapter implementing LLMValidatorPort."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 45.0) -> None:
        self._base_url = base_url
        self._timeout = timeout

    def list_models(self, base_url: Optional[str] = None) -> list[str]:
        return list_local_ollama_models(base_url or self._base_url)

    def validate(
        self,
        document_type: DocumentType,
        mrz: Optional[MRZData],
        ocr_lines: list[str],
        visual_hints: dict[str, Optional[str]],
        model: Optional[str] = None,
        ollama_url: Optional[str] = None,
    ) -> tuple[ExtractedFields, ValidationReport]:
        return validate_with_local_llm(
            document_type=document_type,
            mrz=mrz,
            ocr_lines=ocr_lines,
            visual_hints=visual_hints,
            model=model,
            ollama_url=ollama_url or self._base_url,
            timeout=self._timeout,
        )
