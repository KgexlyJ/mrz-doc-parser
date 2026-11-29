from __future__ import annotations

from typing import Optional, Protocol

from src.domain.schemas import DocumentType, ExtractedFields, MRZData, ValidationReport


class LLMValidatorPort(Protocol):
    """Port for local LLM semantic cross-validation."""

    def list_models(self, base_url: Optional[str] = None) -> list[str]:
        """Return available local model names."""
        ...

    def validate(
        self,
        document_type: DocumentType,
        mrz: Optional[MRZData],
        ocr_lines: list[str],
        visual_hints: dict[str, Optional[str]],
        model: Optional[str] = None,
        ollama_url: Optional[str] = None,
    ) -> tuple[ExtractedFields, ValidationReport]:
        """Validate and enrich parsed fields using a local LLM with deterministic fallback."""
        ...
