from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from src.application.parsing_pipeline import PassportParsingPipeline
from src.domain.field_validator import describe_checksum_gate_failure, passes_strict_icao_checksums
from src.domain.schemas import PassportParseResult, ValidationReport


@dataclass(frozen=True)
class StandbyAttemptResult:
    """Outcome of a single strict checksum gating pass inside the continuous standby loop."""

    passed: bool
    result: PassportParseResult
    reason: Optional[str] = None


class StrictChecksumGate:
    """Application gate that accepts captured frames only when 100% ICAO 9303 check digits pass."""

    def __init__(
        self,
        pipeline: PassportParsingPipeline,
        source_label: str = "camera:0",
        use_llm: bool = True,
        llm_model: Optional[str] = "auto",
        ollama_url: Optional[str] = None,
        save_debug_dir: Optional[str | Path] = None,
        on_reject: Optional[Callable[[int, str], None]] = None,
    ) -> None:
        self._pipeline = pipeline
        self._source_label = source_label
        self._use_llm = use_llm
        self._llm_model = llm_model
        self._ollama_url = ollama_url
        self._save_debug_dir = save_debug_dir
        self._on_reject = on_reject
        self.attempts: int = 0
        self.last_result: Optional[PassportParseResult] = None
        self.last_valid_result: Optional[PassportParseResult] = None

    def evaluate_images(
        self,
        images: list[Any],
        focus_scores: Optional[list[float]] = None,
    ) -> StandbyAttemptResult:
        """Parse captured frame(s) and gate completion on 100% valid ICAO 9303 checksums."""
        if not images:
            raise ValueError("Input frame list cannot be empty")

        self.attempts += 1
        try:
            if len(images) == 1:
                result = self._pipeline.parse_frame(
                    image=images[0],
                    source_label=self._source_label,
                    use_llm=self._use_llm,
                    llm_model=self._llm_model,
                    ollama_url=self._ollama_url,
                    save_debug_dir=self._save_debug_dir,
                )
            else:
                result = self._pipeline.parse_frames(
                    images=images,
                    focus_scores=focus_scores,
                    source_label=self._source_label,
                    use_llm=self._use_llm,
                    llm_model=self._llm_model,
                    ollama_url=self._ollama_url,
                    save_debug_dir=self._save_debug_dir,
                )
        except Exception as exc:
            reason = f"OCR error ({exc}) - rescanning"
            result = PassportParseResult(
                source_file=self._source_label,
                validation=ValidationReport(
                    is_valid=False,
                    warnings=[f"Failed to process camera frame: {exc}"],
                ),
            )
            self.last_result = result
            if self._on_reject is not None:
                self._on_reject(self.attempts, reason)
            return StandbyAttemptResult(passed=False, result=result, reason=reason)

        self.last_result = result
        if passes_strict_icao_checksums(result.mrz):
            self.last_valid_result = result
            return StandbyAttemptResult(passed=True, result=result, reason=None)

        reason = describe_checksum_gate_failure(result.mrz)
        if self._on_reject is not None:
            self._on_reject(self.attempts, reason)
        return StandbyAttemptResult(passed=False, result=result, reason=reason)
