from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from src.domain.schemas import PassportParseResult


class ResultExporterPort(Protocol):
    """Port for exporting parsed passport/ID results."""

    def export_csv(self, results: Sequence[PassportParseResult], csv_path: str | Path) -> Path:
        """Write parsed results to a CSV file and return the written path."""
        ...
