from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from src.domain.csv_mapper import CSV_COLUMNS, result_to_csv_row
from src.domain.schemas import PassportParseResult


def export_results_to_csv(
    results: Sequence[PassportParseResult],
    csv_path: str | Path,
) -> Path:
    """Export batch parsing results to a UTF-8 BOM CSV file (Excel-compatible)."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for item in results:
            writer.writerow(result_to_csv_row(item))

    return path


class CSVResultExporter:
    """CSV filesystem exporter implementing ResultExporterPort."""

    def export_csv(self, results: Sequence[PassportParseResult], csv_path: str | Path) -> Path:
        return export_results_to_csv(results, csv_path)
