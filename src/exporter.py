from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from src.schemas import PassportParseResult

CSV_COLUMNS = [
    "Source File",
    "Surname",
    "Given Names",
    "Nationality / Country",
    "Document Number",
]


def result_to_csv_row(result: PassportParseResult) -> dict[str, str]:
    """Convert a PassportParseResult into a flat CSV row dict."""
    source_name = Path(result.source_file).name
    surname = result.fields.surname or ""
    given_names = result.fields.given_names or ""
    nationality = (
        result.fields.nationality
        or (result.mrz.nationality if result.mrz else None)
        or (result.mrz.issuing_country if result.mrz else None)
        or ""
    )
    document_number = result.fields.full_document_number or result.fields.document_number or ""

    return {
        "Source File": source_name,
        "Surname": surname,
        "Given Names": given_names,
        "Nationality / Country": nationality,
        "Document Number": document_number,
    }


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
