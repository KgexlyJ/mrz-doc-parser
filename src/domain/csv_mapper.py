from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath

from src.domain.schemas import PassportParseResult

CSV_COLUMNS = [
    "Source File",
    "Surname",
    "Given Names",
    "Nationality / Country",
    "Document Number",
]


def _extract_filename(source_file: str) -> str:
    if "\\" in source_file:
        return PureWindowsPath(source_file).name
    return PurePosixPath(source_file).name


def result_to_csv_row(result: PassportParseResult) -> dict[str, str]:
    """Convert a PassportParseResult into a flat CSV row dict."""
    source_name = _extract_filename(result.source_file)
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
