from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

from src.adapters.csv_exporter import CSVResultExporter
from src.domain.schemas import PassportParseResult
from src.ports.result_exporter import ResultExporterPort


def format_results_json(parsed_results: Sequence[PassportParseResult], single_item: bool) -> str:
    """Format parsed results into an indented JSON string payload."""
    json_items = [r.model_dump(mode="json") for r in parsed_results]
    payload = json_items[0] if len(json_items) == 1 and single_item else json_items
    return json.dumps(payload, indent=2, ensure_ascii=False)


def write_outputs(
    parsed_results: list[PassportParseResult],
    single_item: bool,
    output_path: str | None,
    csv_path_arg: str | None,
    exporter: ResultExporterPort | None = None,
) -> None:
    """Print results JSON to stdout and optionally write JSON and CSV to disk."""
    formatted_json = format_results_json(parsed_results, single_item=single_item)
    print(formatted_json)

    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted_json, encoding="utf-8")

    if csv_path_arg:
        active_exporter = exporter or CSVResultExporter()
        csv_path = active_exporter.export_csv(parsed_results, csv_path_arg)
        print(f"CSV exported ({len(parsed_results)} rows): {csv_path}", file=sys.stderr)
