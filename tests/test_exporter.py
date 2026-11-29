from __future__ import annotations

import csv
import sys
from pathlib import Path

from main import main as cli_main
from src.adapters.csv_exporter import export_results_to_csv
from src.domain.csv_mapper import CSV_COLUMNS
from src.domain.schemas import DocumentType, ExtractedFields, MRZData, PassportParseResult

from tests.document_renderer import render_synthetic_eu_id_card, render_synthetic_passport


def test_export_results_to_csv_columns_and_values(tmp_path: Path) -> None:
    results = [
        PassportParseResult(
            source_file="data/samples/ru_passport.jpg",
            document_type=DocumentType.PASSPORT_TD3,
            fields=ExtractedFields(
                surname="IVANOV",
                given_names="IVAN",
                nationality="RUS",
                document_series="75",
                document_number="1234567",
                full_document_number="751234567",
            ),
        ),
        PassportParseResult(
            source_file="data/samples/de_id.png",
            document_type=DocumentType.ID_CARD_TD1,
            fields=ExtractedFields(
                surname="MUSTERMANN",
                given_names="ERIKA",
                document_number="T22000129",
                full_document_number="T22000129",
            ),
            mrz=MRZData(
                format="TD1",
                nationality="DEU",
                issuing_country="DEU",
            ),
        ),
    ]

    csv_file = tmp_path / "out" / "passports.csv"
    exported = export_results_to_csv(results, csv_file)
    assert exported.exists()

    with exported.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0] == {
        "Source File": "ru_passport.jpg",
        "Surname": "IVANOV",
        "Given Names": "IVAN",
        "Nationality / Country": "RUS",
        "Document Number": "751234567",
    }
    assert rows[1] == {
        "Source File": "de_id.png",
        "Surname": "MUSTERMANN",
        "Given Names": "ERIKA",
        "Nationality / Country": "DEU",
        "Document Number": "T22000129",
    }


def test_cli_batch_directory_to_csv(tmp_path: Path, monkeypatch) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    render_synthetic_passport(samples_dir / "01_passport.png")
    render_synthetic_eu_id_card(samples_dir / "02_eu_id.png")

    csv_out = tmp_path / "results.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", str(samples_dir), "--no-llm", "--csv", str(csv_out)],
    )
    exit_code = cli_main()
    assert exit_code == 0
    assert csv_out.exists()

    with csv_out.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 2
    assert rows[0]["Source File"] == "01_passport.png"
    assert rows[0]["Surname"] == "IVANOV"
    assert rows[0]["Given Names"] == "IVAN"
    assert rows[0]["Nationality / Country"] == "RUS"
    assert rows[0]["Document Number"] == "751234567"

    assert rows[1]["Source File"] == "02_eu_id.png"
    assert rows[1]["Surname"] == "MUSTERMANN"
    assert rows[1]["Given Names"] == "ERIKA"
    assert rows[1]["Nationality / Country"] == "DEU"
    assert rows[1]["Document Number"] == "T22000129"
