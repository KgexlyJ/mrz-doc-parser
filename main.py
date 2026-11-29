from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.adapters.csv_exporter import CSVResultExporter
from src.adapters.fastmrz_adapter import FastMRZAdapter
from src.adapters.ollama_llm_adapter import DEFAULT_OLLAMA_URL, OllamaLLMAdapter, list_local_ollama_models
from src.adapters.opencv_preprocessor import OpenCVPreprocessor
from src.adapters.rapidocr_adapter import RapidOCRAdapter
from src.application.parsing_pipeline import PassportParsingPipeline
from src.domain.schemas import PassportParseResult, ValidationReport
from src.ports.result_exporter import ResultExporterPort


def build_default_pipeline() -> PassportParsingPipeline:
    """Wire concrete local adapters into the application parsing pipeline."""
    return PassportParsingPipeline(
        preprocessor=OpenCVPreprocessor(),
        ocr_engine=RapidOCRAdapter(),
        mrz_detector=FastMRZAdapter(),
        llm_validator=OllamaLLMAdapter(),
    )


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_SAMPLES_DIR = Path("data/samples")


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return [
            p
            for p in sorted(input_path.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    raise FileNotFoundError(f"Path does not exist: {input_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="100% Local Passport & EU ID Card Parsing Tool (CV + OCR + ICAO MRZ + Local LLM)."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default=None,
        help="Path to an image file or directory (defaults to data/samples when --csv is set).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Optional path to save JSON results.",
    )
    parser.add_argument(
        "-c",
        "--csv",
        type=str,
        default=None,
        help=(
            "Optional path to save results in CSV format "
            "(Surname, Given Names, Nationality, Document Number)."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        help="Local Ollama model name for validation (default: auto).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable local LLM validation and use deterministic ICAO/OCR validation only.",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help="Local Ollama URL (only localhost/127.0.0.1 is allowed).",
    )
    parser.add_argument(
        "--save-debug",
        type=str,
        default=None,
        help="Optional directory to save preprocessed intermediate images.",
    )
    parser.add_argument(
        "--check-ollama",
        action="store_true",
        help="Check local Ollama availability and list installed models.",
    )
    return parser


def main() -> int:
    # Ensure UTF-8 output on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_arg_parser()
    args = parser.parse_args()

    if args.check_ollama:
        models = list_local_ollama_models(args.ollama_url)
        print(json.dumps({"ollama_url": args.ollama_url, "models": models}, indent=2, ensure_ascii=False))
        return 0

    if not args.input_path:
        if args.csv:
            input_path = DEFAULT_SAMPLES_DIR
        else:
            parser.print_help()
            return 1
    else:
        input_path = Path(args.input_path)

    image_files = collect_images(input_path)
    if not image_files:
        print(f"No supported image files found in: {input_path}", file=sys.stderr)
        return 1

    pipeline = build_default_pipeline()
    parsed_results: list[PassportParseResult] = []
    for img_path in image_files:
        try:
            result = pipeline.parse_image(
                image_path=img_path,
                use_llm=not args.no_llm,
                llm_model=args.model,
                ollama_url=args.ollama_url,
                save_debug_dir=args.save_debug,
            )
        except Exception as exc:
            result = PassportParseResult(
                source_file=str(img_path),
                validation=ValidationReport(
                    is_valid=False,
                    warnings=[f"Failed to process image: {exc}"],
                ),
            )
        parsed_results.append(result)

    json_items = [r.model_dump(mode="json") for r in parsed_results]
    payload = json_items[0] if len(json_items) == 1 and input_path.is_file() else json_items
    formatted_json = json.dumps(payload, indent=2, ensure_ascii=False)
    print(formatted_json)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted_json, encoding="utf-8")

    if args.csv:
        exporter: ResultExporterPort = CSVResultExporter()
        csv_path = exporter.export_csv(parsed_results, args.csv)
        print(f"CSV exported ({len(parsed_results)} rows): {csv_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
