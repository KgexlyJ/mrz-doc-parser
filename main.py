from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.adapters.camera_auto_trigger import (
    DEFAULT_CONSENSUS_FRAMES,
    DEFAULT_FOCUS_THRESHOLD,
    DEFAULT_MOTION_THRESHOLD,
    DEFAULT_STABILITY_WINDOW_MS,
    BufferedSharpFrame,
)
from src.adapters.csv_exporter import CSVResultExporter
from src.adapters.fastmrz_adapter import FastMRZAdapter
from src.adapters.ollama_llm_adapter import DEFAULT_OLLAMA_URL, OllamaLLMAdapter, list_local_ollama_models
from src.adapters.opencv_camera_adapter import (
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    OpenCVCameraAdapter,
    capture_frame_from_camera,
    capture_frames_from_camera,
    list_available_cameras,
    parse_camera_device_id,
)
from src.adapters.opencv_preprocessor import OpenCVPreprocessor
from src.adapters.rapidocr_adapter import RapidOCRAdapter
from src.application.camera_standby import StrictChecksumGate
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
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Capture from a USB/UVC camera index (e.g., 0) or device path (e.g., /dev/video0).",
    )
    parser.add_argument(
        "--camera-width",
        type=int,
        default=DEFAULT_CAMERA_WIDTH,
        help=f"Requested USB camera frame width (default: {DEFAULT_CAMERA_WIDTH}).",
    )
    parser.add_argument(
        "--camera-height",
        type=int,
        default=DEFAULT_CAMERA_HEIGHT,
        help=f"Requested USB camera frame height (default: {DEFAULT_CAMERA_HEIGHT}).",
    )
    parser.add_argument(
        "--camera-fps",
        type=int,
        default=None,
        help="Optional USB camera frame rate (FPS).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Capture a camera frame directly without opening an OpenCV preview window.",
    )
    parser.add_argument(
        "--no-auto-trigger",
        action="store_true",
        help="Disable zero-click auto-trigger and use manual SPACE/ENTER capture only.",
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=DEFAULT_MOTION_THRESHOLD,
        help=f"Max frame-to-frame motion score for auto-trigger (default: {DEFAULT_MOTION_THRESHOLD}).",
    )
    parser.add_argument(
        "--focus-threshold",
        type=float,
        default=DEFAULT_FOCUS_THRESHOLD,
        help=f"Min Laplacian focus variance for auto-trigger (default: {DEFAULT_FOCUS_THRESHOLD}).",
    )
    parser.add_argument(
        "--stability-ms",
        type=int,
        default=DEFAULT_STABILITY_WINDOW_MS,
        help=f"Required stable window in ms for auto-trigger (default: {DEFAULT_STABILITY_WINDOW_MS}).",
    )
    parser.add_argument(
        "--no-document-gate",
        action="store_true",
        help="Disable contour-based document presence gate for auto-trigger.",
    )
    parser.add_argument(
        "--no-strict-checksum",
        action="store_true",
        help="Disable strict ICAO 9303 checksum gating and return after the first camera capture attempt.",
    )
    parser.add_argument(
        "--consensus-frames",
        type=int,
        default=DEFAULT_CONSENSUS_FRAMES,
        help=(
            "Number of consecutive sharp frames for multi-frame MRZ temporal consensus "
            f"(default: {DEFAULT_CONSENSUS_FRAMES}; set 1 for single-frame capture)."
        ),
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe and list available USB/UVC camera devices.",
    )
    return parser


def _write_outputs(
    parsed_results: list[PassportParseResult],
    single_item: bool,
    output_path: str | None,
    csv_path_arg: str | None,
) -> None:
    json_items = [r.model_dump(mode="json") for r in parsed_results]
    payload = json_items[0] if len(json_items) == 1 and single_item else json_items
    formatted_json = json.dumps(payload, indent=2, ensure_ascii=False)
    print(formatted_json)

    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted_json, encoding="utf-8")

    if csv_path_arg:
        exporter: ResultExporterPort = CSVResultExporter()
        csv_path = exporter.export_csv(parsed_results, csv_path_arg)
        print(f"CSV exported ({len(parsed_results)} rows): {csv_path}", file=sys.stderr)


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

    if args.list_cameras:
        cameras = list_available_cameras()
        print(json.dumps({"cameras": cameras}, indent=2, ensure_ascii=False))
        return 0

    if args.camera is not None:
        if args.input_path:
            print("Cannot specify both input_path and --camera.", file=sys.stderr)
            return 1
        if args.consensus_frames < 1:
            print("--consensus-frames must be >= 1.", file=sys.stderr)
            return 1

        device_id = parse_camera_device_id(args.camera)
        camera = OpenCVCameraAdapter()
        pipeline = build_default_pipeline()
        source_label = f"camera:{device_id}"
        gate = (
            None
            if args.no_strict_checksum
            else StrictChecksumGate(
                pipeline=pipeline,
                source_label=source_label,
                use_llm=not args.no_llm,
                llm_model=args.model,
                ollama_url=args.ollama_url,
                save_debug_dir=args.save_debug,
                on_reject=lambda attempt, reason: print(f"[Standby #{attempt}] {reason}", file=sys.stderr),
            )
        )

        def _validate_camera_batch(batch: list[BufferedSharpFrame]) -> tuple[bool, str | None]:
            assert gate is not None
            outcome = gate.evaluate_images(
                images=[item.frame for item in batch],
                focus_scores=[item.focus_score for item in batch],
            )
            return outcome.passed, outcome.reason

        frame_validator = _validate_camera_batch if gate is not None else None
        try:
            if args.consensus_frames == 1:
                frame = capture_frame_from_camera(
                    camera=camera,
                    device_id=device_id,
                    width=args.camera_width,
                    height=args.camera_height,
                    fps=args.camera_fps,
                    preview=not args.no_preview,
                    auto_trigger=not args.no_auto_trigger,
                    motion_threshold=args.motion_threshold,
                    focus_threshold=args.focus_threshold,
                    stability_window_ms=args.stability_ms,
                    require_document_presence=not args.no_document_gate,
                    frame_validator=frame_validator,
                )
                if frame is None:
                    print("Camera capture cancelled.", file=sys.stderr)
                    return 0
                frames_to_parse = [frame]
                focus_scores = None
            else:
                captured_frames = capture_frames_from_camera(
                    camera=camera,
                    device_id=device_id,
                    width=args.camera_width,
                    height=args.camera_height,
                    fps=args.camera_fps,
                    preview=not args.no_preview,
                    auto_trigger=not args.no_auto_trigger,
                    motion_threshold=args.motion_threshold,
                    focus_threshold=args.focus_threshold,
                    stability_window_ms=args.stability_ms,
                    require_document_presence=not args.no_document_gate,
                    consensus_frames=args.consensus_frames,
                    frame_validator=frame_validator,
                )
                if not captured_frames:
                    print("Camera capture cancelled.", file=sys.stderr)
                    return 0
                frames_to_parse = [item.frame for item in captured_frames]
                focus_scores = [item.focus_score for item in captured_frames]
        except RuntimeError as exc:
            print(f"Camera error: {exc}", file=sys.stderr)
            return 1

        if gate is not None and gate.last_valid_result is not None:
            result = gate.last_valid_result
        else:
            try:
                if len(frames_to_parse) == 1:
                    result = pipeline.parse_frame(
                        image=frames_to_parse[0],
                        source_label=source_label,
                        use_llm=not args.no_llm,
                        llm_model=args.model,
                        ollama_url=args.ollama_url,
                        save_debug_dir=args.save_debug,
                    )
                else:
                    result = pipeline.parse_frames(
                        images=frames_to_parse,
                        focus_scores=focus_scores,
                        source_label=source_label,
                        use_llm=not args.no_llm,
                        llm_model=args.model,
                        ollama_url=args.ollama_url,
                        save_debug_dir=args.save_debug,
                    )
            except Exception as exc:
                result = PassportParseResult(
                    source_file=source_label,
                    validation=ValidationReport(
                        is_valid=False,
                        warnings=[f"Failed to process camera frame: {exc}"],
                    ),
                )
        _write_outputs([result], single_item=True, output_path=args.output, csv_path_arg=args.csv)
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

    _write_outputs(
        parsed_results,
        single_item=input_path.is_file(),
        output_path=args.output,
        csv_path_arg=args.csv,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
