from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

from src.adapters.camera_auto_trigger import BufferedSharpFrame
from src.adapters.fastmrz_adapter import FastMRZAdapter
from src.adapters.ollama_llm_adapter import OllamaLLMAdapter, list_local_ollama_models
from src.adapters.opencv_camera_adapter import parse_camera_device_id
from src.adapters.opencv_preprocessor import OpenCVPreprocessor
from src.adapters.rapidocr_adapter import RapidOCRAdapter
from src.application.camera_standby import StrictChecksumGate
from src.application.parsing_pipeline import PassportParsingPipeline
from src.cli.cli_output import write_outputs
from src.domain.schemas import PassportParseResult, ValidationReport

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_SAMPLES_DIR = Path("data/samples")


def build_default_pipeline() -> PassportParsingPipeline:
    """Wire concrete local adapters into the application parsing pipeline."""
    return PassportParsingPipeline(
        preprocessor=OpenCVPreprocessor(),
        ocr_engine=RapidOCRAdapter(),
        mrz_detector=FastMRZAdapter(),
        llm_validator=OllamaLLMAdapter(),
    )


def collect_images(input_path: Path) -> list[Path]:
    """Collect image paths from a single file or directory."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return [
            p
            for p in sorted(input_path.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    raise FileNotFoundError(f"Path does not exist: {input_path}")


def dispatch_info_commands(
    args: argparse.Namespace, list_cameras_fn: Callable[[], list[dict[str, Any]]]
) -> int | None:
    """Handle informational commands like --check-ollama and --list-cameras."""
    if args.check_ollama:
        models = list_local_ollama_models(args.ollama_url)
        print(json.dumps({"ollama_url": args.ollama_url, "models": models}, indent=2, ensure_ascii=False))
        return 0

    if args.list_cameras:
        cameras = list_cameras_fn()
        print(json.dumps({"cameras": cameras}, indent=2, ensure_ascii=False))
        return 0

    return None


def _build_camera_validator(
    gate: StrictChecksumGate | None,
) -> Callable[[list[BufferedSharpFrame]], tuple[bool, str | None]] | None:
    if gate is None:
        return None

    def _validate(batch: list[BufferedSharpFrame]) -> tuple[bool, str | None]:
        outcome = gate.evaluate_images(
            images=[item.frame for item in batch],
            focus_scores=[item.focus_score for item in batch],
        )
        return outcome.passed, outcome.reason

    return _validate


def _capture_camera_frames(
    args: argparse.Namespace,
    camera: Any,
    device_id: int | str,
    frame_validator: Callable[[list[BufferedSharpFrame]], tuple[bool, str | None]] | None,
    capture_frame_fn: Callable[..., Any],
    capture_frames_fn: Callable[..., Any],
) -> tuple[list[Any] | None, list[float] | None]:
    if args.consensus_frames == 1:
        frame = capture_frame_fn(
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
            return None, None
        return [frame], None

    captured = capture_frames_fn(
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
    if not captured:
        return None, None
    return [item.frame for item in captured], [item.focus_score for item in captured]


def _parse_camera_batch(
    pipeline: PassportParsingPipeline,
    frames: list[Any],
    focus_scores: list[float] | None,
    source_label: str,
    args: argparse.Namespace,
) -> PassportParseResult:
    try:
        if len(frames) == 1:
            return pipeline.parse_frame(
                image=frames[0],
                source_label=source_label,
                use_llm=not args.no_llm,
                llm_model=args.model,
                ollama_url=args.ollama_url,
                save_debug_dir=args.save_debug,
            )
        return pipeline.parse_frames(
            images=frames,
            focus_scores=focus_scores,
            source_label=source_label,
            use_llm=not args.no_llm,
            llm_model=args.model,
            ollama_url=args.ollama_url,
            save_debug_dir=args.save_debug,
        )
    except Exception as exc:
        return PassportParseResult(
            source_file=source_label,
            validation=ValidationReport(
                is_valid=False,
                warnings=[f"Failed to process camera frame: {exc}"],
            ),
        )


def dispatch_camera_command(
    args: argparse.Namespace,
    pipeline_factory: Callable[[], PassportParsingPipeline],
    camera_factory: Callable[[], Any],
    capture_frame_fn: Callable[..., Any],
    capture_frames_fn: Callable[..., Any],
) -> int:
    """Orchestrate interactive and headless camera capture workflow."""
    if args.input_path:
        print("Cannot specify both input_path and --camera.", file=sys.stderr)
        return 1
    if args.consensus_frames < 1:
        print("--consensus-frames must be >= 1.", file=sys.stderr)
        return 1

    device_id = parse_camera_device_id(args.camera)
    camera = camera_factory()
    pipeline = pipeline_factory()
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

    try:
        frames, focus_scores = _capture_camera_frames(
            args=args,
            camera=camera,
            device_id=device_id,
            frame_validator=_build_camera_validator(gate),
            capture_frame_fn=capture_frame_fn,
            capture_frames_fn=capture_frames_fn,
        )
    except RuntimeError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 1

    if not frames:
        print("Camera capture cancelled.", file=sys.stderr)
        return 0

    if gate is not None and gate.last_valid_result is not None:
        result = gate.last_valid_result
    else:
        result = _parse_camera_batch(pipeline, frames, focus_scores, source_label, args)

    write_outputs([result], single_item=True, output_path=args.output, csv_path_arg=args.csv)
    return 0


def _parse_single_image(
    pipeline: PassportParsingPipeline,
    img_path: Path,
    args: argparse.Namespace,
) -> PassportParseResult:
    try:
        return pipeline.parse_image(
            image_path=img_path,
            use_llm=not args.no_llm,
            llm_model=args.model,
            ollama_url=args.ollama_url,
            save_debug_dir=args.save_debug,
        )
    except Exception as exc:
        return PassportParseResult(
            source_file=str(img_path),
            validation=ValidationReport(
                is_valid=False,
                warnings=[f"Failed to process image: {exc}"],
            ),
        )


def dispatch_file_command(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    pipeline_factory: Callable[[], PassportParsingPipeline],
) -> int:
    """Orchestrate single-image or batch directory document parsing."""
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

    pipeline = pipeline_factory()
    parsed_results = [_parse_single_image(pipeline, img_path, args) for img_path in image_files]

    write_outputs(
        parsed_results,
        single_item=input_path.is_file(),
        output_path=args.output,
        csv_path_arg=args.csv,
    )
    return 0
