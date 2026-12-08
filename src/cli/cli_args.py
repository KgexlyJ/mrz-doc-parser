from __future__ import annotations

import argparse

from src.adapters.camera_auto_trigger import (
    DEFAULT_CONSENSUS_FRAMES,
    DEFAULT_FOCUS_THRESHOLD,
    DEFAULT_MOTION_THRESHOLD,
    DEFAULT_STABILITY_WINDOW_MS,
)
from src.adapters.ollama_llm_adapter import DEFAULT_OLLAMA_URL
from src.adapters.opencv_camera_adapter import (
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
)


def _add_input_output_args(parser: argparse.ArgumentParser) -> None:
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
        help="Optional path to save results in CSV format.",
    )
    parser.add_argument(
        "--save-debug",
        type=str,
        default=None,
        help="Optional directory to save preprocessed intermediate images.",
    )


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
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
        "--check-ollama",
        action="store_true",
        help="Check local Ollama availability and list installed models.",
    )


def _add_camera_device_args(parser: argparse.ArgumentParser) -> None:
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
        "--list-cameras",
        action="store_true",
        help="Probe and list available USB/UVC camera devices.",
    )


def _add_camera_trigger_args(parser: argparse.ArgumentParser) -> None:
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


def build_arg_parser() -> argparse.ArgumentParser:
    """Build unified CLI argument parser partitioned by subsystem."""
    parser = argparse.ArgumentParser(
        description="100% Local Passport & EU ID Card Parsing Tool (CV + OCR + ICAO MRZ + Local LLM)."
    )
    _add_input_output_args(parser)
    _add_llm_args(parser)
    _add_camera_device_args(parser)
    _add_camera_trigger_args(parser)
    return parser
