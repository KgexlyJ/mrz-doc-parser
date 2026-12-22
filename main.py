# SPDX-FileCopyrightText: 2026 Bogdan Belogurov
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Edge MRZ & Identity Document Parser
Copyright (C) 2026 Bogdan Belogurov

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import sys

__all__ = [
    "OpenCVCameraAdapter",
    "build_arg_parser",
    "build_default_pipeline",
    "capture_frame_from_camera",
    "capture_frames_from_camera",
    "collect_images",
    "list_available_cameras",
    "main",
]

from src.adapters.opencv_camera_adapter import (
    OpenCVCameraAdapter,
    capture_frame_from_camera,
    capture_frames_from_camera,
    list_available_cameras,
)
from src.application.parsing_pipeline import PassportParsingPipeline
from src.cli.cli_args import build_arg_parser
from src.cli.cli_dispatch import (
    build_default_pipeline as _build_default_pipeline,
)
from src.cli.cli_dispatch import (
    collect_images,
    dispatch_camera_command,
    dispatch_file_command,
    dispatch_info_commands,
)


def build_default_pipeline() -> PassportParsingPipeline:
    """Wire concrete local adapters into the application parsing pipeline."""
    return _build_default_pipeline()


def main(argv: list[str] | None = None) -> int:
    """Entrypoint and composition root for the CLI document parsing tool."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    info_status = dispatch_info_commands(
        args=args,
        list_cameras_fn=lambda: list_available_cameras(),
    )
    if info_status is not None:
        return info_status

    if args.camera is not None:
        return dispatch_camera_command(
            args=args,
            pipeline_factory=build_default_pipeline,
            camera_factory=lambda: OpenCVCameraAdapter(),
            capture_frame_fn=capture_frame_from_camera,
            capture_frames_fn=capture_frames_from_camera,
        )

    return dispatch_file_command(
        args=args,
        parser=parser,
        pipeline_factory=build_default_pipeline,
    )


if __name__ == "__main__":
    raise SystemExit(main())
