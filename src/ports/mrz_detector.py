from __future__ import annotations

from typing import Any, Protocol


class MRZDetectorPort(Protocol):
    """Port for dedicated MRZ zone detectors."""

    def detect_lines(self, image: Any) -> list[str]:
        """Extract raw MRZ candidate lines from an image, or return empty list."""
        ...
