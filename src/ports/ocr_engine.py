from __future__ import annotations

from typing import Any, Protocol

from src.domain.schemas import OCRBox


class OCREnginePort(Protocol):
    """Port for local optical character recognition engines."""

    def recognize(self, image: Any) -> list[OCRBox]:
        """Recognize text regions in an in-memory image array."""
        ...
