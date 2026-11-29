from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol


class ImagePreprocessorPort(Protocol):
    """Port for loading, normalizing, cropping, and enhancing document images."""

    def preprocess(
        self,
        image_path: str | Path,
        save_debug_dir: Optional[str | Path] = None,
        max_dim: int = 1600,
    ) -> dict[str, Any]:
        """Run preprocessing pipeline and return named image variants."""
        ...

    def preprocess_frame(
        self,
        image: Any,
        save_debug_dir: Optional[str | Path] = None,
        debug_stem: str = "frame",
        max_dim: int = 1600,
    ) -> dict[str, Any]:
        """Run preprocessing pipeline on an in-memory image array."""
        ...

    def crop_mrz(self, image: Any) -> Any:
        """Crop the bottom MRZ zone from an image."""
        ...

    def build_multipass(self, image: Any) -> dict[str, Any]:
        """Generate sharpened and binarized image variants for deterministic fallback."""
        ...

    def save_debug_image(self, image: Any, output_path: str | Path) -> None:
        """Persist a debug intermediate image to disk."""
        ...
