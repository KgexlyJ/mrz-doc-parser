from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.adapters.image_filters import build_multipass_variants, enhance_contrast
from src.adapters.image_geometry import (
    DEFAULT_MAX_IMAGE_DIM,
    crop_mrz_zone,
    deskew_image,
    detect_and_crop_document,
    resize_for_ocr,
)
from src.adapters.image_io import load_image, save_image


def preprocess_pipeline(
    image_path: str | Path,
    save_debug_dir: Optional[str | Path] = None,
    max_dim: int = DEFAULT_MAX_IMAGE_DIM,
) -> dict[str, np.ndarray]:
    """Run full CV preprocessing and return image variants for OCR & MRZ extraction."""
    original = load_image(image_path)
    oriented = resize_for_ocr(original, max_dim=max_dim)
    cropped, was_cropped = detect_and_crop_document(oriented)
    deskewed = deskew_image(cropped)
    enhanced = enhance_contrast(deskewed)
    mrz_crop = crop_mrz_zone(enhanced)

    variants: dict[str, np.ndarray] = {
        "oriented": oriented,
        "deskewed": deskewed,
        "enhanced": enhanced,
        "mrz_crop": mrz_crop,
    }
    if was_cropped:
        variants["cropped"] = cropped

    if save_debug_dir is not None:
        debug_path = Path(save_debug_dir)
        stem = Path(image_path).stem
        for name, img in variants.items():
            save_image(img, debug_path / f"{stem}_{name}.png")

    return variants


class OpenCVPreprocessor:
    """OpenCV/Pillow adapter implementing ImagePreprocessorPort."""

    def preprocess(
        self,
        image_path: str | Path,
        save_debug_dir: Optional[str | Path] = None,
        max_dim: int = DEFAULT_MAX_IMAGE_DIM,
    ) -> dict[str, np.ndarray]:
        return preprocess_pipeline(image_path, save_debug_dir=save_debug_dir, max_dim=max_dim)

    def crop_mrz(self, image: np.ndarray) -> np.ndarray:
        return crop_mrz_zone(image)

    def build_multipass(self, image: np.ndarray) -> dict[str, np.ndarray]:
        return build_multipass_variants(image)

    def save_debug_image(self, image: np.ndarray, output_path: str | Path) -> None:
        save_image(image, output_path)
