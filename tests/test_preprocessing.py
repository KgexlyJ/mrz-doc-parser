from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.preprocessing import (
    detect_and_crop_document,
    enhance_contrast,
    load_image,
    preprocess_pipeline,
    resize_for_ocr,
    save_image,
)


def test_unicode_path_save_and_load(tmp_path: Path) -> None:
    img = np.full((240, 360, 3), 220, dtype=np.uint8)
    cv2.putText(img, "TEST", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 3)

    unicode_path = tmp_path / "паспорт_тест.png"
    save_image(img, unicode_path)
    loaded = load_image(unicode_path)

    assert loaded.shape == img.shape


def test_resize_for_ocr() -> None:
    small = np.zeros((200, 300, 3), dtype=np.uint8)
    upscaled = resize_for_ocr(small)
    assert upscaled.shape == (600, 900, 3)

    large_landscape = np.zeros((3000, 4000, 3), dtype=np.uint8)
    downscaled_landscape = resize_for_ocr(large_landscape)
    assert downscaled_landscape.shape == (1200, 1600, 3)
    assert max(downscaled_landscape.shape[:2]) == 1600

    large_portrait = np.zeros((3200, 1800, 3), dtype=np.uint8)
    downscaled_portrait = resize_for_ocr(large_portrait)
    assert downscaled_portrait.shape == (1600, 900, 3)
    assert max(downscaled_portrait.shape[:2]) == 1600

    tall_narrow = np.zeros((1200, 300, 3), dtype=np.uint8)
    capped_upscale = resize_for_ocr(tall_narrow)
    assert max(capped_upscale.shape[:2]) == 1600


def test_preprocess_pipeline_enforces_1600px_limit(tmp_path: Path) -> None:
    oversized = np.full((2400, 3200, 3), 240, dtype=np.uint8)
    img_path = tmp_path / "oversized.png"
    save_image(oversized, img_path)

    variants = preprocess_pipeline(img_path)
    for variant in variants.values():
        assert max(variant.shape[:2]) <= 1600
    assert max(variants["oriented"].shape[:2]) == 1600


def test_detect_and_crop_document_and_pipeline(tmp_path: Path) -> None:
    # Draw a bright rectangular card on a dark background
    canvas = np.full((900, 1200, 3), 20, dtype=np.uint8)
    cv2.rectangle(canvas, (150, 150), (1050, 750), (245, 245, 245), thickness=-1)
    cv2.putText(canvas, "EU ID CARD", (220, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3)

    cropped, was_cropped = detect_and_crop_document(canvas)
    assert was_cropped is True
    assert cropped.shape[0] < canvas.shape[0]
    assert cropped.shape[1] < canvas.shape[1]

    enhanced = enhance_contrast(cropped)
    assert enhanced.shape == cropped.shape

    img_path = tmp_path / "card.png"
    debug_dir = tmp_path / "debug"
    save_image(canvas, img_path)

    variants = preprocess_pipeline(img_path, save_debug_dir=debug_dir)
    assert {"oriented", "deskewed", "enhanced"}.issubset(variants.keys())
    assert (debug_dir / "card_enhanced.png").exists()
