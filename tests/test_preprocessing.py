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
    upscaled = resize_for_ocr(small, max_dim=2000, min_width=900)
    assert upscaled.shape[1] == 900

    large = np.zeros((3000, 4000, 3), dtype=np.uint8)
    downscaled = resize_for_ocr(large, max_dim=2000, min_width=900)
    assert max(downscaled.shape[:2]) == 2000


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
