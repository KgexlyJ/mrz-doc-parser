from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from src.adapters.image_filters import (
    binarize_adaptive,
    binarize_otsu,
    binarize_sauvola,
    build_multipass_variants,
    enhance_contrast,
    enhance_sharpness,
    suppress_glare_and_shadows,
)
from src.adapters.image_geometry import (
    DEFAULT_MRZ_BOTTOM_FRACTION,
    crop_mrz_zone,
    detect_and_crop_document,
    resize_for_ocr,
)
from src.adapters.image_io import load_image, save_image
from src.adapters.opencv_preprocessor import preprocess_pipeline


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
    assert {"oriented", "deskewed", "enhanced", "mrz_crop"}.issubset(variants.keys())
    assert (debug_dir / "card_enhanced.png").exists()
    assert (debug_dir / "card_mrz_crop.png").exists()


def test_crop_mrz_zone() -> None:
    img = np.zeros((1000, 1400, 3), dtype=np.uint8)
    # Mark upper zone and bottom zone with distinct pixel values
    img[:600, :] = 50
    img[600:, :] = 200

    cropped = crop_mrz_zone(img)
    assert cropped.shape == (int(round(1000 * DEFAULT_MRZ_BOTTOM_FRACTION)), 1400, 3)
    assert np.all(cropped == 200)

    third = crop_mrz_zone(img, bottom_fraction=1.0 / 3.0)
    assert third.shape[0] < 350
    assert third.shape[1] == 1400

    with pytest.raises(ValueError):
        crop_mrz_zone(img, bottom_fraction=0.0)


def test_enhance_sharpness_and_binarization_variants() -> None:
    # Low-contrast synthetic image (background=185, text=150)
    low_contrast = np.full((180, 420, 3), 185, dtype=np.uint8)
    cv2.putText(low_contrast, "P<RUS", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (150, 150, 150), 4)

    sharpened = enhance_sharpness(low_contrast)
    assert sharpened.shape == low_contrast.shape
    assert sharpened.dtype == np.uint8

    otsu = binarize_otsu(low_contrast)
    assert otsu.shape == low_contrast.shape
    assert set(np.unique(otsu)).issubset({0, 255})
    assert np.any(otsu == 0) and np.any(otsu == 255)

    # Uneven lighting gradient with dark text on both bright and shadowed halves
    gradient_bg = np.tile(np.linspace(235, 85, 420, dtype=np.uint8), (180, 1))
    uneven = np.stack([gradient_bg, gradient_bg, gradient_bg], axis=-1)
    cv2.putText(uneven, "LEFT", (25, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (170, 170, 170), 4)
    cv2.putText(uneven, "RIGHT", (230, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (35, 35, 35), 4)

    adaptive = binarize_adaptive(uneven, block_size=31, c_offset=8)
    assert adaptive.shape == uneven.shape
    assert set(np.unique(adaptive)).issubset({0, 255})
    assert np.any(adaptive[:, :180] == 0)
    assert np.any(adaptive[:, 220:] == 0)

    variants = build_multipass_variants(uneven)
    assert set(variants.keys()) == {
        "sharpened",
        "otsu",
        "adaptive",
        "glare_suppressed",
        "sauvola",
    }
    for variant in variants.values():
        assert variant.shape == uneven.shape


def test_suppress_glare_and_shadows_and_sauvola() -> None:
    # Build synthetic MRZ-like image with uneven ambient shadow AND bright lamination glare spot
    h, w = 180, 480
    yy, xx = np.mgrid[0:h, 0:w]
    ambient = np.tile(np.linspace(235, 65, w, dtype=np.uint8), (h, 1))
    canvas = np.stack([ambient, ambient, ambient], axis=-1)

    cv2.putText(canvas, "P<RUSIVAN", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3)
    cv2.putText(canvas, "751234567", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3)

    # Overlay shiny glare highlight across the center-left characters
    glare_blob = np.exp(-(((xx - 160.0) / 90.0) ** 2 + ((yy - 95.0) / 45.0) ** 2))
    glare_canvas = canvas.astype(np.float32) * (1.0 - 0.80 * glare_blob[:, :, None]) + 250.0 * (
        0.80 * glare_blob[:, :, None]
    )
    degraded = np.clip(glare_canvas, 0, 255).astype(np.uint8)

    glare_suppressed = suppress_glare_and_shadows(degraded)
    assert glare_suppressed.shape == degraded.shape
    assert glare_suppressed.dtype == np.uint8

    sauvola = binarize_sauvola(glare_suppressed, window_size=30, k=0.04)
    assert sauvola.shape == degraded.shape
    assert set(np.unique(sauvola)).issubset({0, 255})
    # Both glare-affected left zone and shadowed right zone retain dark foreground strokes
    assert np.any(sauvola[:, :220] == 0)
    assert np.any(sauvola[:, 220:] == 0)

    # Edge cases: empty input and invalid r
    empty = np.empty((0, 0, 3), dtype=np.uint8)
    assert suppress_glare_and_shadows(empty).size == 0
    assert binarize_sauvola(empty).size == 0
    with pytest.raises(ValueError, match="r must be positive"):
        binarize_sauvola(degraded, r=0.0)
