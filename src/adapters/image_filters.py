from __future__ import annotations

import cv2
import numpy as np


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE on luminance channel and gentle sharpening for OCR readability."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    gaussian = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(bgr, 1.25, gaussian, -0.25, 0)


def enhance_sharpness(
    image: np.ndarray,
    strength: float = 0.9,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply unsharp masking to accentuate OCR-B glyph edges."""
    if image.size == 0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)


def binarize_otsu(image: np.ndarray, blur_ksize: int = 3) -> np.ndarray:
    """Convert image to binary black-on-white BGR using global Otsu thresholding."""
    if image.size == 0:
        return image
    gray = _to_grayscale(image)
    if blur_ksize >= 3:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def binarize_adaptive(
    image: np.ndarray,
    block_size: int = 31,
    c_offset: int = 8,
) -> np.ndarray:
    """Convert image to binary black-on-white BGR using Gaussian adaptive thresholding."""
    if image.size == 0:
        return image
    gray = _to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    k = max(3, block_size)
    if k % 2 == 0:
        k += 1
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        k,
        c_offset,
    )
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def build_multipass_variants(image: np.ndarray) -> dict[str, np.ndarray]:
    """Generate deterministic fallback image variants (sharpened, Otsu, adaptive threshold)."""
    sharpened = enhance_sharpness(image)
    return {
        "sharpened": sharpened,
        "otsu": binarize_otsu(sharpened),
        "adaptive": binarize_adaptive(sharpened),
    }
