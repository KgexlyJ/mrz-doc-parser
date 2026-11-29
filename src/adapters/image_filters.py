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


def suppress_glare_and_shadows(
    image: np.ndarray,
    kernel_size: int = 35,
    clip_limit: float = 2.5,
) -> np.ndarray:
    """Normalize uneven ambient lighting and suppress lamination glare on document crops."""
    if image.size == 0:
        return image
    gray = _to_grayscale(image)
    k = max(3, kernel_size)
    if k % 2 == 0:
        k += 1

    # Estimate slow-varying background illumination (shadows + specular glare) via closing.
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, morph_kernel)
    background = cv2.GaussianBlur(background, (15, 15), 0)

    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(normalized)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def binarize_sauvola(
    image: np.ndarray,
    window_size: int = 31,
    k: float = 0.04,
    r: float = 128.0,
) -> np.ndarray:
    """Apply fast local Sauvola adaptive thresholding for glare and shadow recovery."""
    if r <= 0:
        raise ValueError(f"r must be positive, got {r}")
    if image.size == 0:
        return image

    gray = _to_grayscale(image).astype(np.float32)
    win = max(3, window_size)
    if win % 2 == 0:
        win += 1

    mean = cv2.boxFilter(gray, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE)
    sq_mean = cv2.boxFilter(gray * gray, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE)
    variance = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(variance)

    threshold = mean * (1.0 + k * (std / float(r) - 1.0))
    binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def build_multipass_variants(image: np.ndarray) -> dict[str, np.ndarray]:
    """Generate deterministic fallback image variants including glare/shadow suppression and Sauvola."""
    sharpened = enhance_sharpness(image)
    glare_suppressed = suppress_glare_and_shadows(image)
    return {
        "sharpened": sharpened,
        "otsu": binarize_otsu(sharpened),
        "adaptive": binarize_adaptive(sharpened),
        "glare_suppressed": glare_suppressed,
        "sauvola": binarize_sauvola(glare_suppressed),
    }
