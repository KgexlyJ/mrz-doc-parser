from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk with EXIF orientation correction and Unicode path support."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    try:
        with Image.open(path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            rgb = np.array(pil_img)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to decode image: {path}")
        return image


def save_image(image: np.ndarray, output_path: str | Path) -> None:
    """Save an image to disk with Unicode path support."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise ValueError(f"Failed to encode image for {path}")
    path.write_bytes(encoded.tobytes())


DEFAULT_MAX_IMAGE_DIM = 1600


def resize_for_ocr(
    image: np.ndarray,
    max_dim: int = DEFAULT_MAX_IMAGE_DIM,
    min_width: int = 900,
) -> np.ndarray:
    """Resize overly large or overly small images while preserving aspect ratio.

    Images whose longest side exceeds ``max_dim`` (1600px by default) are downscaled
    before running document, MRZ, and OCR detectors to save CPU time.
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        return cv2.resize(
            image,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    if w < min_width:
        scale = min(min_width / float(w), max_dim / float(longest))
        if scale > 1.0:
            return cv2.resize(
                image,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
    return image


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect

    max_width = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    max_height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))

    if max_width < 200 or max_height < 120:
        return image

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def detect_and_crop_document(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect a rectangular document boundary and apply perspective crop if confident."""
    h, w = image.shape[:2]
    image_area = float(h * w)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edged, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.25 * image_area or area > 0.96 * image_area:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            warped = _four_point_transform(image, approx.reshape(4, 2).astype("float32"))
            if warped is not image:
                return warped, True

    return image, False


def deskew_image(image: np.ndarray, max_angle: float = 12.0) -> np.ndarray:
    """Correct minor horizontal skew (up to max_angle degrees) using Hough line estimation."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=100,
        minLineLength=max(40, image.shape[1] // 8),
        maxLineGap=20,
    )
    if lines is None:
        return image

    angles: list[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = int(x2 - x1), int(y2 - y1)
        if abs(dx) < 10:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if -max_angle <= angle <= max_angle:
            angles.append(angle)

    if len(angles) < 3:
        return image

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.4:
        return image

    h, w = image.shape[:2]
    rot_matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), median_angle, 1.0)
    return cv2.warpAffine(
        image,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE on luminance channel and gentle sharpening for OCR readability."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    gaussian = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(bgr, 1.25, gaussian, -0.25, 0)


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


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


DEFAULT_MRZ_BOTTOM_FRACTION = 0.40


def crop_mrz_zone(
    image: np.ndarray,
    bottom_fraction: float = DEFAULT_MRZ_BOTTOM_FRACTION,
) -> np.ndarray:
    """Crop the lower third/bottom region of the document where the MRZ zone resides.

    Defaulting to the bottom 40% covers both 2-line (TD2/TD3) and 3-line (TD1)
    ICAO 9303 MRZ blocks while excluding upper watermarks and visual zone text.
    """
    if not (0.0 < bottom_fraction <= 1.0):
        raise ValueError(f"bottom_fraction must be in (0, 1], got {bottom_fraction}")
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return image
    y_start = max(0, min(h - 1, int(round(h * (1.0 - bottom_fraction)))))
    return image[y_start:h, 0:w].copy()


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

    variants = {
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

