from __future__ import annotations

import cv2
import numpy as np

DEFAULT_MAX_IMAGE_DIM = 1600
DEFAULT_MRZ_BOTTOM_FRACTION = 0.40


def resize_for_ocr(
    image: np.ndarray,
    max_dim: int = DEFAULT_MAX_IMAGE_DIM,
    min_width: int = 900,
) -> np.ndarray:
    """Resize overly large or overly small images while preserving aspect ratio."""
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


def crop_mrz_zone(
    image: np.ndarray,
    bottom_fraction: float = DEFAULT_MRZ_BOTTOM_FRACTION,
) -> np.ndarray:
    """Crop the lower third/bottom region of the document where the MRZ zone resides."""
    if not (0.0 < bottom_fraction <= 1.0):
        raise ValueError(f"bottom_fraction must be in (0, 1], got {bottom_fraction}")
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return image
    y_start = max(0, min(h - 1, int(round(h * (1.0 - bottom_fraction)))))
    return image[y_start:h, 0:w].copy()
