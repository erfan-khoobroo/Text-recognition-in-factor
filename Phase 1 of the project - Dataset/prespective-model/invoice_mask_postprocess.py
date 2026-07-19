"""Convert invoice segmentation masks into stable document quadrilaterals.

English:
    This module isolates the largest invoice mask, derives an ordered four-corner
    polygon, and supplies drawing helpers used by the segmentation and perspective
    pipeline. It contains no file-management policy and never replaces source images.

فارسی:
    این ماژول بزرگ‌ترین ماسک فاکتور را جدا می‌کند، چهار گوشهٔ مرتب سند را
    به دست می‌آورد و ابزار ترسیم موردنیاز خط لولهٔ بخش‌بندی و اصلاح پرسپکتیو
    را فراهم می‌کند. این فایل تصویر اصلی را جایگزین یا حذف نمی‌کند.
"""

from __future__ import annotations

import cv2
import numpy as np


def _largest_contour(mask: np.ndarray):
    """Handle largest contour for this workflow.

    فارسی: عملیات «largest contour» را در این گردش‌کار انجام می‌دهد.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def clean_invoice_mask(mask: np.ndarray, close_ratio: float = 0.018) -> np.ndarray:
    """Remove small edge waves/cuts from a predicted invoice mask.

    The model may follow small sinusoidal cuts on a torn invoice edge. This
    function keeps the broad document shape by closing small gaps, filling the
    largest component, and returning a smooth binary mask.
    """
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    binary = (mask > 0).astype(np.uint8) * 255
    height, width = binary.shape[:2]
    kernel_size = max(5, int(round(min(width, height) * close_ratio)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contour = _largest_contour(binary)
    cleaned = np.zeros_like(binary)
    if contour is not None:
        cv2.drawContours(cleaned, [contour], -1, 255, thickness=cv2.FILLED)
    return cleaned


def invoice_quad_from_mask(
    mask: np.ndarray,
    epsilon_ratio: float = 0.025,
    use_convex_hull: bool = True,
) -> np.ndarray | None:
    """Convert a predicted/cleaned invoice mask to a stable 4-point frame.

    For slightly wavy or finely torn edges, convex hull + polygon approximation
    usually gives a better outer frame than following every small contour bend.
    """
    cleaned = clean_invoice_mask(mask)
    contour = _largest_contour(cleaned)
    if contour is None or cv2.contourArea(contour) < 100:
        return None

    source = cv2.convexHull(contour) if use_convex_hull else contour
    perimeter = cv2.arcLength(source, True)
    approx = cv2.approxPolyDP(source, epsilon_ratio * perimeter, True)
    if len(approx) == 4:
        return approx.reshape(4, 2).astype(np.float32)

    rect = cv2.minAreaRect(source)
    return cv2.boxPoints(rect).astype(np.float32)


def draw_quad(image: np.ndarray, quad: np.ndarray | None) -> np.ndarray:
    """Draw quad for this workflow.

    فارسی: عملیات ترسیم «quad» را در این گردش‌کار انجام می‌دهد.
    """
    preview = image.copy()
    if quad is None:
        return preview
    points = np.round(quad).astype(np.int32)
    cv2.polylines(preview, [points], True, (0, 220, 0), 3, cv2.LINE_AA)
    return preview
