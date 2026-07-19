"""
document_perspective_rectifier_v2.py

Short, reusable invoice/document perspective correction module.

English:
    Detects the outer rectangle of an invoice-like document, not inner tables
    or stamps, and warps it to a flat front-facing image. The module is kept
    small on purpose so it can be reused in later phases before labeling/OCR.

فارسی:
    تشخیص کادر بیرونی فاکتور/سند و اصلاح زاویه پرسپکتیو. هدف این نسخه این است
    که جدول داخلی یا مهر به جای کل فاکتور انتخاب نشود و اگر گوشه‌ای از کادر
    بیرون تصویر بود، بخش خارج تصویر در خروجی با رنگ مشکی پر شود.
"""

from __future__ import annotations

import argparse
import asyncio
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class RectifierConfig:
    """Tunable parameters.

    English: keep thresholds conservative; returning "not reliable" is better
    than selecting an inner invoice table.
    فارسی: آستانه‌ها محافظه‌کارانه‌اند؛ انتخاب نکردن بهتر از انتخاب جدول داخلی است.
    """

    processing_max_dim: int = 1200
    analysis_max_dim: int = 640
    max_candidates_per_mask: int = 18
    min_area_ratio: float = 0.035
    max_area_ratio: float = 0.985
    min_document_area_ratio: float = 0.12
    min_bbox_width_ratio: float = 0.25
    min_bbox_height_ratio: float = 0.22
    min_content_score: float = 0.24
    min_success_confidence: float = 0.46
    edge_touch_margin_ratio: float = 0.018
    clipped_padding_ratio: float = 0.055
    expansion_factors: tuple[float, ...] = (1.18, 1.35)
    preview_max_dim: int = 1200
    output_border_value: tuple[int, int, int] = (0, 0, 0)
    debug: bool = False


@dataclass
class DetectionResult:
    """Detection result returned by detect_document_quad."""

    success: bool
    quad: Optional[np.ndarray] = None
    confidence: float = 0.0
    method: str = "none"
    reason: str = ""
    candidates_seen: int = 0
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        """Return this result as a JSON-serializable dictionary.

        فارسی: نتیجه را به‌صورت دیکشنری قابل ذخیره در JSON برمی‌گرداند.
        """
        return {
            "success": bool(self.success),
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
            "reason": self.reason,
            "candidates_seen": int(self.candidates_seen),
            "quad": self.quad.tolist() if self.quad is not None else None,
            "metadata": self.metadata,
        }


def is_supported_image(path: str | Path) -> bool:
    """Return whether the file has a supported image extension.

    فارسی: بررسی می‌کند آیا پسوند فایل تصویر پشتیبانی می‌شود یا نه.
    """
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def read_image_unicode(path: str | Path) -> Optional[np.ndarray]:
    """Read image paths that contain Persian/Unicode characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image_unicode(path: str | Path, image: np.ndarray) -> None:
    """Write image paths that contain Persian/Unicode characters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    encoded.tofile(str(path))


def resize_for_processing(image: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    """Return resized processing image and scale relative to original."""
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest <= max_dim:
        return image.copy(), 1.0
    scale = max_dim / float(largest)
    resized = cv2.resize(
        image,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def clamp01(value: float) -> float:
    """Handle clamp01 for this workflow.

    فارسی: عملیات «clamp01» را در این گردش‌کار انجام می‌دهد.
    """
    return float(np.clip(value, 0.0, 1.0))


def polygon_area(points: np.ndarray) -> float:
    """Handle polygon area for this workflow.

    فارسی: عملیات «polygon area» را در این گردش‌کار انجام می‌دهد.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    x_values = pts[:, 0]
    y_values = pts[:, 1]
    return float(
        0.5
        * abs(
            np.dot(x_values, np.roll(y_values, -1))
            - np.dot(y_values, np.roll(x_values, -1))
        )
    )


def order_quad_points(points: np.ndarray) -> np.ndarray:
    """Order quad as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered = np.array(
        [
            pts[np.argmin(sums)],
            pts[np.argmin(diffs)],
            pts[np.argmax(sums)],
            pts[np.argmax(diffs)],
        ],
        dtype=np.float32,
    )

    if len(np.unique(ordered.round(2), axis=0)) < 4 or polygon_area(ordered) <= 1:
        y_sorted = pts[np.argsort(pts[:, 1])]
        top = y_sorted[:2][np.argsort(y_sorted[:2, 0])]
        bottom = y_sorted[2:][np.argsort(y_sorted[2:, 0])]
        ordered = np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)

    return ordered


def clip_quad_to_image(quad: np.ndarray, width: int, height: int) -> np.ndarray:
    """Handle clip quad to image for this workflow.

    فارسی: عملیات «clip quad to image» را در این گردش‌کار انجام می‌دهد.
    """
    clipped = np.asarray(quad, dtype=np.float32).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, max(width - 1, 0))
    clipped[:, 1] = np.clip(clipped[:, 1], 0, max(height - 1, 0))
    return clipped


def scale_quad_to_original(quad: np.ndarray, scale: float) -> np.ndarray:
    """Handle scale quad to original for this workflow.

    فارسی: عملیات «scale quad to original» را در این گردش‌کار انجام می‌دهد.
    """
    if scale == 1.0:
        return quad.astype(np.float32)
    return (quad / scale).astype(np.float32)


def edge_length(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """Handle edge length for this workflow.

    فارسی: عملیات «edge length» را در این گردش‌کار انجام می‌دهد.
    """
    return float(np.linalg.norm(np.asarray(point_a) - np.asarray(point_b)))


def corner_angles(quad: np.ndarray) -> list[float]:
    """Return four inner angles of a quadrilateral."""
    pts = np.asarray(quad, dtype=np.float32)
    angles = []
    for index in range(4):
        prev_pt = pts[(index - 1) % 4]
        current = pts[index]
        next_pt = pts[(index + 1) % 4]
        vec_a = prev_pt - current
        vec_b = next_pt - current
        denom = max(np.linalg.norm(vec_a) * np.linalg.norm(vec_b), 1e-6)
        cos_angle = float(np.clip(np.dot(vec_a, vec_b) / denom, -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos_angle)))
    return angles


def ratio_score(value: float, low: float, good: float, high: float) -> float:
    """Simple one-sided score: grows up to good and gently fades after high."""
    if value <= low:
        return 0.0
    if value <= good:
        return clamp01((value - low) / max(good - low, 1e-6))
    if value <= high:
        return 1.0
    return clamp01(1.0 - ((value - high) / max(high, 1e-6)))


def normalize_luminance(image: np.ndarray) -> np.ndarray:
    """Normalize shadows before edge detection."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]
    blur = cv2.GaussianBlur(lightness, (0, 0), sigmaX=25, sigmaY=25)
    normalized = cv2.divide(lightness, blur, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    return clahe.apply(normalized)


def border_samples_lab(lab: np.ndarray, margin_ratio: float = 0.04) -> np.ndarray:
    """Handle border samples lab for this workflow.

    فارسی: عملیات «border samples lab» را در این گردش‌کار انجام می‌دهد.
    """
    height, width = lab.shape[:2]
    margin = max(5, int(round(min(height, width) * margin_ratio)))
    return np.concatenate(
        [
            lab[:margin, :, :].reshape(-1, 3),
            lab[-margin:, :, :].reshape(-1, 3),
            lab[:, :margin, :].reshape(-1, 3),
            lab[:, -margin:, :].reshape(-1, 3),
        ],
        axis=0,
    )


def background_likelihood(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate document foreground from image-border background samples.

    English: this implements the user's "lower outside brightness" idea in a
    temporary mask. Nothing is saved to disk here.
    فارسی: ایده کم‌کردن روشنایی بیرون فاکتور فقط روی ماسک موقت انجام می‌شود.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    samples = border_samples_lab(lab)
    background = np.median(samples, axis=0)

    color_distance = np.linalg.norm(lab - background, axis=2)
    border_distance = np.linalg.norm(samples - background, axis=1)
    scale = max(12.0, float(np.percentile(border_distance, 90)) + 8.0)
    distance_score = np.clip((color_distance - scale) / (scale * 3.0), 0.0, 1.0)
    light_score = np.clip((lightness - background[0] + 12.0) / 85.0, 0.0, 1.0)
    likelihood = np.maximum(distance_score, light_score)
    likelihood = cv2.GaussianBlur(likelihood.astype(np.float32), (5, 5), 0)

    background_similarity = np.clip(1.0 - (color_distance / (scale * 1.7)), 0.0, 1.0)
    suppressed = lightness * (1.0 - 0.55 * background_similarity) + likelihood * 48.0
    suppressed = np.clip(suppressed, 0, 255).astype(np.uint8)
    likelihood_u8 = cv2.normalize(
        likelihood,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    ).astype(np.uint8)

    return suppressed, likelihood_u8


def auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Handle auto canny for this workflow.

    فارسی: عملیات «auto canny» را در این گردش‌کار انجام می‌دهد.
    """
    median = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))
    return cv2.Canny(gray, lower, upper)


def build_detection_masks(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Build a small set of fast masks for border and page detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    normalized = normalize_luminance(image)
    suppressed_gray, foreground_likelihood = background_likelihood(image)

    close7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    close13 = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    masks: list[tuple[str, np.ndarray]] = []

    _, foreground = cv2.threshold(
        foreground_likelihood,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, close13, iterations=2)
    masks.append(("background_foreground", foreground))

    suppressed_edges = auto_canny(cv2.GaussianBlur(suppressed_gray, (5, 5), 0))
    suppressed_edges = cv2.dilate(
        cv2.morphologyEx(suppressed_edges, cv2.MORPH_CLOSE, close7),
        close7,
        iterations=1,
    )
    masks.append(("background_edges", suppressed_edges))

    luminance_edges = auto_canny(cv2.GaussianBlur(normalized, (5, 5), 0))
    luminance_edges = cv2.dilate(
        cv2.morphologyEx(luminance_edges, cv2.MORPH_CLOSE, close7),
        close7,
        iterations=1,
    )
    masks.append(("luminance_edges", luminance_edges))

    color_edges = cv2.bitwise_or(auto_canny(lab[:, :, 1]), auto_canny(lab[:, :, 2]))
    color_edges = cv2.dilate(
        cv2.morphologyEx(color_edges, cv2.MORPH_CLOSE, close7),
        close7,
        iterations=1,
    )
    masks.append(("color_edges", color_edges))

    paper_mask = (
        ((hsv[:, :, 1] <= 95) & (hsv[:, :, 2] >= 125))
        | ((hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 95))
    ).astype(np.uint8) * 255
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_OPEN, close7)
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, close13, iterations=2)
    masks.append(("paper_color_mask", paper_mask))

    _, otsu = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_edges = cv2.dilate(auto_canny(otsu), close7, iterations=1)
    masks.append(("otsu_edges", otsu_edges))

    return masks


def contour_to_quads(contour: np.ndarray, image_shape: tuple[int, int, int]) -> list[tuple[str, np.ndarray]]:
    """Create a few rectangle hypotheses from a contour."""
    height, width = image_shape[:2]
    quads: list[tuple[str, np.ndarray]] = []
    area = cv2.contourArea(contour)
    if area < max(80.0, width * height * 0.002):
        return quads

    perimeter = cv2.arcLength(contour, True)
    for epsilon_ratio in (0.015, 0.025, 0.04):
        approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
        if len(approx) == 4:
            quads.append(("contour_approx", approx.reshape(4, 2).astype(np.float32)))

    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)
    for epsilon_ratio in (0.015, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, epsilon_ratio * hull_perimeter, True)
        if len(approx) == 4:
            quads.append(("hull_approx", approx.reshape(4, 2).astype(np.float32)))

    rect = cv2.minAreaRect(contour)
    quads.append(("min_area_rect", cv2.boxPoints(rect).astype(np.float32)))

    x_value, y_value, box_width, box_height = cv2.boundingRect(contour)
    quads.append(
        (
            "axis_aligned_bbox",
            np.array(
                [
                    [x_value, y_value],
                    [x_value + box_width, y_value],
                    [x_value + box_width, y_value + box_height],
                    [x_value, y_value + box_height],
                ],
                dtype=np.float32,
            ),
        )
    )

    return quads


def edge_touch_flags(quad: np.ndarray, width: int, height: int, margin_ratio: float) -> dict[str, bool]:
    """Handle edge touch flags for this workflow.

    فارسی: عملیات «edge touch flags» را در این گردش‌کار انجام می‌دهد.
    """
    margin = max(2.0, min(width, height) * margin_ratio)
    visible = clip_quad_to_image(order_quad_points(quad), width, height)
    return {
        "left": bool(np.min(visible[:, 0]) <= margin),
        "right": bool(np.max(visible[:, 0]) >= width - 1 - margin),
        "top": bool(np.min(visible[:, 1]) <= margin),
        "bottom": bool(np.max(visible[:, 1]) >= height - 1 - margin),
    }


def complete_clipped_quad(quad: np.ndarray, image_shape: tuple[int, int, int], config: RectifierConfig) -> Optional[np.ndarray]:
    """Extend clipped sides outside the image so warpPerspective fills black.

    English: used when a document corner is cut by the photo frame.
    فارسی: وقتی گوشه فاکتور در عکس نیست، ضلع‌ها کمی بیرون تصویر ادامه داده می‌شوند.
    """
    height, width = image_shape[:2]
    ordered = order_quad_points(quad)
    flags = edge_touch_flags(ordered, width, height, config.edge_touch_margin_ratio)
    side_count = sum(int(value) for value in flags.values())
    adjacent = (
        (flags["top"] and flags["left"])
        or (flags["top"] and flags["right"])
        or (flags["bottom"] and flags["left"])
        or (flags["bottom"] and flags["right"])
    )

    if side_count < 2 or side_count == 4 or not adjacent:
        return None

    completed = ordered.copy()
    pad_x = max(10.0, width * config.clipped_padding_ratio)
    pad_y = max(10.0, height * config.clipped_padding_ratio)

    if flags["left"]:
        completed[[0, 3], 0] -= pad_x
    if flags["right"]:
        completed[[1, 2], 0] += pad_x
    if flags["top"]:
        completed[[0, 1], 1] -= pad_y
    if flags["bottom"]:
        completed[[2, 3], 1] += pad_y

    return completed.astype(np.float32)


def expand_quad(quad: np.ndarray, factor: float) -> np.ndarray:
    """Handle expand quad for this workflow.

    فارسی: عملیات «expand quad» را در این گردش‌کار انجام می‌دهد.
    """
    ordered = order_quad_points(quad)
    center = np.mean(ordered, axis=0)
    return (center + (ordered - center) * float(factor)).astype(np.float32)


def largest_component_ratio(mask: np.ndarray) -> float:
    """Handle largest component ratio for this workflow.

    فارسی: عملیات «largest component ratio» را در این گردش‌کار انجام می‌دهد.
    """
    if mask is None or mask.size == 0:
        return 0.0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return 0.0
    return float(np.max(stats[1:, cv2.CC_STAT_AREA])) / float(mask.size)


def count_components(mask: np.ndarray, min_area: int, max_area: int | None = None) -> int:
    """Handle count components for this workflow.

    فارسی: عملیات «count components» را در این گردش‌کار انجام می‌دهد.
    """
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    total = 0
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        total += 1
    return total


def inner_region(array: np.ndarray, margin_ratio: float = 0.04) -> np.ndarray:
    """Handle inner region for this workflow.

    فارسی: عملیات «inner region» را در این گردش‌کار انجام می‌دهد.
    """
    height, width = array.shape[:2]
    margin_x = int(round(width * margin_ratio))
    margin_y = int(round(height * margin_ratio))
    if margin_x <= 0 or margin_y <= 0:
        return array
    if width <= 2 * margin_x + 4 or height <= 2 * margin_y + 4:
        return array
    return array[margin_y : height - margin_y, margin_x : width - margin_x]


def border_ring(array: np.ndarray, margin_ratio: float = 0.08) -> np.ndarray:
    """Handle border ring for this workflow.

    فارسی: عملیات «border ring» را در این گردش‌کار انجام می‌دهد.
    """
    height, width = array.shape[:2]
    margin_x = max(1, int(round(width * margin_ratio)))
    margin_y = max(1, int(round(height * margin_ratio)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:margin_y, :] = True
    mask[-margin_y:, :] = True
    mask[:, :margin_x] = True
    mask[:, -margin_x:] = True
    return array[mask]


def warp_quad_for_analysis(image: np.ndarray, quad: np.ndarray, config: RectifierConfig) -> Optional[np.ndarray]:
    """Handle warp quad for analysis for this workflow.

    فارسی: عملیات «warp quad for analysis» را در این گردش‌کار انجام می‌دهد.
    """
    ordered = order_quad_points(quad)
    top = edge_length(ordered[0], ordered[1])
    right = edge_length(ordered[1], ordered[2])
    bottom = edge_length(ordered[2], ordered[3])
    left = edge_length(ordered[3], ordered[0])
    target_width = int(round(max(top, bottom)))
    target_height = int(round(max(right, left)))

    if target_width < 24 or target_height < 24:
        return None

    scale = min(1.0, config.analysis_max_dim / float(max(target_width, target_height)))
    target_width = max(24, int(round(target_width * scale)))
    target_height = max(24, int(round(target_height * scale)))
    destination = np.array(
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=config.output_border_value,
    )


def content_features(image: np.ndarray, quad: np.ndarray, config: RectifierConfig) -> dict:
    """Measure whether a candidate contains a full invoice-like document."""
    warped = warp_quad_for_analysis(image, quad, config)
    if warped is None:
        return {
            "content_score": 0.0,
            "paper_score": 0.0,
            "ink_score": 0.0,
            "table_score": 0.0,
            "text_score": 0.0,
            "colored_form_score": 0.0,
            "stamp_dominance_score": 0.0,
            "content_extent_score": 0.0,
            "dark_border_ratio": 0.0,
            "mostly_blank": True,
        }

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    normalized = normalize_luminance(warped)
    gray_inner = inner_region(gray)
    hsv_inner = inner_region(hsv)
    hsv_ring = border_ring(hsv)
    gray_ring = border_ring(gray)

    light_ratio = float(np.mean(gray_inner >= 155))
    whiteish_ratio = float(np.mean((hsv_inner[:, :, 1] <= 95) & (hsv_inner[:, :, 2] >= 135)))
    colored_ratio = float(np.mean((hsv_inner[:, :, 1] >= 35) & (hsv_inner[:, :, 2] >= 95)))
    colored_border_ratio = float(np.mean((hsv_ring[:, 1] >= 35) & (hsv_ring[:, 2] >= 90)))
    dark_border_ratio = float(np.mean(gray_ring <= 55))

    blue_mask = (
        (hsv_inner[:, :, 0] >= 85)
        & (hsv_inner[:, :, 0] <= 140)
        & (hsv_inner[:, :, 1] >= 45)
        & (hsv_inner[:, :, 2] >= 70)
    ).astype(np.uint8) * 255
    blue_ratio = float(np.count_nonzero(blue_mask)) / max(blue_mask.size, 1)
    blue_component_ratio = largest_component_ratio(blue_mask)

    blurred = cv2.GaussianBlur(normalized, (3, 3), 0)
    _, ink_mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    ink_mask = cv2.morphologyEx(
        ink_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
    )
    ink_inner = inner_region(ink_mask, margin_ratio=0.07)
    ink_ratio = float(np.count_nonzero(ink_inner)) / max(ink_inner.size, 1)

    height, width = gray.shape[:2]
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, width // 10), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, height // 10)))
    horizontal = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, vertical_kernel)
    table_mask = cv2.bitwise_or(inner_region(horizontal, 0.07), inner_region(vertical, 0.07))
    table_ratio = float(np.count_nonzero(table_mask)) / max(table_mask.size, 1)
    horizontal_count = count_components(inner_region(horizontal, 0.07), min_area=18)
    vertical_count = count_components(inner_region(vertical, 0.07), min_area=18)

    text_mask = cv2.bitwise_and(
        ink_inner,
        cv2.bitwise_not(
            cv2.dilate(
                table_mask,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                iterations=1,
            )
        ),
    )
    text_count = count_components(text_mask, min_area=3, max_area=max(60, text_mask.size // 180))

    content_mask = cv2.bitwise_or(table_mask, text_mask)
    ys, xs = np.where(content_mask > 0)
    if len(xs) >= 10:
        content_area = (float(np.max(xs) - np.min(xs) + 1) * float(np.max(ys) - np.min(ys) + 1))
        extent_ratio = content_area / max(content_mask.size, 1)
    else:
        extent_ratio = 0.0

    paper_score = max(
        ratio_score(light_ratio, 0.08, 0.36, 0.99),
        ratio_score(whiteish_ratio, 0.06, 0.28, 0.99),
        ratio_score(colored_ratio, 0.08, 0.30, 0.98),
    )
    ink_score = max(ratio_score(ink_ratio, 0.002, 0.018, 0.45), ratio_score(float(np.mean(gray_inner <= 120)), 0.002, 0.018, 0.55))
    table_score = clamp01((table_ratio / 0.018) * 0.45 + min(horizontal_count + vertical_count, 8) / 8.0 * 0.55)
    text_score = clamp01(text_count / 42.0)
    extent_score = ratio_score(extent_ratio, 0.05, 0.22, 0.98)
    colored_form_score = clamp01(colored_border_ratio / 0.30)
    stamp_dominance = clamp01(max((blue_ratio - 0.025) / 0.12, (blue_component_ratio - 0.015) / 0.10))
    stamp_dominance *= 1.0 - 0.65 * colored_form_score

    content_score = clamp01(
        0.30 * paper_score
        + 0.14 * ink_score
        + 0.24 * table_score
        + 0.18 * text_score
        + 0.08 * extent_score
        + 0.06 * colored_form_score
    )
    if table_score < 0.10 and text_score < 0.16:
        content_score *= 0.45
    if stamp_dominance > 0.35 and table_score < 0.35:
        content_score *= 0.55
    if dark_border_ratio > 0.45 and extent_score < 0.35:
        content_score *= 0.65

    mostly_blank = light_ratio > 0.84 and ink_ratio < 0.006 and table_score < 0.10
    if mostly_blank:
        content_score *= 0.45

    return {
        "content_score": round(float(content_score), 4),
        "paper_score": round(float(paper_score), 4),
        "ink_score": round(float(ink_score), 4),
        "table_score": round(float(table_score), 4),
        "text_score": round(float(text_score), 4),
        "colored_form_score": round(float(colored_form_score), 4),
        "stamp_dominance_score": round(float(stamp_dominance), 4),
        "content_extent_score": round(float(extent_score), 4),
        "dark_border_ratio": round(float(dark_border_ratio), 4),
        "light_ratio": round(float(light_ratio), 4),
        "ink_ratio": round(float(ink_ratio), 4),
        "table_line_ratio": round(float(table_ratio), 4),
        "horizontal_line_count": int(horizontal_count),
        "vertical_line_count": int(vertical_count),
        "text_component_count": int(text_count),
        "mostly_blank": bool(mostly_blank),
    }


def score_quad(quad: np.ndarray, image: np.ndarray, method: str, mask_name: str, config: RectifierConfig) -> Optional[dict]:
    """Score a quad. High score means "full invoice page", not "any rectangle"."""
    height, width = image.shape[:2]
    source_quad = order_quad_points(quad)
    visible_quad = clip_quad_to_image(source_quad, width, height)
    outside_count = int(
        np.count_nonzero(
            (source_quad[:, 0] < 0)
            | (source_quad[:, 1] < 0)
            | (source_quad[:, 0] > width - 1)
            | (source_quad[:, 1] > height - 1)
        )
    )

    area_ratio = polygon_area(visible_quad) / max(width * height, 1)
    if area_ratio < config.min_area_ratio or area_ratio > config.max_area_ratio:
        return None

    x_min, y_min = np.min(visible_quad, axis=0)
    x_max, y_max = np.max(visible_quad, axis=0)
    bbox_width_ratio = float(x_max - x_min + 1) / max(width, 1)
    bbox_height_ratio = float(y_max - y_min + 1) / max(height, 1)
    if bbox_width_ratio < config.min_bbox_width_ratio or bbox_height_ratio < config.min_bbox_height_ratio:
        return None

    if not cv2.isContourConvex(source_quad.astype(np.float32).reshape(-1, 1, 2)):
        return None

    edges = [
        edge_length(source_quad[0], source_quad[1]),
        edge_length(source_quad[1], source_quad[2]),
        edge_length(source_quad[2], source_quad[3]),
        edge_length(source_quad[3], source_quad[0]),
    ]
    if min(edges) < 18:
        return None

    angles = corner_angles(source_quad)
    if min(angles) < 18 or max(angles) > 164:
        return None

    flags = edge_touch_flags(source_quad, width, height, config.edge_touch_margin_ratio)
    edge_touch_count = sum(int(value) for value in flags.values())
    opposite_balance = min(
        min(edges[0], edges[2]) / max(edges[0], edges[2], 1e-6),
        min(edges[1], edges[3]) / max(edges[1], edges[3], 1e-6),
    )
    angle_score = min(
        clamp01((min(angles) - 18.0) / 55.0),
        clamp01((164.0 - max(angles)) / 55.0),
    )
    fill_score = clamp01(area_ratio / 0.45)
    bbox_score = min(clamp01(bbox_width_ratio / 0.58), clamp01(bbox_height_ratio / 0.58))
    geometry_score = 0.34 * fill_score + 0.26 * bbox_score + 0.22 * angle_score + 0.18 * opposite_balance

    features = content_features(image, source_quad, config)
    aspect = max(
        bbox_width_ratio / max(bbox_height_ratio, 1e-6),
        bbox_height_ratio / max(bbox_width_ratio, 1e-6),
    )
    inner_table_candidate = (
        area_ratio < config.min_document_area_ratio
        or aspect > 3.2
        or (bbox_width_ratio < 0.42 and bbox_height_ratio > 0.45)
        or (bbox_height_ratio < 0.32 and bbox_width_ratio > 0.55)
    )
    image_frame_candidate = bbox_width_ratio > 0.985 and bbox_height_ratio > 0.985 and edge_touch_count >= 3
    recoverable_clipped = (
        edge_touch_count >= 2
        and area_ratio >= config.min_document_area_ratio
        and features["content_score"] >= 0.42
        and not inner_table_candidate
    )

    method_bonus = {
        "contour_approx": 0.09,
        "hull_approx": 0.07,
        "min_area_rect": 0.02,
        "axis_aligned_bbox": -0.02,
        "clipped_completion": 0.05,
        "margin_expansion": 0.035,
    }.get(method, 0.0)
    confidence = 0.48 * geometry_score + 0.52 * features["content_score"] + method_bonus

    if features["colored_form_score"] > 0.55 and features["table_score"] > 0.25:
        confidence += 0.04
    if features["stamp_dominance_score"] > 0.35:
        confidence *= 0.68
    if inner_table_candidate:
        confidence *= 0.48
    if image_frame_candidate:
        confidence *= 0.25
    if edge_touch_count >= 2 and not recoverable_clipped:
        confidence *= 0.58
    if features["content_extent_score"] < 0.16 and area_ratio > 0.35:
        confidence *= 0.75

    return {
        "quad": source_quad,
        "visible_quad": visible_quad,
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "method": method,
        "mask": mask_name,
        "area_ratio": round(float(area_ratio), 4),
        "bbox_width_ratio": round(float(bbox_width_ratio), 4),
        "bbox_height_ratio": round(float(bbox_height_ratio), 4),
        "source_aspect_ratio": round(float(aspect), 4),
        "geometry_score": round(float(geometry_score), 4),
        "opposite_balance": round(float(opposite_balance), 4),
        "min_angle": round(float(min(angles)), 2),
        "max_angle": round(float(max(angles)), 2),
        "edge_touch_count": int(edge_touch_count),
        "source_outside_count": int(outside_count),
        "inner_table_candidate": bool(inner_table_candidate),
        "image_frame_candidate": bool(image_frame_candidate),
        "recoverable_clipped": bool(recoverable_clipped),
        **features,
    }


def collect_candidates(image: np.ndarray, config: RectifierConfig) -> list[dict]:
    """Collect candidates for this workflow.

    فارسی: عملیات گردآوری «candidates» را در این گردش‌کار انجام می‌دهد.
    """
    candidates: list[dict] = []
    base_candidates: list[dict] = []

    for mask_name, mask in build_detection_masks(image):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[: config.max_candidates_per_mask]

        for contour in contours:
            for method, quad in contour_to_quads(contour, image.shape):
                scored = score_quad(quad, image, method, mask_name, config)
                if scored is None:
                    continue
                candidates.append(scored)
                base_candidates.append(scored)

    # Complete clipped pages and expand strong inner hypotheses slightly.
    # تکمیل گوشه‌های بریده و بزرگ‌کردن محدود کاندیدهای داخلی قوی.
    source_candidates = sorted(base_candidates, key=lambda item: item["confidence"], reverse=True)[:10]
    for candidate in source_candidates:
        completed = complete_clipped_quad(candidate["visible_quad"], image.shape, config)
        if completed is not None:
            scored = score_quad(completed, image, "clipped_completion", f'{candidate["mask"]}_completed', config)
            if scored is not None and scored["source_outside_count"] < 4:
                scored["derived_from"] = f'{candidate["mask"]}:{candidate["method"]}'
                candidates.append(scored)

        if candidate["source_outside_count"] == 0 and candidate["area_ratio"] < 0.50:
            strong_content = candidate["content_score"] >= 0.45 and (
                candidate["table_score"] >= 0.30 or candidate["text_score"] >= 0.45
            )
            if strong_content:
                for factor in config.expansion_factors:
                    expanded = expand_quad(candidate["visible_quad"], factor)
                    scored = score_quad(expanded, image, "margin_expansion", f'{candidate["mask"]}_expanded', config)
                    if scored is not None and scored["area_ratio"] > candidate["area_ratio"] * 1.08:
                        scored["derived_from"] = f'{candidate["mask"]}:{candidate["method"]}'
                        scored["expansion_factor"] = float(factor)
                        candidates.append(scored)

    return candidates


def hard_reject_candidate(candidate: dict, config: RectifierConfig) -> bool:
    """Reject candidates that are almost certainly not the full document."""
    if candidate["content_score"] < config.min_content_score:
        return True
    if candidate["image_frame_candidate"]:
        return True
    if candidate["inner_table_candidate"]:
        return True
    if candidate["source_outside_count"] >= 4:
        return True
    if candidate["edge_touch_count"] >= 2 and not candidate["recoverable_clipped"]:
        return True
    if candidate["stamp_dominance_score"] > 0.55 and candidate["table_score"] < 0.35:
        return True
    return False


def summarize_candidate(candidate: dict, rank: int) -> dict:
    """Handle summarize candidate for this workflow.

    فارسی: عملیات «summarize candidate» را در این گردش‌کار انجام می‌دهد.
    """
    fields = [
        "confidence",
        "area_ratio",
        "bbox_width_ratio",
        "bbox_height_ratio",
        "content_score",
        "paper_score",
        "ink_score",
        "table_score",
        "text_score",
        "colored_form_score",
        "stamp_dominance_score",
        "content_extent_score",
        "dark_border_ratio",
        "edge_touch_count",
        "source_outside_count",
        "inner_table_candidate",
        "image_frame_candidate",
        "recoverable_clipped",
        "derived_from",
        "expansion_factor",
    ]
    summary = {
        "rank": rank,
        "method": f'{candidate["mask"]}:{candidate["method"]}',
    }
    for field_name in fields:
        if field_name in candidate:
            value = candidate[field_name]
            summary[field_name] = round(float(value), 4) if isinstance(value, float) else value
    return summary


def detect_document_quad(image: np.ndarray, config: RectifierConfig | None = None) -> DetectionResult:
    """Detect the outer document rectangle in an image."""
    config = config or RectifierConfig()
    if image is None:
        return DetectionResult(False, reason="empty_image")

    original_height, original_width = image.shape[:2]
    processing_image, scale = resize_for_processing(image, config.processing_max_dim)
    candidates = collect_candidates(processing_image, config)
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    valid_candidates = [item for item in candidates if not hard_reject_candidate(item, config)]

    fallback_quad = np.array(
        [
            [0, 0],
            [original_width - 1, 0],
            [original_width - 1, original_height - 1],
            [0, original_height - 1],
        ],
        dtype=np.float32,
    )

    if not candidates:
        return DetectionResult(
            False,
            quad=fallback_quad,
            reason="no_rectangle_candidate",
            metadata={"image_width": original_width, "image_height": original_height},
        )

    best_raw = candidates[0]
    best = valid_candidates[0] if valid_candidates else best_raw
    success = bool(valid_candidates and best["confidence"] >= config.min_success_confidence)
    reason = "ok"
    if not success:
        if best_raw.get("image_frame_candidate"):
            reason = "image_frame_candidate"
        elif best_raw.get("inner_table_candidate"):
            reason = "inner_table_or_stamp_candidate"
        elif best_raw.get("content_score", 0.0) < config.min_content_score:
            reason = "weak_invoice_content"
        else:
            reason = "low_confidence"

    quad_original = order_quad_points(scale_quad_to_original(best["quad"], scale))
    if best.get("source_outside_count", 0) == 0 and best.get("method") != "clipped_completion":
        quad_original = clip_quad_to_image(quad_original, original_width, original_height)

    top_candidates = [summarize_candidate(item, index) for index, item in enumerate(candidates[:6], start=1)]
    return DetectionResult(
        success=success,
        quad=quad_original,
        confidence=float(best["confidence"]),
        method=f'{best["mask"]}:{best["method"]}',
        reason=reason,
        candidates_seen=len(candidates),
        metadata={
            "scale": scale,
            "image_width": original_width,
            "image_height": original_height,
            "valid_candidates": len(valid_candidates),
            "top_candidates": top_candidates,
            "best": summarize_candidate(best, 1),
        },
    )


def rectify_perspective(
    image: np.ndarray,
    quad: np.ndarray,
    output_size: tuple[int, int] | None = None,
    border_value: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Warp quadrilateral document region to a rectangle."""
    ordered = order_quad_points(quad)
    top = edge_length(ordered[0], ordered[1])
    right = edge_length(ordered[1], ordered[2])
    bottom = edge_length(ordered[2], ordered[3])
    left = edge_length(ordered[3], ordered[0])

    if output_size is None:
        target_width = max(1, int(round(max(top, bottom))))
        target_height = max(1, int(round(max(right, left))))
    else:
        target_width, target_height = output_size

    destination = np.array(
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def rectify_image(image: np.ndarray, config: RectifierConfig | None = None) -> tuple[DetectionResult, Optional[np.ndarray]]:
    """Detect and rectify one image without saving anything."""
    config = config or RectifierConfig()
    result = detect_document_quad(image, config)
    if not result.success or result.quad is None:
        return result, None
    rectified = rectify_perspective(image, result.quad, border_value=config.output_border_value)
    return result, rectified


def rectify_image_file(
    path: str | Path,
    output_path: str | Path | None = None,
    config: RectifierConfig | None = None,
) -> dict:
    """Rectify one file. Saves only when output_path is provided."""
    config = config or RectifierConfig()
    image = read_image_unicode(path)
    if image is None:
        return {"path": str(path), "success": False, "reason": "read_failed"}

    result, rectified = rectify_image(image, config)
    saved_path = None
    if output_path is not None and rectified is not None:
        write_image_unicode(output_path, rectified)
        saved_path = str(output_path)

    return {
        "path": str(path),
        "success": bool(result.success),
        "reason": result.reason,
        "result": result.as_dict(),
        "rectified": rectified,
        "output_path": saved_path,
    }


async def rectify_image_file_async(
    path: str | Path,
    output_path: str | Path | None = None,
    config: RectifierConfig | None = None,
) -> dict:
    """Async wrapper for GUI or later batch pipelines."""
    return await asyncio.to_thread(rectify_image_file, path, output_path, config)


async def rectify_image_files_async(
    paths: Iterable[str | Path],
    output_dir: str | Path | None = None,
    config: RectifierConfig | None = None,
) -> list[dict]:
    """Handle rectify image files async for this workflow.

    فارسی: عملیات «rectify image files async» را در این گردش‌کار انجام می‌دهد.
    """
    tasks = []
    output_dir_path = Path(output_dir) if output_dir is not None else None
    for path in paths:
        output_path = None
        if output_dir_path is not None:
            output_path = output_dir_path / f"{Path(path).stem}_rectified{Path(path).suffix}"
        tasks.append(rectify_image_file_async(path, output_path, config))
    return list(await asyncio.gather(*tasks))


def rectify_image_files_parallel(
    paths: Iterable[str | Path],
    output_dir: str | Path | None = None,
    config: RectifierConfig | None = None,
    max_workers: int | None = None,
) -> list[dict]:
    """Threaded batch processing. OpenCV releases the GIL in heavy operations."""
    config = config or RectifierConfig()
    path_list = list(paths)
    output_dir_path = Path(output_dir) if output_dir is not None else None

    def worker(path: str | Path) -> dict:
        """Handle worker for this workflow.

        فارسی: عملیات «worker» را در این گردش‌کار انجام می‌دهد.
        """
        output_path = None
        if output_dir_path is not None:
            output_path = output_dir_path / f"{Path(path).stem}_rectified{Path(path).suffix}"
        item = rectify_image_file(path, output_path, config)
        item.pop("rectified", None)
        return item

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(worker, path_list))


def resize_preview(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Resize preview for this workflow.

    فارسی: عملیات تغییر اندازه «preview» را در این گردش‌کار انجام می‌دهد.
    """
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest <= max_dim:
        return image
    scale = max_dim / float(largest)
    return cv2.resize(
        image,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def draw_quad(image: np.ndarray, quad: Optional[np.ndarray], color: tuple[int, int, int], thickness: int = 3) -> np.ndarray:
    """Draw quad for this workflow.

    فارسی: عملیات ترسیم «quad» را در این گردش‌کار انجام می‌دهد.
    """
    preview = image.copy()
    if quad is None:
        return preview
    points = np.round(order_quad_points(quad)).astype(np.int32)
    cv2.polylines(preview, [points], True, color, thickness, cv2.LINE_AA)
    return preview


def show_resizable_preview(window_name: str, image: np.ndarray, max_dim: int = 1200) -> None:
    """Show a preview that fits the screen and remains resizable."""
    preview = resize_preview(image, max_dim)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.imshow(window_name, preview)
    cv2.resizeWindow(window_name, preview.shape[1], preview.shape[0])


def show_detection_preview(image: np.ndarray, result: DetectionResult, rectified: Optional[np.ndarray], config: RectifierConfig) -> None:
    """Visual debug preview for IDE runs."""
    color = (0, 220, 0) if result.success else (0, 180, 255)
    preview = draw_quad(image, result.quad, color)
    label = f"{result.method} | conf={result.confidence:.2f} | {result.reason}"
    cv2.putText(preview, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    show_resizable_preview("Detected document corners", preview, config.preview_max_dim)
    if rectified is not None:
        show_resizable_preview("Perspective corrected preview", rectified, config.preview_max_dim)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def pick_images_with_dialog() -> list[Path]:
    """IDE-friendly image picker. No command line is required."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return []

    root = tk.Tk()
    root.withdraw()
    filetypes = [("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")]
    paths = filedialog.askopenfilenames(title="Select invoice images", filetypes=filetypes)
    root.destroy()
    return [Path(path) for path in paths]


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line arguments.

    فارسی: آرگومان‌های خط فرمان را تجزیه و اعتبارسنجی می‌کند.
    """
    parser = argparse.ArgumentParser(description="Detect and correct invoice perspective.")
    parser.add_argument("images", nargs="*", help="Image paths. Empty opens a file picker.")
    parser.add_argument("--output-dir", default=None, help="Optional folder for saving rectified images.")
    parser.add_argument("--no-preview", action="store_true", help="Disable preview windows.")
    return parser.parse_args()


def main() -> None:
    """Run from PyCharm/IDE or command line."""
    args = parse_args()
    config = RectifierConfig()
    paths = [Path(path) for path in args.images] if args.images else pick_images_with_dialog()
    if not paths:
        print("No image selected.")
        return

    output_dir = Path(args.output_dir) if args.output_dir else None
    for path in paths:
        if not is_supported_image(path):
            print(f"Skipped unsupported file: {path}")
            continue
        output_path = None
        if output_dir is not None:
            output_path = output_dir / f"{path.stem}_rectified{path.suffix}"
        item = rectify_image_file(path, output_path, config)
        result = DetectionResult(**item["result"])
        print(f"{path.name}: {item['reason']} | {result.method} | conf={result.confidence:.2f}")
        if not args.no_preview:
            image = read_image_unicode(path)
            show_detection_preview(image, result, item.get("rectified"), config)


if __name__ == "__main__":
    main()
