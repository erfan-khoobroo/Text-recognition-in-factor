"""
document_perspective_rectifier.py

Reusable document/invoice perspective rectification utilities.

English:
    This module detects the four corners of an invoice-like rectangular
    document and warps it to a flat, front-facing view. It is intentionally
    independent from the annotation GUI so it can be tested, improved, and
    reused in later project phases before being connected to labeling or OCR.

Persian:
    ماژول قابل استفاده مجدد برای تشخیص چهار گوشه فاکتور/سند و اصلاح
    پرسپکتیو. این فایل عمدا از ابزار لیبل‌گذاری جدا نگه داشته شده تا
    قبل از اتصال به مراحل بعدی، جداگانه تست و تقویت شود.
"""

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional
import asyncio
import math
import os

import cv2
import numpy as np


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}


@dataclass
class RectifierConfig:
    """Tunable parameters for rectangle/document detection.

    تنظیمات قابل تغییر برای تشخیص مستطیل سند.
    """

    processing_max_dim: int = 1100
    min_area_ratio: float = 0.04
    max_area_ratio: float = 0.98
    min_bbox_width_ratio: float = 0.18
    min_bbox_height_ratio: float = 0.18
    max_candidates_per_mask: int = 20
    analysis_max_dim: int = 560
    min_content_score: float = 0.18
    min_document_light_ratio: float = 0.22
    min_full_document_area_ratio: float = 0.18
    min_full_document_width_ratio: float = 0.42
    completion_edge_margin_ratio: float = 0.018
    completion_outside_padding_ratio: float = 0.045
    completion_min_clipped_sides: int = 2
    max_derived_source_candidates: int = 8
    margin_expansion_factors: tuple = field(
        default_factory=lambda: (1.24, 1.44)
    )
    background_suppression_strength: float = 0.55
    document_lift_strength: float = 35.0
    preview_rectified_max_dim: int = 1400
    min_confidence: float = 0.25
    fast_accept_confidence: float = 0.72
    edge_touch_margin_ratio: float = 0.012
    canny_sigma: float = 0.33
    grabcut_iterations: int = 1
    lsd_min_line_ratio: float = 0.12
    line_angle_tolerance_deg: float = 22.0
    debug: bool = False


@dataclass
class DetectionResult:
    """Result of document corner detection.

    نتیجه تشخیص چهارگوشه سند.
    """

    success: bool
    quad: Optional[np.ndarray] = None
    confidence: float = 0.0
    method: str = "none"
    reason: str = ""
    candidates_seen: int = 0
    metadata: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "success": self.success,
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
            "reason": self.reason,
            "candidates_seen": self.candidates_seen,
            "quad": (
                self.quad.tolist()
                if self.quad is not None
                else None
            ),
            "metadata": self.metadata,
        }


def normalize_path(path):
    return Path(path).as_posix()


def is_supported_image(path):
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def read_image_unicode(path):
    """Read images from Unicode/Persian Windows paths."""
    data = np.fromfile(path, dtype=np.uint8)

    if data.size == 0:
        return None

    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image_unicode(path, image):
    """Write images to Unicode/Persian Windows paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    success, encoded = cv2.imencode(path.suffix, image)

    if not success:
        raise ValueError(f"Could not encode image: {path}")

    encoded.tofile(str(path))


def resize_for_processing(image, max_dim):
    """Resize a processing copy and return its scale relative to original."""
    height, width = image.shape[:2]
    largest = max(height, width)

    if largest <= max_dim:
        return image.copy(), 1.0

    scale = max_dim / largest
    resized = cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


def order_quad_points(points):
    """Return points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)

    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered = np.array(
        [
            pts[np.argmin(sums)],
            pts[np.argmin(diffs)],
            pts[np.argmax(sums)],
            pts[np.argmax(diffs)]
        ],
        dtype=np.float32
    )

    unique_points = np.unique(ordered.round(decimals=2), axis=0)

    if len(unique_points) < 4 or polygon_area(ordered) <= 1:
        y_sorted = pts[np.argsort(pts[:, 1])]
        top = y_sorted[:2]
        bottom = y_sorted[2:]

        top = top[np.argsort(top[:, 0])]
        bottom = bottom[np.argsort(bottom[:, 0])]

        ordered = np.array(
            [
                top[0],
                top[1],
                bottom[1],
                bottom[0]
            ],
            dtype=np.float32
        )

    return ordered


def edge_length(p1, p2):
    return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))


def polygon_area(points):
    pts = np.asarray(points, dtype=np.float32)
    x_values = pts[:, 0]
    y_values = pts[:, 1]

    return float(
        0.5 * abs(
            np.dot(x_values, np.roll(y_values, -1))
            - np.dot(y_values, np.roll(x_values, -1))
        )
    )


def corner_angles(quad):
    """Return the four inner angles of a quadrilateral."""
    angles = []
    pts = np.asarray(quad, dtype=np.float32)

    for index in range(4):
        prev_pt = pts[(index - 1) % 4]
        current = pts[index]
        next_pt = pts[(index + 1) % 4]

        vec_a = prev_pt - current
        vec_b = next_pt - current
        denom = max(
            np.linalg.norm(vec_a) * np.linalg.norm(vec_b),
            1e-6
        )
        cos_angle = float(np.clip(np.dot(vec_a, vec_b) / denom, -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos_angle)))

    return angles


def clip_quad_to_image(quad, width, height):
    clipped = np.asarray(quad, dtype=np.float32).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, max(width - 1, 0))
    clipped[:, 1] = np.clip(clipped[:, 1], 0, max(height - 1, 0))

    return clipped


def normalize_luminance(image):
    """Normalize shadows and local contrast for low-light invoices."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]

    blur = cv2.GaussianBlur(lightness, (0, 0), sigmaX=25, sigmaY=25)
    normalized = cv2.divide(lightness, blur, scale=255)

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    return clahe.apply(normalized)


def border_lab_samples(lab, margin_ratio=0.04):
    """Sample border pixels as a rough background model."""
    height, width = lab.shape[:2]
    margin = max(5, int(min(height, width) * margin_ratio))

    return np.concatenate(
        [
            lab[:margin, :, :].reshape(-1, 3),
            lab[-margin:, :, :].reshape(-1, 3),
            lab[:, :margin, :].reshape(-1, 3),
            lab[:, -margin:, :].reshape(-1, 3),
        ],
        axis=0
    )


def suppress_border_like_background(image, config):
    """Darken border-like background and lift likely document pixels.

    English:
        This implements the ISO/exposure idea without saving or changing the
        original image. The image border is treated as a background sample;
        pixels similar to that background are darkened in a temporary gray
        image, while pixels that differ from the background or are brighter
        are lifted. This makes document contours easier to find.

    Persian:
        این همان ایده کم‌کردن نور بیرون فاکتور است، اما فقط روی یک تصویر موقت.
        رنگ/روشنایی حاشیه تصویر به‌عنوان پس‌زمینه فرض می‌شود، بخش‌های شبیه
        پس‌زمینه تیره‌تر می‌شوند و بخش‌های شبیه کاغذ برجسته‌تر می‌شوند.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    border_samples = border_lab_samples(lab)
    background_color = np.median(border_samples, axis=0)

    color_distance = np.linalg.norm(lab - background_color, axis=2)
    border_distance = np.linalg.norm(
        border_samples - background_color,
        axis=1
    )
    distance_scale = max(
        10.0,
        float(np.percentile(border_distance, 90)) + 6.0
    )
    distance_score = np.clip(
        (color_distance - distance_scale) / max(distance_scale * 3.0, 1.0),
        0.0,
        1.0
    )
    brighter_than_background = np.clip(
        (lightness - background_color[0]) / 70.0,
        0.0,
        1.0
    )
    document_likelihood = np.maximum(distance_score, brighter_than_background)
    document_likelihood = cv2.GaussianBlur(
        document_likelihood.astype(np.float32),
        (5, 5),
        0
    )
    background_similarity = np.clip(
        1.0 - (color_distance / max(distance_scale * 1.8, 1.0)),
        0.0,
        1.0
    )
    suppressed = (
        lightness
        * (1.0 - config.background_suppression_strength * background_similarity)
        + document_likelihood * config.document_lift_strength
    )
    suppressed = np.clip(suppressed, 0, 255).astype(np.uint8)
    likelihood_mask = cv2.normalize(
        document_likelihood,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX
    ).astype(np.uint8)

    return suppressed, likelihood_mask


def border_background_foreground_mask(image):
    """Segment foreground by comparing pixels to the image border color.

    This helps when the paper is colored or the lighting is uneven. Border
    pixels are treated as a rough background model; regions that differ from
    that model become document candidates.

    جداسازی تقریبی سند با مقایسه رنگ پیکسل‌ها با رنگ حاشیه تصویر.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_samples = border_lab_samples(lab)
    background_color = np.median(border_samples, axis=0)
    distance = np.linalg.norm(lab - background_color, axis=2)
    distance = cv2.GaussianBlur(distance.astype(np.float32), (5, 5), 0)

    normalized_distance = cv2.normalize(
        distance,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX
    ).astype(np.uint8)

    _, mask = cv2.threshold(
        normalized_distance,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask


def grabcut_foreground_mask(image, config):
    """Segment likely document foreground using border as background.

    این روش برای حالتی مفید است که مرز سند در edge detection کامل نیست،
    ولی سند از پس‌زمینه قابل جداسازی رنگی/نوری است.
    """
    height, width = image.shape[:2]

    if height < 20 or width < 20:
        return np.zeros((height, width), dtype=np.uint8)

    mask = np.full((height, width), cv2.GC_PR_FGD, dtype=np.uint8)
    border = max(4, int(min(height, width) * 0.04))

    mask[:border, :] = cv2.GC_BGD
    mask[-border:, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD

    inner_border = max(border * 2, int(min(height, width) * 0.08))
    mask[
        inner_border:height - inner_border,
        inner_border:width - inner_border
    ] = cv2.GC_PR_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            image,
            mask,
            None,
            bgd_model,
            fgd_model,
            config.grabcut_iterations,
            cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        return np.zeros((height, width), dtype=np.uint8)

    foreground = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    return foreground


def auto_canny(gray, sigma=0.33):
    median = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))

    if lower == upper:
        lower = 50
        upper = 150

    return cv2.Canny(gray, lower, upper)


def build_detection_masks(image, config, include_slow=False):
    """Create several masks so detection survives varied lighting/paper color."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    normalized = normalize_luminance(image)

    masks = []
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    suppressed_gray, suppressed_likelihood = suppress_border_like_background(
        image,
        config
    )
    suppressed_blur = cv2.GaussianBlur(suppressed_gray, (5, 5), 0)
    suppressed_edges = auto_canny(suppressed_blur, config.canny_sigma)
    suppressed_edges = cv2.morphologyEx(
        suppressed_edges,
        cv2.MORPH_CLOSE,
        close_kernel
    )
    suppressed_edges = cv2.dilate(
        suppressed_edges,
        close_kernel,
        iterations=1
    )
    masks.append(("background_suppressed_edges", suppressed_edges))

    _, suppressed_foreground = cv2.threshold(
        suppressed_likelihood,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    suppressed_foreground = cv2.morphologyEx(
        suppressed_foreground,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    )
    suppressed_foreground = cv2.morphologyEx(
        suppressed_foreground,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)),
        iterations=2
    )
    masks.append(("background_suppressed_foreground", suppressed_foreground))

    blur = cv2.GaussianBlur(normalized, (5, 5), 0)
    edges = auto_canny(blur, config.canny_sigma)
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel)
    edges_closed = cv2.dilate(edges_closed, close_kernel, iterations=1)
    masks.append(("luminance_edges", edges_closed))

    gray_edges = auto_canny(cv2.GaussianBlur(gray, (5, 5), 0))
    gray_edges = cv2.morphologyEx(gray_edges, cv2.MORPH_CLOSE, close_kernel)
    gray_edges = cv2.dilate(gray_edges, close_kernel, iterations=1)
    masks.append(("gray_edges", gray_edges))

    color_edges = cv2.bitwise_or(
        auto_canny(lab[:, :, 1]),
        auto_canny(lab[:, :, 2])
    )
    color_edges = cv2.morphologyEx(
        color_edges,
        cv2.MORPH_CLOSE,
        close_kernel
    )
    color_edges = cv2.dilate(color_edges, close_kernel, iterations=1)
    masks.append(("lab_color_edges", color_edges))

    foreground_mask = border_background_foreground_mask(image)
    foreground_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_CLOSE,
        foreground_kernel,
        iterations=1
    )
    masks.append(("border_color_foreground", foreground_mask))

    foreground_edges = auto_canny(foreground_mask)
    foreground_edges = cv2.dilate(
        foreground_edges,
        close_kernel,
        iterations=1
    )
    masks.append(("border_color_edges", foreground_edges))

    gradient = cv2.morphologyEx(
        normalized,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )
    _, gradient_mask = cv2.threshold(
        gradient,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    gradient_mask = cv2.morphologyEx(
        gradient_mask,
        cv2.MORPH_CLOSE,
        close_kernel
    )
    masks.append(("morph_gradient", gradient_mask))

    min_side = min(normalized.shape[:2])
    max_valid_block = max(3, min_side if min_side % 2 == 1 else min_side - 1)
    block_size = max(15, min(71, (min_side // 12) | 1))
    block_size = min(block_size, max_valid_block)
    block_size = max(3, block_size if block_size % 2 == 1 else block_size - 1)

    adaptive = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        7
    )
    adaptive_edges = auto_canny(adaptive)
    adaptive_edges = cv2.morphologyEx(
        adaptive_edges,
        cv2.MORPH_CLOSE,
        close_kernel
    )
    masks.append(("adaptive_threshold_edges", adaptive_edges))

    _, otsu = cv2.threshold(
        normalized,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    otsu_edges = auto_canny(otsu)
    otsu_edges = cv2.dilate(otsu_edges, close_kernel, iterations=1)
    masks.append(("otsu_edges", otsu_edges))

    inverted_edges = auto_canny(255 - normalized)
    inverted_edges = cv2.morphologyEx(
        inverted_edges,
        cv2.MORPH_CLOSE,
        close_kernel
    )
    masks.append(("inverted_luminance_edges", inverted_edges))

    if include_slow:
        grabcut_mask = grabcut_foreground_mask(image, config)
        masks.append(("grabcut_foreground", grabcut_mask))
        grabcut_edges = auto_canny(grabcut_mask)
        grabcut_edges = cv2.dilate(grabcut_edges, close_kernel, iterations=1)
        masks.append(("grabcut_edges", grabcut_edges))

    return masks


def nearest_hull_points_to_image_corners(contour, image_shape):
    """Return hull points nearest to the four image corners."""
    height, width = image_shape[:2]
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)

    if len(hull) < 4:
        return None

    image_corners = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ],
        dtype=np.float32
    )
    selected = []

    for corner in image_corners:
        distances = np.linalg.norm(hull - corner, axis=1)
        selected.append(hull[int(np.argmin(distances))])

    selected = np.array(selected, dtype=np.float32)

    if len(np.unique(selected.round(decimals=2), axis=0)) < 4:
        return None

    return selected


def expanded_bbox_quad(contour, image_shape, expand_ratio=0.015):
    """Return a slightly expanded axis-aligned candidate around a contour."""
    height, width = image_shape[:2]
    x_value, y_value, box_width, box_height = cv2.boundingRect(contour)
    expand_x = int(round(width * expand_ratio))
    expand_y = int(round(height * expand_ratio))

    x1 = max(0, x_value - expand_x)
    y1 = max(0, y_value - expand_y)
    x2 = min(width - 1, x_value + box_width - 1 + expand_x)
    y2 = min(height - 1, y_value + box_height - 1 + expand_y)

    if x2 <= x1 or y2 <= y1:
        return None

    return np.array(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ],
        dtype=np.float32
    )


def approx_contour_variants(contour, image_shape):
    variants = []
    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        return variants

    for epsilon_ratio in (0.008, 0.012, 0.018, 0.025, 0.035, 0.05, 0.075):
        approx = cv2.approxPolyDP(
            contour,
            epsilon_ratio * perimeter,
            True
        )

        if len(approx) == 4:
            variants.append(("contour_approx", approx.reshape(4, 2)))

    hull = cv2.convexHull(contour)
    hull_points = hull.reshape(-1, 2)
    hull_perimeter = cv2.arcLength(hull, True)

    if hull_perimeter > 0:
        for epsilon_ratio in (0.012, 0.02, 0.035, 0.055, 0.08):
            approx = cv2.approxPolyDP(
                hull,
                epsilon_ratio * hull_perimeter,
                True
            )

            if len(approx) == 4:
                variants.append(("hull_approx", approx.reshape(4, 2)))

    if len(hull_points) >= 4:
        sums = hull_points.sum(axis=1)
        diffs = np.diff(hull_points, axis=1).reshape(-1)
        extreme_quad = np.array(
            [
                hull_points[np.argmin(sums)],
                hull_points[np.argmin(diffs)],
                hull_points[np.argmax(sums)],
                hull_points[np.argmax(diffs)]
            ],
            dtype=np.float32
        )
        if len(np.unique(extreme_quad.round(decimals=2), axis=0)) == 4:
            variants.append(("hull_extreme_points", extreme_quad))

    nearest_quad = nearest_hull_points_to_image_corners(contour, image_shape)

    if nearest_quad is not None:
        variants.append(("hull_nearest_image_corners", nearest_quad))

    if len(contour) >= 5:
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        variants.append(("min_area_rect", box))

    bbox_quad = expanded_bbox_quad(contour, image_shape)

    if bbox_quad is not None:
        variants.append(("axis_aligned_bbox", bbox_quad))

    return variants


def quad_bbox_ratios(quad, width, height):
    x_values = quad[:, 0]
    y_values = quad[:, 1]

    bbox_width = float(np.max(x_values) - np.min(x_values))
    bbox_height = float(np.max(y_values) - np.min(y_values))

    return (
        bbox_width / max(width, 1),
        bbox_height / max(height, 1)
    )


def quad_edge_touch_count(quad, width, height, margin_ratio):
    """Count points that lie on or very near the image border."""
    margin = max(2.0, min(width, height) * margin_ratio)
    count = 0

    for x_value, y_value in np.asarray(quad, dtype=np.float32):
        touches = (
            x_value <= margin
            or y_value <= margin
            or x_value >= (width - 1 - margin)
            or y_value >= (height - 1 - margin)
        )

        if touches:
            count += 1

    return count


def clamp01(value):
    return float(np.clip(value, 0.0, 1.0))


def ratio_window_score(value, min_ok, min_good, max_good, max_ok):
    """Score a ratio inside a preferred range.

    English:
        Used for content checks where "too little" and "too much" are both
        suspicious, for example text/edge density inside a document.

    Persian:
        برای معیارهایی مثل تراکم متن یا لبه استفاده می‌شود؛ مقدار خیلی کم یا
        خیلی زیاد هر دو می‌توانند نشانه تشخیص اشتباه باشند.
    """
    value = float(value)

    if value <= min_ok or value >= max_ok:
        return 0.0

    if min_good <= value <= max_good:
        return 1.0

    if value < min_good:
        return clamp01((value - min_ok) / max(min_good - min_ok, 1e-6))

    return clamp01((max_ok - value) / max(max_ok - max_good, 1e-6))


def analysis_output_size_from_quad(quad, max_dim):
    top_left, top_right, bottom_right, bottom_left = quad
    width = max(
        edge_length(top_left, top_right),
        edge_length(bottom_left, bottom_right)
    )
    height = max(
        edge_length(top_left, bottom_left),
        edge_length(top_right, bottom_right)
    )

    if width < 20 or height < 20:
        return None

    scale = min(1.0, float(max_dim) / max(width, height, 1.0))
    output_width = max(32, int(round(width * scale)))
    output_height = max(32, int(round(height * scale)))

    return output_width, output_height


def warp_quad_for_content_analysis(image, quad, config):
    """Warp only a small in-memory copy for fast content scoring.

    English:
        This does not save anything. It only creates a temporary normalized
        view so the detector can inspect invoice-like content.

    Persian:
        این خروجی ذخیره نمی‌شود؛ فقط یک نسخه کوچک موقت ساخته می‌شود تا محتوای
        داخل کاندید بررسی شود.
    """
    ordered = order_quad_points(quad)
    output_size = analysis_output_size_from_quad(
        ordered,
        config.analysis_max_dim
    )

    if output_size is None:
        return None

    output_width, output_height = output_size
    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1]
        ],
        dtype=np.float32
    )
    transform = cv2.getPerspectiveTransform(
        ordered.astype(np.float32),
        destination
    )

    return cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )


def inner_region(array, margin_ratio=0.035):
    height, width = array.shape[:2]
    margin_x = int(round(width * margin_ratio))
    margin_y = int(round(height * margin_ratio))

    if margin_x <= 0 or margin_y <= 0:
        return array

    if width <= (2 * margin_x + 5) or height <= (2 * margin_y + 5):
        return array

    return array[margin_y:height - margin_y, margin_x:width - margin_x]


def border_ring_region(array, margin_ratio=0.08):
    height, width = array.shape[:2]
    margin_x = max(1, int(round(width * margin_ratio)))
    margin_y = max(1, int(round(height * margin_ratio)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:margin_y, :] = True
    mask[-margin_y:, :] = True
    mask[:, :margin_x] = True
    mask[:, -margin_x:] = True

    if array.ndim == 2:
        return array[mask]

    return array[mask, :]


def count_long_line_components(mask, min_width=1, min_height=1, min_area=12):
    if mask is None or mask.size == 0:
        return 0

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )
    count = 0

    for index in range(1, component_count):
        width = stats[index, cv2.CC_STAT_WIDTH]
        height = stats[index, cv2.CC_STAT_HEIGHT]
        area = stats[index, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        if width >= min_width or height >= min_height:
            count += 1

    return count


def count_mask_components(mask, min_area=4):
    if mask is None or mask.size == 0:
        return 0

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )
    count = 0

    for index in range(1, component_count):
        area = stats[index, cv2.CC_STAT_AREA]

        if area >= min_area:
            count += 1

    return count


def largest_component_area_ratio(mask):
    if mask is None or mask.size == 0:
        return 0.0

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    if component_count <= 1:
        return 0.0

    largest_area = max(
        int(stats[index, cv2.CC_STAT_AREA])
        for index in range(1, component_count)
    )

    return float(largest_area) / max(mask.size, 1)


def count_text_like_components(mask):
    """Count compact ink components that look more like text than borders."""
    if mask is None or mask.size == 0:
        return 0

    height, width = mask.shape[:2]
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )
    count = 0
    max_area = max(60, int(mask.size * 0.012))

    for index in range(1, component_count):
        item_width = stats[index, cv2.CC_STAT_WIDTH]
        item_height = stats[index, cv2.CC_STAT_HEIGHT]
        area = stats[index, cv2.CC_STAT_AREA]

        if area < 4 or area > max_area:
            continue

        if item_width > width * 0.35 or item_height > height * 0.20:
            continue

        aspect_ratio = max(item_width, item_height) / max(
            min(item_width, item_height),
            1
        )

        if aspect_ratio > 12:
            continue

        count += 1

    return count


def invoice_content_features(image, quad, config):
    """Measure whether a candidate contains invoice-like visual evidence.

    English:
        Geometry alone can mistake the image frame or carpet/background for a
        document. This function checks the warped candidate for bright paper,
        dark text/ink, and long horizontal/vertical table lines.

    Persian:
        فقط هندسه کافی نیست. این بخش داخل کاندید را بررسی می‌کند: روشن بودن
        کاغذ، وجود متن/خط تیره، و وجود خطوط افقی/عمودی شبیه جدول فاکتور.
    """
    warped = warp_quad_for_content_analysis(image, quad, config)

    if warped is None:
        return {
            "content_score": 0.0,
            "paper_score": 0.0,
            "ink_score": 0.0,
            "table_score": 0.0,
            "edge_score": 0.0,
            "invoice_evidence_score": 0.0,
            "light_ratio": 0.0,
            "whiteish_ratio": 0.0,
            "dark_ratio": 0.0,
            "ink_ratio": 0.0,
            "edge_ratio": 0.0,
            "table_line_ratio": 0.0,
            "horizontal_line_count": 0,
            "vertical_line_count": 0,
            "table_intersection_count": 0,
            "text_component_count": 0,
            "text_component_score": 0.0,
            "blue_stamp_ratio": 0.0,
            "largest_blue_component_ratio": 0.0,
            "stamp_dominance_score": 0.0,
            "colored_form_score": 0.0,
            "content_extent_score": 0.0,
            "dark_border_ratio": 0.0,
            "analysis_width": 0,
            "analysis_height": 0,
            "mostly_blank": True,
        }

    height, width = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    gray_inner = inner_region(gray)
    hsv_inner = inner_region(hsv)
    gray_ring = border_ring_region(gray)
    hsv_ring = border_ring_region(hsv)

    light_ratio = float(np.mean(gray_inner >= 165))
    very_light_ratio = float(np.mean(gray_inner >= 205))
    whiteish_ratio = float(np.mean(
        (hsv_inner[:, :, 1] <= 85) & (hsv_inner[:, :, 2] >= 145)
    ))
    blue_mask_inner = (
        (hsv_inner[:, :, 0] >= 85)
        & (hsv_inner[:, :, 0] <= 140)
        & (hsv_inner[:, :, 1] >= 45)
        & (hsv_inner[:, :, 2] >= 70)
    ).astype(np.uint8) * 255
    blue_mask_ring = (
        (hsv_ring[:, 0] >= 85)
        & (hsv_ring[:, 0] <= 140)
        & (hsv_ring[:, 1] >= 45)
        & (hsv_ring[:, 2] >= 70)
    )
    colored_mask_ring = (
        (hsv_ring[:, 1] >= 38)
        & (hsv_ring[:, 2] >= 75)
    )
    blue_ratio = float(np.count_nonzero(blue_mask_inner)) / max(
        blue_mask_inner.size,
        1
    )
    blue_border_ratio = float(np.mean(blue_mask_ring))
    colored_border_ratio = float(np.mean(colored_mask_ring))
    dark_border_ratio = float(np.mean(gray_ring <= 58))
    colored_form_score = clamp01(
        max(
            blue_border_ratio / 0.24,
            colored_border_ratio / 0.36
        )
    )
    largest_blue_component = largest_component_area_ratio(blue_mask_inner)
    stamp_dominance_score = clamp01(
        max(
            (blue_ratio - 0.025) / 0.12,
            (largest_blue_component - 0.015) / 0.10
        )
    )
    stamp_dominance_score *= (1.0 - 0.70 * colored_form_score)
    dark_ratio = float(np.mean(gray_inner <= 120))
    mean_value = float(np.mean(gray_inner)) / 255.0
    contrast_value = float(np.std(gray_inner)) / 90.0

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink_mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    ink_mask = cv2.morphologyEx(
        ink_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    )
    ink_ratio = float(np.count_nonzero(inner_region(ink_mask))) / max(
        gray_inner.size,
        1
    )

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(18, width // 9), 1)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(18, height // 9))
    )
    horizontal_lines = cv2.morphologyEx(
        ink_mask,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )
    vertical_lines = cv2.morphologyEx(
        ink_mask,
        cv2.MORPH_OPEN,
        vertical_kernel
    )
    horizontal_inner = inner_region(horizontal_lines, margin_ratio=0.08)
    vertical_inner = inner_region(vertical_lines, margin_ratio=0.08)
    inner_height, inner_width = horizontal_inner.shape[:2]
    table_lines_inner = cv2.bitwise_or(horizontal_inner, vertical_inner)
    table_line_ratio = float(np.count_nonzero(table_lines_inner)) / max(
        inner_width * inner_height,
        1
    )
    horizontal_count = count_long_line_components(
        horizontal_inner,
        min_width=max(24, int(inner_width * 0.16)),
        min_height=1,
        min_area=16
    )
    vertical_count = count_long_line_components(
        vertical_inner,
        min_width=1,
        min_height=max(24, int(inner_height * 0.12)),
        min_area=16
    )
    intersection_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )
    table_intersections = cv2.bitwise_and(
        cv2.dilate(horizontal_inner, intersection_kernel, iterations=1),
        cv2.dilate(vertical_inner, intersection_kernel, iterations=1)
    )
    intersection_count = count_mask_components(
        table_intersections,
        min_area=6
    )
    ink_inner_for_text = inner_region(ink_mask, margin_ratio=0.08)
    table_lines_for_text = cv2.dilate(
        table_lines_inner,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1
    )
    text_mask = cv2.bitwise_and(
        ink_inner_for_text,
        cv2.bitwise_not(table_lines_for_text)
    )
    text_component_count = count_text_like_components(text_mask)
    content_presence_mask = cv2.bitwise_or(
        cv2.bitwise_or(table_lines_inner, text_mask),
        inner_region(ink_mask, margin_ratio=0.08)
    )
    content_y, content_x = np.where(content_presence_mask > 0)

    if len(content_x) >= 10:
        content_bbox_area = (
            (float(np.max(content_x) - np.min(content_x) + 1))
            * (float(np.max(content_y) - np.min(content_y) + 1))
        )
        content_extent_ratio = content_bbox_area / max(
            content_presence_mask.size,
            1
        )
    else:
        content_extent_ratio = 0.0
    content_extent_score = ratio_window_score(
        content_extent_ratio,
        0.05,
        0.24,
        0.96,
        1.01
    )

    edges = auto_canny(blurred)
    edge_ratio = float(np.count_nonzero(inner_region(edges))) / max(
        gray_inner.size,
        1
    )

    paper_score = max(
        ratio_window_score(light_ratio, 0.12, 0.42, 0.98, 1.01),
        ratio_window_score(whiteish_ratio, 0.08, 0.32, 0.98, 1.01),
        ratio_window_score(mean_value, 0.38, 0.58, 0.96, 1.01)
    )
    ink_score = max(
        ratio_window_score(ink_ratio, 0.0015, 0.012, 0.23, 0.48),
        ratio_window_score(dark_ratio, 0.002, 0.012, 0.28, 0.55)
    )
    table_ratio_score = clamp01(table_line_ratio / 0.014)
    table_count_score = clamp01((horizontal_count + vertical_count) / 5.0)
    table_intersection_score = clamp01((intersection_count - 4) / 10.0)
    table_score = clamp01(
        (0.42 * table_ratio_score)
        + (0.33 * table_count_score)
        + (0.25 * table_intersection_score)
    )

    if intersection_count <= 4 and (horizontal_count + vertical_count) <= 4:
        table_score *= 0.25
    elif intersection_count <= 2:
        table_score *= 0.55

    text_component_score = clamp01(text_component_count / 35.0)
    edge_score = ratio_window_score(edge_ratio, 0.003, 0.016, 0.20, 0.38)
    contrast_score = clamp01(contrast_value)
    content_score = clamp01(
        (0.30 * paper_score)
        + (0.16 * ink_score)
        + (0.24 * table_score)
        + (0.18 * text_component_score)
        + (0.06 * edge_score)
        + (0.04 * content_extent_score)
        + (0.02 * contrast_score)
    )
    invoice_evidence_score = max(
        table_score,
        text_component_score
    )
    mostly_blank = (
        very_light_ratio > 0.82
        and ink_ratio < 0.006
        and table_score < 0.10
    )

    if invoice_evidence_score < 0.20:
        content_score *= 0.30
    elif invoice_evidence_score < 0.40:
        content_score *= 0.70

    if stamp_dominance_score > 0.45 and table_score < 0.30:
        content_score *= 0.55
    elif stamp_dominance_score > 0.25 and text_component_count < 80:
        content_score *= 0.75

    if dark_border_ratio > 0.48 and content_extent_score < 0.48:
        content_score *= 0.62
    elif dark_border_ratio > 0.35 and content_extent_score < 0.28:
        content_score *= 0.78

    if colored_form_score > 0.55 and invoice_evidence_score > 0.45:
        content_score = clamp01(content_score + 0.05)

    if mostly_blank:
        content_score *= 0.45

    return {
        "content_score": round(float(content_score), 4),
        "invoice_evidence_score": round(float(invoice_evidence_score), 4),
        "paper_score": round(float(paper_score), 4),
        "ink_score": round(float(ink_score), 4),
        "table_score": round(float(table_score), 4),
        "edge_score": round(float(edge_score), 4),
        "light_ratio": round(float(light_ratio), 4),
        "whiteish_ratio": round(float(whiteish_ratio), 4),
        "dark_ratio": round(float(dark_ratio), 4),
        "ink_ratio": round(float(ink_ratio), 4),
        "edge_ratio": round(float(edge_ratio), 4),
        "table_line_ratio": round(float(table_line_ratio), 4),
        "horizontal_line_count": int(horizontal_count),
        "vertical_line_count": int(vertical_count),
        "table_intersection_count": int(intersection_count),
        "text_component_count": int(text_component_count),
        "text_component_score": round(float(text_component_score), 4),
        "blue_stamp_ratio": round(float(blue_ratio), 4),
        "largest_blue_component_ratio": round(float(largest_blue_component), 4),
        "stamp_dominance_score": round(float(stamp_dominance_score), 4),
        "colored_form_score": round(float(colored_form_score), 4),
        "content_extent_score": round(float(content_extent_score), 4),
        "dark_border_ratio": round(float(dark_border_ratio), 4),
        "analysis_width": int(width),
        "analysis_height": int(height),
        "mostly_blank": bool(mostly_blank),
    }


def score_quad(quad, image, method, config):
    """Score a quadrilateral as a likely invoice/document rectangle."""
    height, width = image.shape[:2]
    ordered_source = order_quad_points(quad)
    ordered = clip_quad_to_image(ordered_source, width, height)
    outside_points = (
        (ordered_source[:, 0] < 0)
        | (ordered_source[:, 1] < 0)
        | (ordered_source[:, 0] > width - 1)
        | (ordered_source[:, 1] > height - 1)
    )
    source_outside_count = int(np.count_nonzero(outside_points))

    area_ratio = polygon_area(ordered) / max(width * height, 1)
    bbox_width_ratio, bbox_height_ratio = quad_bbox_ratios(
        ordered,
        width,
        height
    )
    edge_touch_count = quad_edge_touch_count(
        ordered,
        width,
        height,
        config.edge_touch_margin_ratio
    )

    if area_ratio <= 0:
        return None

    if area_ratio < config.min_area_ratio:
        return None

    if area_ratio > config.max_area_ratio:
        return None

    if bbox_width_ratio < config.min_bbox_width_ratio:
        return None

    if bbox_height_ratio < config.min_bbox_height_ratio:
        return None

    contour_for_convexity = ordered_source.astype(np.float32).reshape((-1, 1, 2))

    if not cv2.isContourConvex(contour_for_convexity):
        return None

    top = edge_length(ordered_source[0], ordered_source[1])
    right = edge_length(ordered_source[1], ordered_source[2])
    bottom = edge_length(ordered_source[2], ordered_source[3])
    left = edge_length(ordered_source[3], ordered_source[0])
    min_edge = min(top, right, bottom, left)

    if min_edge < 20:
        return None

    angles = corner_angles(ordered_source)
    min_angle = min(angles)
    max_angle = max(angles)

    if min_angle < 20 or max_angle > 160:
        return None

    # A perspective projection of a rectangle does not necessarily have
    # 90-degree corners in the source image. Prefer reasonable convex
    # quadrilaterals without rejecting strong but valid perspective.
    acute_score = min(1.0, max(0.0, (min_angle - 20.0) / 50.0))
    obtuse_score = min(1.0, max(0.0, (160.0 - max_angle) / 50.0))
    angle_score = min(acute_score, obtuse_score)

    opposite_balance = min(
        min(top, bottom) / max(top, bottom, 1e-6),
        min(left, right) / max(left, right, 1e-6)
    )
    fill_score = min(area_ratio / 0.45, 1.0)
    bbox_score = min(
        bbox_width_ratio / 0.55,
        bbox_height_ratio / 0.55,
        1.0
    )
    source_aspect_ratio = max(
        bbox_width_ratio / max(bbox_height_ratio, 1e-6),
        bbox_height_ratio / max(bbox_width_ratio, 1e-6)
    )
    inner_slice_candidate = (
        area_ratio < config.min_full_document_area_ratio
        or (
            bbox_width_ratio < config.min_full_document_width_ratio
            and bbox_height_ratio > 0.48
        )
        or source_aspect_ratio > 3.4
    )

    geometry_score = (
        0.35 * fill_score
        + 0.25 * bbox_score
        + 0.20 * angle_score
        + 0.15 * opposite_balance
    )
    content = invoice_content_features(image, ordered, config)
    method_bonus = {
        "contour_approx": 0.10,
        "hull_approx": 0.07,
        "hull_extreme_points": 0.05,
        "hull_nearest_image_corners": 0.03,
        "min_area_rect": 0.00,
        "axis_aligned_bbox": -0.03,
        "hough_lines": 0.04,
        "hough_standard": 0.05,
        "lsd_dominant_lines": 0.07,
        "content_layout_bbox": 0.02,
        "clipped_side_completion": 0.06,
        "margin_expanded_document": 0.055,
    }.get(method, 0.0)

    confidence = (
        0.52 * geometry_score
        + 0.43 * content["content_score"]
        + method_bonus
    )
    image_frame_candidate = (
        bbox_width_ratio > 0.985
        and bbox_height_ratio > 0.985
        and edge_touch_count >= 3
    )

    if content["content_score"] < config.min_content_score:
        confidence *= 0.55

    if (
            content["light_ratio"] < config.min_document_light_ratio
            and content["table_score"] < 0.20
    ):
        confidence *= 0.60

    if content["mostly_blank"]:
        confidence *= 0.65

    if content.get("stamp_dominance_score", 0.0) > 0.35:
        confidence *= 0.72

    if (
            content.get("colored_form_score", 0.0) > 0.55
            and content.get("invoice_evidence_score", 0.0) > 0.55
            and area_ratio >= config.min_full_document_area_ratio
    ):
        confidence += 0.045

    recoverable_edge_touch = (
        edge_touch_count >= 2
        and area_ratio >= config.min_full_document_area_ratio
        and bbox_width_ratio >= 0.35
        and bbox_height_ratio >= 0.45
        and content.get("invoice_evidence_score", 0.0) >= 0.55
    )

    if edge_touch_count >= 2 and area_ratio < 0.90:
        confidence *= 0.62 if recoverable_edge_touch else 0.35
    elif edge_touch_count == 1 and area_ratio < 0.70:
        confidence *= 0.75

    # Inner invoice tables often have excellent content evidence, but they are
    # not the whole document. Keep them as fallbacks, not as top detections.
    if area_ratio < 0.10:
        confidence *= 0.45
    elif area_ratio < config.min_full_document_area_ratio:
        confidence *= 0.70

    if inner_slice_candidate:
        if content.get("invoice_evidence_score", 0.0) >= 0.85:
            confidence *= 0.52
        else:
            confidence *= 0.40

    if (
            content.get("content_extent_score", 0.0) < 0.24
            and area_ratio > 0.42
    ):
        confidence *= 0.68

    if image_frame_candidate:
        if (
                content["content_score"] >= 0.58
                and content["table_score"] >= 0.18
        ):
            confidence *= 0.65
        else:
            confidence *= 0.20

    confidence = float(np.clip(confidence, 0.0, 1.0))

    return {
        "quad": ordered_source,
        "visible_quad": ordered,
        "confidence": confidence,
        "area_ratio": round(float(area_ratio), 4),
        "bbox_width_ratio": round(float(bbox_width_ratio), 4),
        "bbox_height_ratio": round(float(bbox_height_ratio), 4),
        "geometry_score": round(float(geometry_score), 4),
        "source_aspect_ratio": round(float(source_aspect_ratio), 4),
        "inner_slice_candidate": bool(inner_slice_candidate),
        "recoverable_edge_touch": bool(recoverable_edge_touch),
        "opposite_balance": round(float(opposite_balance), 4),
        "min_angle": round(float(min_angle), 2),
        "max_angle": round(float(max_angle), 2),
        "edge_touch_count": int(edge_touch_count),
        "source_outside_count": source_outside_count,
        "image_frame_candidate": bool(image_frame_candidate),
        "method": method,
        **content,
    }


def contour_candidates_from_mask(mask, image, mask_name, config):
    image_shape = image.shape
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    candidates = []

    for contour in contours[:config.max_candidates_per_mask]:
        for method, quad in approx_contour_variants(contour, image_shape):
            scored = score_quad(quad, image, method, config)

            if scored is None:
                continue

            scored["mask"] = mask_name
            candidates.append(scored)

    return candidates


def line_from_segment(x1, y1, x2, y2):
    a = float(y1 - y2)
    b = float(x2 - x1)
    c = float((x1 * y2) - (x2 * y1))
    norm = max(math.hypot(a, b), 1e-6)

    return a / norm, b / norm, c / norm


def intersect_lines(line_a, line_b):
    a1, b1, c1 = line_a
    a2, b2, c2 = line_b
    denominator = (a1 * b2) - (a2 * b1)

    if abs(denominator) < 1e-6:
        return None

    x_value = ((b1 * c2) - (b2 * c1)) / denominator
    y_value = ((c1 * a2) - (c2 * a1)) / denominator

    return np.array([x_value, y_value], dtype=np.float32)


def shifted_side_line(point_a, point_b, shift):
    point_a = np.asarray(point_a, dtype=np.float32) + shift
    point_b = np.asarray(point_b, dtype=np.float32) + shift

    return line_from_segment(
        point_a[0],
        point_a[1],
        point_b[0],
        point_b[1]
    )


def completed_quad_from_clipped_sides(scored, image_shape, config):
    """Extend clipped document sides outside the image and intersect them.

    English:
        When an invoice corner is outside the camera frame, the visible polygon
        should not collapse to an inner table. We extend only sides touching
        the image border and let warpPerspective fill the missing area black.

    Persian:
        وقتی گوشه فاکتور داخل عکس نیست، ضلع‌های چسبیده به لبه تصویر کمی بیرون
        عکس ادامه داده می‌شوند و محل برخوردشان گوشه تخمینی فاکتور می‌شود.
    """
    height, width = image_shape[:2]
    visible_quad = np.asarray(
        scored.get("visible_quad", scored["quad"]),
        dtype=np.float32
    )
    visible_quad = order_quad_points(visible_quad)

    if scored.get("edge_touch_count", 0) <= 0:
        return None

    if scored.get("inner_slice_candidate", False):
        return None

    margin = max(2.0, min(width, height) * config.completion_edge_margin_ratio)
    pad_x = max(8.0, width * config.completion_outside_padding_ratio)
    pad_y = max(8.0, height * config.completion_outside_padding_ratio)

    left_clipped = min(visible_quad[0, 0], visible_quad[3, 0]) <= margin
    right_clipped = max(visible_quad[1, 0], visible_quad[2, 0]) >= (
        width - 1 - margin
    )
    top_clipped = min(visible_quad[0, 1], visible_quad[1, 1]) <= margin
    bottom_clipped = max(visible_quad[2, 1], visible_quad[3, 1]) >= (
        height - 1 - margin
    )
    clipped_side_count = sum(
        int(value)
        for value in (
            left_clipped,
            right_clipped,
            top_clipped,
            bottom_clipped
        )
    )

    if not (left_clipped or right_clipped or top_clipped or bottom_clipped):
        return None

    adjacent_clipped = (
        (top_clipped and left_clipped)
        or (top_clipped and right_clipped)
        or (bottom_clipped and left_clipped)
        or (bottom_clipped and right_clipped)
    )

    if clipped_side_count == 4:
        return None

    if clipped_side_count < config.completion_min_clipped_sides:
        return None

    if not adjacent_clipped:
        return None

    zero_shift = np.array([0.0, 0.0], dtype=np.float32)
    top_shift = np.array(
        [0.0, -pad_y if top_clipped else 0.0],
        dtype=np.float32
    )
    right_shift = np.array(
        [pad_x if right_clipped else 0.0, 0.0],
        dtype=np.float32
    )
    bottom_shift = np.array(
        [0.0, pad_y if bottom_clipped else 0.0],
        dtype=np.float32
    )
    left_shift = np.array(
        [-pad_x if left_clipped else 0.0, 0.0],
        dtype=np.float32
    )

    if np.allclose(top_shift, zero_shift):
        top_line = shifted_side_line(visible_quad[0], visible_quad[1], zero_shift)
    else:
        top_line = shifted_side_line(visible_quad[0], visible_quad[1], top_shift)

    if np.allclose(right_shift, zero_shift):
        right_line = shifted_side_line(visible_quad[1], visible_quad[2], zero_shift)
    else:
        right_line = shifted_side_line(visible_quad[1], visible_quad[2], right_shift)

    if np.allclose(bottom_shift, zero_shift):
        bottom_line = shifted_side_line(visible_quad[3], visible_quad[2], zero_shift)
    else:
        bottom_line = shifted_side_line(visible_quad[3], visible_quad[2], bottom_shift)

    if np.allclose(left_shift, zero_shift):
        left_line = shifted_side_line(visible_quad[0], visible_quad[3], zero_shift)
    else:
        left_line = shifted_side_line(visible_quad[0], visible_quad[3], left_shift)

    top_left = intersect_lines(top_line, left_line)
    top_right = intersect_lines(top_line, right_line)
    bottom_right = intersect_lines(bottom_line, right_line)
    bottom_left = intersect_lines(bottom_line, left_line)
    points = [top_left, top_right, bottom_right, bottom_left]

    if any(point is None for point in points):
        return None

    completed = np.array(points, dtype=np.float32)

    if len(np.unique(completed.round(decimals=2), axis=0)) < 4:
        return None

    visible_area = polygon_area(visible_quad)
    completed_visible_area = polygon_area(
        clip_quad_to_image(completed, width, height)
    )

    if completed_visible_area < visible_area * 0.96:
        return None

    return completed


def completion_candidates_from_scored(candidates, image, config):
    completion_candidates = []
    source_candidates = sorted(
        candidates,
        key=lambda item: item.get("confidence", 0.0),
        reverse=True
    )[:config.max_derived_source_candidates]

    for candidate in source_candidates:
        completed_quad = completed_quad_from_clipped_sides(
            candidate,
            image.shape,
            config
        )

        if completed_quad is None:
            continue

        scored = score_quad(
            completed_quad,
            image,
            "clipped_side_completion",
            config
        )

        if scored is None:
            continue

        if scored.get("source_outside_count", 0) >= 4:
            continue

        source_mask = candidate.get("mask", "unknown")
        scored["mask"] = f"{source_mask}_completion"
        scored["completed_from"] = candidate.get("method")
        scored["completed_from_mask"] = source_mask
        completion_candidates.append(scored)

    return completion_candidates


def expand_quad_about_center(quad, factor):
    ordered = order_quad_points(quad)
    center = np.mean(ordered, axis=0)

    return (center + ((ordered - center) * float(factor))).astype(np.float32)


def margin_expansion_candidates_from_scored(candidates, image, config):
    expanded_candidates = []
    source_candidates = sorted(
        candidates,
        key=lambda item: item.get("confidence", 0.0),
        reverse=True
    )[:config.max_derived_source_candidates]

    for candidate in source_candidates:
        if candidate.get("image_frame_candidate", False):
            continue

        if candidate.get("area_ratio", 0.0) >= 0.78:
            continue

        if (
                candidate.get("confidence", 0.0) >= config.fast_accept_confidence
                and candidate.get("area_ratio", 0.0) >= 0.35
                and not candidate.get("inner_slice_candidate", False)
        ):
            continue

        if candidate.get("source_outside_count", 0) > 0:
            continue

        strong_internal_evidence = (
            candidate.get("invoice_evidence_score", 0.0) >= 0.65
            and candidate.get("content_score", 0.0) >= 0.42
        )
        likely_inner_document = (
            candidate.get("inner_slice_candidate", False)
            or candidate.get("area_ratio", 0.0) < 0.36
            or candidate.get("content_extent_score", 1.0) < 0.34
        )

        if not (strong_internal_evidence and likely_inner_document):
            continue

        for factor in config.margin_expansion_factors:
            expanded_quad = expand_quad_about_center(
                candidate.get("visible_quad", candidate["quad"]),
                factor
            )
            scored = score_quad(
                expanded_quad,
                image,
                "margin_expanded_document",
                config
            )

            if scored is None:
                continue

            if scored["area_ratio"] <= candidate.get("area_ratio", 0.0) * 1.08:
                continue

            source_mask = candidate.get("mask", "unknown")
            scored["mask"] = f"{source_mask}_expanded"
            scored["expanded_from"] = candidate.get("method")
            scored["expanded_from_mask"] = source_mask
            scored["expansion_factor"] = float(factor)
            expanded_candidates.append(scored)

    return expanded_candidates


def hough_candidate_from_edges(mask, image, config):
    """Build a rectangle candidate from dominant border-like line segments."""
    height, width = image.shape[:2]

    lines = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=max(20, int(min(width, height) * 0.20)),
        maxLineGap=30
    )

    if lines is None:
        return None

    horizontal = []
    vertical = []

    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = [float(value) for value in line]
        length = math.hypot(x2 - x1, y2 - y1)

        if length < min(width, height) * 0.15:
            continue

        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        midpoint_x = (x1 + x2) / 2.0
        midpoint_y = (y1 + y2) / 2.0
        item = {
            "line": line_from_segment(x1, y1, x2, y2),
            "length": length,
            "midpoint_x": midpoint_x,
            "midpoint_y": midpoint_y,
        }

        if angle <= 35 or angle >= 145:
            horizontal.append(item)
        elif 55 <= angle <= 125:
            vertical.append(item)

    if len(horizontal) < 2 or len(vertical) < 2:
        return None

    horizontal = sorted(horizontal, key=lambda item: item["midpoint_y"])
    vertical = sorted(vertical, key=lambda item: item["midpoint_x"])

    top_line = horizontal[0]["line"]
    bottom_line = horizontal[-1]["line"]
    left_line = vertical[0]["line"]
    right_line = vertical[-1]["line"]

    top_left = intersect_lines(top_line, left_line)
    top_right = intersect_lines(top_line, right_line)
    bottom_right = intersect_lines(bottom_line, right_line)
    bottom_left = intersect_lines(bottom_line, left_line)

    points = [top_left, top_right, bottom_right, bottom_left]

    if any(point is None for point in points):
        return None

    quad = np.array(points, dtype=np.float32)
    quad = clip_quad_to_image(quad, width, height)

    return score_quad(quad, image, "hough_lines", config)


def hough_standard_candidate_from_edges(mask, image, config):
    """Build a candidate from dominant Hough border lines.

    Unlike the segment-based method above, this method can handle a document
    rotated in the image because it clusters Hough lines by their normal angle.
    """
    height, width = image.shape[:2]
    lines = cv2.HoughLines(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=max(90, int(min(width, height) * 0.10))
    )

    if lines is None or len(lines) < 4:
        return None

    raw_lines = []

    for rho_theta in lines[:80, 0, :]:
        rho, theta = [float(value) for value in rho_theta]
        angle = theta % np.pi
        raw_lines.append(
            {
                "rho": rho,
                "theta": angle,
                "line": (
                    math.cos(angle),
                    math.sin(angle),
                    -rho
                ),
            }
        )

    raw_lines.sort(key=lambda item: item["theta"])
    best_split = None
    best_gap = -1.0

    for index in range(len(raw_lines)):
        current_angle = raw_lines[index]["theta"]
        next_angle = raw_lines[(index + 1) % len(raw_lines)]["theta"]
        gap = (next_angle - current_angle) % np.pi

        if gap > best_gap:
            best_gap = gap
            best_split = (index + 1) % len(raw_lines)

    ordered_lines = raw_lines[best_split:] + raw_lines[:best_split]
    midpoint = len(ordered_lines) // 2
    groups = [ordered_lines[:midpoint], ordered_lines[midpoint:]]

    if len(groups[0]) < 2 or len(groups[1]) < 2:
        return None

    selected = []

    for group in groups:
        group = sorted(group, key=lambda item: item["rho"])
        selected.append(group[0]["line"])
        selected.append(group[-1]["line"])

    candidates = []

    for first_a, first_b, second_a, second_b in (
            (selected[0], selected[1], selected[2], selected[3]),
            (selected[2], selected[3], selected[0], selected[1])
    ):
        p1 = intersect_lines(first_a, second_a)
        p2 = intersect_lines(first_a, second_b)
        p3 = intersect_lines(first_b, second_b)
        p4 = intersect_lines(first_b, second_a)
        points = [p1, p2, p3, p4]

        if any(point is None for point in points):
            continue

        quad = np.array(points, dtype=np.float32)
        quad = clip_quad_to_image(quad, width, height)
        scored = score_quad(quad, image, "hough_standard", config)

        if scored is not None:
            candidates.append(scored)

    if not candidates:
        return None

    return max(candidates, key=lambda item: item["confidence"])


def angular_distance_mod_pi(angle_a, angle_b):
    """Smallest distance between two line orientations modulo 180 degrees."""
    diff = abs((angle_a - angle_b + (np.pi / 2.0)) % np.pi - (np.pi / 2.0))

    return float(diff)


def line_equation_from_segment_with_reference(segment, reference_normal):
    x1, y1, x2, y2 = segment
    a_value = float(y1 - y2)
    b_value = float(x2 - x1)
    c_value = float((x1 * y2) - (x2 * y1))
    norm = max(math.hypot(a_value, b_value), 1e-6)
    a_value /= norm
    b_value /= norm
    c_value /= norm

    if (a_value * reference_normal[0]) + (b_value * reference_normal[1]) < 0:
        a_value *= -1.0
        b_value *= -1.0
        c_value *= -1.0

    return a_value, b_value, c_value


def extract_lsd_segments(image, config):
    """Extract long line segments with OpenCV LSD if available."""
    if not hasattr(cv2, "createLineSegmentDetector"):
        return []

    height, width = image.shape[:2]
    gray = normalize_luminance(image)
    detector = cv2.createLineSegmentDetector()
    detected = detector.detect(gray)

    if not detected or detected[0] is None:
        return []

    min_length = max(30, min(height, width) * config.lsd_min_line_ratio)
    segments = []

    for line in detected[0].reshape(-1, 4):
        x1, y1, x2, y2 = [float(value) for value in line]
        length = math.hypot(x2 - x1, y2 - y1)

        if length < min_length:
            continue

        angle = math.atan2(y2 - y1, x2 - x1) % np.pi
        midpoint = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        segments.append(
            {
                "segment": (x1, y1, x2, y2),
                "angle": angle,
                "length": length,
                "midpoint": midpoint,
            }
        )

    return segments


def choose_lsd_orientation_groups(segments, config):
    if len(segments) < 4:
        return None

    bin_count = 36
    histogram = np.zeros(bin_count, dtype=np.float32)

    for segment in segments:
        bin_index = int(segment["angle"] / np.pi * bin_count) % bin_count
        histogram[bin_index] += segment["length"]

    first_bin = int(np.argmax(histogram))
    first_angle = (first_bin + 0.5) * np.pi / bin_count
    second_bin = None
    second_score = -1.0

    for index, score in enumerate(histogram):
        angle = (index + 0.5) * np.pi / bin_count

        if angular_distance_mod_pi(angle, first_angle) < math.radians(35):
            continue

        if score > second_score:
            second_score = float(score)
            second_bin = index

    if second_bin is None or second_score <= 0:
        return None

    second_angle = (second_bin + 0.5) * np.pi / bin_count
    tolerance = math.radians(config.line_angle_tolerance_deg)
    group_a = [
        segment
        for segment in segments
        if angular_distance_mod_pi(segment["angle"], first_angle) <= tolerance
    ]
    group_b = [
        segment
        for segment in segments
        if angular_distance_mod_pi(segment["angle"], second_angle) <= tolerance
    ]

    if len(group_a) < 2 or len(group_b) < 2:
        return None

    return (first_angle, group_a), (second_angle, group_b)


def outer_lines_from_lsd_group(angle, group):
    reference_normal = (
        math.cos(angle + (np.pi / 2.0)),
        math.sin(angle + (np.pi / 2.0))
    )
    lines = []

    for item in group:
        line = line_equation_from_segment_with_reference(
            item["segment"],
            reference_normal
        )
        distance_key = line[2]
        lines.append((distance_key, item["length"], line))

    lines.sort(key=lambda value: value[0])

    if len(lines) < 2:
        return None

    return lines[0][2], lines[-1][2]


def lsd_dominant_line_candidate(image, image_shape, config):
    """Build a document candidate from dominant LSD line families."""
    height, width = image_shape[:2]
    segments = extract_lsd_segments(image, config)
    groups = choose_lsd_orientation_groups(segments, config)

    if groups is None:
        return None

    first_angle, first_group = groups[0]
    second_angle, second_group = groups[1]
    first_lines = outer_lines_from_lsd_group(first_angle, first_group)
    second_lines = outer_lines_from_lsd_group(second_angle, second_group)

    if first_lines is None or second_lines is None:
        return None

    candidates = []

    for line_a1, line_a2, line_b1, line_b2 in (
            (first_lines[0], first_lines[1], second_lines[0], second_lines[1]),
            (second_lines[0], second_lines[1], first_lines[0], first_lines[1])
    ):
        p1 = intersect_lines(line_a1, line_b1)
        p2 = intersect_lines(line_a1, line_b2)
        p3 = intersect_lines(line_a2, line_b2)
        p4 = intersect_lines(line_a2, line_b1)
        points = [p1, p2, p3, p4]

        if any(point is None for point in points):
            continue

        quad = np.array(points, dtype=np.float32)
        quad = clip_quad_to_image(quad, width, height)
        scored = score_quad(quad, image, "lsd_dominant_lines", config)

        if scored is not None:
            scored["lsd_segments"] = len(segments)
            candidates.append(scored)

    if not candidates:
        return None

    return max(candidates, key=lambda item: item["confidence"])


def content_layout_candidate(image, config):
    """Infer a document box from text/table layout when paper edges are weak.

    English:
        Some scans have almost no visible paper/background boundary. In those
        cases the best clue is the invoice content itself. This fallback builds
        an expanded axis-aligned candidate around dark text/table pixels while
        suppressing blue stamps so the stamp does not become the document.

    Persian:
        در بعضی اسکن‌ها مرز کاغذ تقریباً دیده نمی‌شود. این fallback از محدوده
        متن و جدول استفاده می‌کند و مهر آبی را کم‌اثر می‌کند تا خود مهر به جای
        کادر فاکتور انتخاب نشود.
    """
    height, width = image.shape[:2]

    if height < 60 or width < 60:
        return None

    gray = normalize_luminance(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue_mask = (
        (hsv[:, :, 0] >= 85)
        & (hsv[:, :, 0] <= 140)
        & (hsv[:, :, 1] >= 45)
        & (hsv[:, :, 2] >= 70)
    ).astype(np.uint8) * 255

    _, dark_mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    dark_mask = cv2.bitwise_and(dark_mask, cv2.bitwise_not(blue_mask))
    dark_mask = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    )
    dark_mask = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)),
        iterations=1
    )

    y_values, x_values = np.where(dark_mask > 0)

    if len(x_values) < 80:
        return None

    x1, x2 = np.percentile(x_values, [1, 99])
    y1, y2 = np.percentile(y_values, [1, 99])
    content_width = x2 - x1
    content_height = y2 - y1

    if content_width < width * 0.08 or content_height < height * 0.08:
        return None

    margin_x = max(width * 0.055, content_width * 0.18)
    margin_top = max(height * 0.055, content_height * 0.14)
    margin_bottom = max(height * 0.065, content_height * 0.18)
    left = max(0, int(round(x1 - margin_x)))
    right = min(width - 1, int(round(x2 + margin_x)))
    top = max(0, int(round(y1 - margin_top)))
    bottom = min(height - 1, int(round(y2 + margin_bottom)))

    if right <= left or bottom <= top:
        return None

    quad = np.array(
        [
            [left, top],
            [right, top],
            [right, bottom],
            [left, bottom]
        ],
        dtype=np.float32
    )
    scored = score_quad(quad, image, "content_layout_bbox", config)

    if scored is None:
        return None

    scored["layout_pixels"] = int(len(x_values))

    return scored


def collect_candidates_from_masks(
        masks,
        processing_image,
        config,
        include_hough=False,
        include_standard_hough=False
):
    candidates = []
    base_candidates = []

    for mask_name, mask in masks:
        mask_candidates = contour_candidates_from_mask(
            mask,
            processing_image,
            mask_name,
            config
        )
        candidates.extend(mask_candidates)
        base_candidates.extend(mask_candidates)

        if include_hough:
            candidate = hough_candidate_from_edges(
                mask,
                processing_image,
                config
            )

            if candidate is not None:
                candidate["mask"] = mask_name
                candidates.append(candidate)
                base_candidates.append(candidate)

        if include_standard_hough:
            standard_candidate = hough_standard_candidate_from_edges(
                mask,
                processing_image,
                config
            )

            if standard_candidate is not None:
                standard_candidate["mask"] = mask_name
                candidates.append(standard_candidate)
                base_candidates.append(standard_candidate)

    candidates.extend(
        completion_candidates_from_scored(
            base_candidates,
            processing_image,
            config
        )
    )
    candidates.extend(
        margin_expansion_candidates_from_scored(
            base_candidates,
            processing_image,
            config
        )
    )

    return candidates


def best_candidate(candidates):
    if not candidates:
        return None

    return max(candidates, key=lambda item: item["confidence"])


def candidate_is_fast_acceptable(candidate, config):
    if candidate is None:
        return False

    if candidate.get("content_score", 0.0) < config.min_content_score:
        return False

    if candidate.get("image_frame_candidate", False):
        return False

    if candidate.get("source_outside_count", 0) >= 4:
        return False

    if (
            candidate.get("edge_touch_count", 0) >= 2
            and candidate["area_ratio"] < 0.92
            and not candidate.get("recoverable_edge_touch", False)
    ):
        return False

    if candidate.get("area_ratio", 0.0) < config.min_full_document_area_ratio:
        return False

    if candidate.get("inner_slice_candidate", False):
        return False

    required_confidence = config.fast_accept_confidence

    if (
            candidate.get("content_score", 0.0) >= 0.70
            and candidate.get("invoice_evidence_score", 0.0) >= 0.80
            and candidate.get("area_ratio", 0.0) >= 0.35
    ):
        required_confidence -= 0.20
    elif (
            candidate.get("content_score", 0.0) >= 0.72
            and candidate.get("invoice_evidence_score", 0.0) >= 0.75
    ):
        required_confidence -= 0.12

    if candidate["confidence"] < required_confidence:
        return False

    return True


def scale_quad_to_original(quad, scale):
    if scale == 1.0:
        return quad.astype(np.float32)

    return (quad / scale).astype(np.float32)


def detect_document_quad(image, config=None):
    """Detect the best document rectangle in an image.

    تشخیص بهترین چهارگوشه سند/فاکتور در تصویر.
    """
    config = config or RectifierConfig()

    if image is None:
        return DetectionResult(
            success=False,
            reason="empty_image"
        )

    original_height, original_width = image.shape[:2]
    processing_image, scale = resize_for_processing(
        image,
        config.processing_max_dim
    )

    stages_used = []
    fast_masks = build_detection_masks(
        processing_image,
        config,
        include_slow=False
    )
    stages_used.append("fast_masks")
    all_candidates = collect_candidates_from_masks(
        fast_masks,
        processing_image,
        config,
        include_hough=False,
        include_standard_hough=False
    )
    best_fast = best_candidate(all_candidates)

    if not candidate_is_fast_acceptable(best_fast, config):
        stages_used.append("fast_hough")
        all_candidates.extend(
            collect_candidates_from_masks(
                fast_masks[:4],
                processing_image,
                config,
                include_hough=True,
                include_standard_hough=True
            )
        )

    if not candidate_is_fast_acceptable(best_candidate(all_candidates), config):
        stages_used.append("content_layout")
        layout_candidate = content_layout_candidate(
            processing_image,
            config
        )

        if layout_candidate is not None:
            layout_candidate["mask"] = "layout"
            all_candidates.append(layout_candidate)

    if not candidate_is_fast_acceptable(best_candidate(all_candidates), config):
        stages_used.append("slow_masks")
        slow_masks = build_detection_masks(
            processing_image,
            config,
            include_slow=True
        )
        slow_only_masks = slow_masks[len(fast_masks):]
        all_candidates.extend(
            collect_candidates_from_masks(
                slow_only_masks,
                processing_image,
                config,
                include_hough=True,
                include_standard_hough=True
            )
        )

    if not candidate_is_fast_acceptable(best_candidate(all_candidates), config):
        stages_used.append("lsd_lines")
        lsd_candidate = lsd_dominant_line_candidate(
            processing_image,
            processing_image.shape,
            config
        )

        if lsd_candidate is not None:
            lsd_candidate["mask"] = "lsd"
            all_candidates.append(lsd_candidate)

    if not all_candidates:
        fallback_quad = np.array(
            [
                [0, 0],
                [original_width - 1, 0],
                [original_width - 1, original_height - 1],
                [0, original_height - 1]
            ],
            dtype=np.float32
        )

        return DetectionResult(
            success=False,
            quad=fallback_quad,
            confidence=0.0,
            method="none",
            reason="no_rectangle_candidate",
            candidates_seen=0,
            metadata={
                "scale": scale,
                "image_width": original_width,
                "image_height": original_height,
                "stages_used": stages_used,
            }
        )

    all_candidates.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )
    best = all_candidates[0]
    top_candidates = [
        {
            "rank": index,
            "confidence": round(float(item["confidence"]), 4),
            "method": f'{item["mask"]}:{item["method"]}',
            "area_ratio": item["area_ratio"],
            "bbox_width_ratio": item["bbox_width_ratio"],
            "bbox_height_ratio": item["bbox_height_ratio"],
            "source_aspect_ratio": item.get("source_aspect_ratio"),
            "inner_slice_candidate": item.get("inner_slice_candidate"),
            "recoverable_edge_touch": item.get("recoverable_edge_touch"),
            "source_outside_count": item.get("source_outside_count"),
            "completed_from": item.get("completed_from"),
            "completed_from_mask": item.get("completed_from_mask"),
            "expanded_from": item.get("expanded_from"),
            "expanded_from_mask": item.get("expanded_from_mask"),
            "expansion_factor": item.get("expansion_factor"),
            "content_score": item.get("content_score"),
            "invoice_evidence_score": item.get("invoice_evidence_score"),
            "paper_score": item.get("paper_score"),
            "ink_score": item.get("ink_score"),
            "table_score": item.get("table_score"),
            "table_line_ratio": item.get("table_line_ratio"),
            "horizontal_line_count": item.get("horizontal_line_count"),
            "vertical_line_count": item.get("vertical_line_count"),
            "table_intersection_count": item.get("table_intersection_count"),
            "text_component_count": item.get("text_component_count"),
            "blue_stamp_ratio": item.get("blue_stamp_ratio"),
            "stamp_dominance_score": item.get("stamp_dominance_score"),
            "colored_form_score": item.get("colored_form_score"),
            "content_extent_score": item.get("content_extent_score"),
            "dark_border_ratio": item.get("dark_border_ratio"),
            "image_frame_candidate": item.get("image_frame_candidate"),
            "opposite_balance": item["opposite_balance"],
            "min_angle": item["min_angle"],
            "max_angle": item["max_angle"],
            "edge_touch_count": item["edge_touch_count"],
        }
        for index, item in enumerate(all_candidates[:5], start=1)
    ]
    best_quad_original = scale_quad_to_original(best["quad"], scale)
    best_quad_original = order_quad_points(best_quad_original)

    if not (
            best.get("source_outside_count", 0) > 0
            or best.get("method") == "clipped_side_completion"
    ):
        best_quad_original = clip_quad_to_image(
            best_quad_original,
            original_width,
            original_height
        )

    clipped_or_partial = (
        best.get("edge_touch_count", 0) >= 2
        and best["area_ratio"] < 0.92
        and not best.get("recoverable_edge_touch", False)
    )
    weak_content = best.get("content_score", 0.0) < config.min_content_score
    image_frame_candidate = bool(best.get("image_frame_candidate", False))
    success = (
        best["confidence"] >= config.min_confidence
        and not clipped_or_partial
        and not weak_content
        and not image_frame_candidate
    )
    reason = "ok"

    if clipped_or_partial:
        reason = "clipped_or_partial_document"
    elif image_frame_candidate:
        reason = "image_frame_candidate"
    elif weak_content:
        reason = "weak_invoice_content"
    elif not success:
        reason = "low_confidence"

    return DetectionResult(
        success=success,
        quad=best_quad_original,
        confidence=best["confidence"],
        method=f'{best["mask"]}:{best["method"]}',
        reason=reason,
        candidates_seen=len(all_candidates),
        metadata={
            "scale": scale,
            "image_width": original_width,
            "image_height": original_height,
            "best_area_ratio": best["area_ratio"],
            "best_bbox_width_ratio": best["bbox_width_ratio"],
            "best_bbox_height_ratio": best["bbox_height_ratio"],
            "best_geometry_score": best["geometry_score"],
            "best_source_aspect_ratio": best.get("source_aspect_ratio"),
            "best_inner_slice_candidate": best.get("inner_slice_candidate"),
            "best_recoverable_edge_touch": best.get("recoverable_edge_touch"),
            "best_source_outside_count": best.get("source_outside_count"),
            "best_completed_from": best.get("completed_from"),
            "best_completed_from_mask": best.get("completed_from_mask"),
            "best_expanded_from": best.get("expanded_from"),
            "best_expanded_from_mask": best.get("expanded_from_mask"),
            "best_expansion_factor": best.get("expansion_factor"),
            "best_content_score": best.get("content_score"),
            "best_invoice_evidence_score": best.get("invoice_evidence_score"),
            "best_paper_score": best.get("paper_score"),
            "best_ink_score": best.get("ink_score"),
            "best_table_score": best.get("table_score"),
            "best_table_line_ratio": best.get("table_line_ratio"),
            "best_horizontal_line_count": best.get("horizontal_line_count"),
            "best_vertical_line_count": best.get("vertical_line_count"),
            "best_table_intersection_count": best.get("table_intersection_count"),
            "best_text_component_count": best.get("text_component_count"),
            "best_text_component_score": best.get("text_component_score"),
            "best_blue_stamp_ratio": best.get("blue_stamp_ratio"),
            "best_largest_blue_component_ratio": best.get("largest_blue_component_ratio"),
            "best_stamp_dominance_score": best.get("stamp_dominance_score"),
            "best_colored_form_score": best.get("colored_form_score"),
            "best_content_extent_score": best.get("content_extent_score"),
            "best_dark_border_ratio": best.get("dark_border_ratio"),
            "best_light_ratio": best.get("light_ratio"),
            "best_whiteish_ratio": best.get("whiteish_ratio"),
            "best_dark_ratio": best.get("dark_ratio"),
            "best_ink_ratio": best.get("ink_ratio"),
            "best_edge_ratio": best.get("edge_ratio"),
            "best_image_frame_candidate": image_frame_candidate,
            "best_opposite_balance": best["opposite_balance"],
            "best_min_angle": best["min_angle"],
            "best_max_angle": best["max_angle"],
            "best_edge_touch_count": best["edge_touch_count"],
            "stages_used": stages_used,
            "candidate_methods": sorted(
                {
                    f'{item["mask"]}:{item["method"]}'
                    for item in all_candidates[:10]
                }
            ),
            "top_candidates": top_candidates,
        }
    )


def output_size_from_quad(quad):
    top_left, top_right, bottom_right, bottom_left = quad

    width = int(
        round(
            max(
                edge_length(top_left, top_right),
                edge_length(bottom_left, bottom_right)
            )
        )
    )
    height = int(
        round(
            max(
                edge_length(top_left, bottom_left),
                edge_length(top_right, bottom_right)
            )
        )
    )

    return max(width, 1), max(height, 1)


def limit_output_size(output_size, max_dim):
    """Limit a width/height pair while preserving aspect ratio."""
    width, height = output_size
    largest = max(width, height)

    if largest <= max_dim:
        return max(width, 1), max(height, 1)

    scale = float(max_dim) / max(largest, 1)

    return (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale)))
    )


def rectify_perspective(image, quad, output_size=None, border_value=(0, 0, 0)):
    """Warp a quadrilateral document region to a rectangle."""
    ordered = order_quad_points(quad)
    width, height = output_size or output_size_from_quad(ordered)

    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ],
        dtype=np.float32
    )

    transform = cv2.getPerspectiveTransform(
        ordered.astype(np.float32),
        destination
    )

    warped = cv2.warpPerspective(
        image,
        transform,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value
    )

    return warped, {
        "output_width": width,
        "output_height": height,
        "quad": ordered.tolist(),
    }


def detect_and_rectify(image, config=None):
    """Detect document corners and return a perspective-corrected copy."""
    detection = detect_document_quad(image, config=config)

    if not detection.success or detection.quad is None:
        return None, detection, {}

    rectified, rectification_metadata = rectify_perspective(
        image,
        detection.quad
    )

    return rectified, detection, rectification_metadata


def rectify_image_file(path, output_path=None, config=None, save=False):
    """Read, detect, and rectify one image file.

    ذخیره فایل خروجی پیش‌فرض نیست؛ فقط اگر save=True و output_path داده شود
    تصویر اصلاح‌شده روی دیسک نوشته می‌شود.
    """
    image = read_image_unicode(path)

    if image is None:
        detection = DetectionResult(
            success=False,
            reason="unreadable_image"
        )

        return None, {
            "input_path": normalize_path(path),
            "detection": detection.as_dict(),
            "rectification": {},
            "saved": False,
        }

    rectified, detection, rectification_metadata = detect_and_rectify(
        image,
        config=config
    )
    saved = False

    if save and output_path and rectified is not None:
        write_image_unicode(output_path, rectified)
        saved = True

    return rectified, {
        "input_path": normalize_path(path),
        "output_path": normalize_path(output_path) if output_path else None,
        "detection": detection.as_dict(),
        "rectification": rectification_metadata,
        "saved": saved,
    }


async def rectify_image_file_async(
        path,
        output_path=None,
        config=None,
        save=False,
        executor=None
):
    """Async wrapper for processing one file in a background thread.

    English:
        OpenCV work is CPU-heavy, so async is useful mostly when processing
        many files and letting a thread pool run them concurrently.

    Persian:
        برای یک تصویر تکی async معجزه سرعت نیست؛ کاربرد اصلی این تابع پردازش
        چند تصویر به شکل همزمان در ThreadPool است.
    """
    loop = asyncio.get_running_loop()

    return await loop.run_in_executor(
        executor,
        rectify_image_file,
        path,
        output_path,
        config,
        save
    )


async def rectify_image_files_async(
        paths,
        config=None,
        save=False,
        output_dir=None,
        max_workers=None
):
    """Process several image files concurrently without blocking the caller."""
    config = config or RectifierConfig()
    path_list = [Path(path) for path in paths]
    worker_count = max_workers or min(4, max(1, os.cpu_count() or 1))

    def output_for(path):
        if not save or output_dir is None:
            return None

        output_root = Path(output_dir)
        return output_root / f"{path.stem}_rectified{path.suffix}"

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        tasks = [
            rectify_image_file_async(
                path,
                output_path=output_for(path),
                config=config,
                save=save,
                executor=executor
            )
            for path in path_list
        ]

        return await asyncio.gather(*tasks)


def rectify_image_files_parallel(
        paths,
        config=None,
        save=False,
        output_dir=None,
        max_workers=None
):
    """Synchronous helper that runs the async batch pipeline."""
    return asyncio.run(
        rectify_image_files_async(
            paths,
            config=config,
            save=save,
            output_dir=output_dir,
            max_workers=max_workers
        )
    )


def draw_detection_overlay(image, detection):
    overlay = image.copy()

    if detection.quad is not None:
        points = detection.quad.astype(np.int32).reshape((-1, 1, 2))
        color = (0, 180, 0) if detection.success else (0, 165, 255)
        cv2.polylines(
            overlay,
            [points],
            True,
            color,
            4,
            cv2.LINE_AA
        )

    lines = [
        (
            f"{detection.method} | "
            f"conf={detection.confidence:.2f} | "
            f"{detection.reason}"
        ),
        (
            "stages="
            + ",".join(detection.metadata.get("stages_used", []))
            if detection.metadata.get("stages_used")
            else "stages=none"
        ),
        "Automatic detection preview. Press Q/Esc to quit."
    ]
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 100), (0, 0, 0), -1)
    put_multiline_text(overlay, lines, origin=(12, 28))

    return overlay


def resize_preview(image, max_width=1200, max_height=850):
    height, width = image.shape[:2]
    scale = min(
        float(max_width) / max(width, 1),
        float(max_height) / max(height, 1),
        1.0
    )

    if scale >= 1.0:
        return image

    return cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA
    )


def cv_window_flags():
    flags = cv2.WINDOW_NORMAL

    if hasattr(cv2, "WINDOW_KEEPRATIO"):
        flags |= cv2.WINDOW_KEEPRATIO

    return flags


def show_resizable_preview(window_name, image, max_width, max_height):
    """Show a screen-fitted preview in a resizable OpenCV window."""
    preview = resize_preview(
        image,
        max_width=max_width,
        max_height=max_height
    )
    cv2.namedWindow(window_name, cv_window_flags())
    cv2.resizeWindow(window_name, preview.shape[1], preview.shape[0])
    cv2.imshow(window_name, preview)

    return preview


def put_multiline_text(image, lines, origin=(12, 28), line_height=28):
    x_value, y_value = origin

    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (x_value, y_value + (index * line_height)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )


def interactive_preview():
    """IDE-friendly preview: choose images and inspect detection/warp."""
    from tkinter import Tk, filedialog, messagebox

    root = Tk()
    root.withdraw()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    file_paths = filedialog.askopenfilenames(
        title="Select invoice images",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
            ("All files", "*.*"),
        ]
    )
    root.destroy()

    if not file_paths:
        return

    config = RectifierConfig()
    preview_max_width = max(640, int(screen_width * 0.88))
    preview_max_height = max(420, int(screen_height * 0.78))

    for file_path in file_paths:
        if not is_supported_image(file_path):
            continue

        image = read_image_unicode(file_path)

        if image is None:
            messagebox.showerror(
                "Error",
                f"Could not read selected image:\n{file_path}"
            )
            continue

        detection = detect_document_quad(image, config=config)
        overlay = draw_detection_overlay(image, detection)
        show_resizable_preview(
            "Detected document corners",
            overlay,
            preview_max_width,
            preview_max_height
        )

        if detection.success and detection.quad is not None:
            preview_output_size = limit_output_size(
                output_size_from_quad(detection.quad),
                config.preview_rectified_max_dim
            )
            rectified_preview, _ = rectify_perspective(
                image,
                detection.quad,
                output_size=preview_output_size
            )
            show_resizable_preview(
                "Perspective corrected preview",
                rectified_preview,
                preview_max_width,
                preview_max_height
            )
        else:
            blank = np.full((420, 900, 3), 255, dtype=np.uint8)
            cv2.putText(
                blank,
                "No reliable rectangle detected.",
                (30, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 180),
                2,
                cv2.LINE_AA
            )
            show_resizable_preview(
                "Perspective corrected preview",
                blank,
                preview_max_width,
                preview_max_height
            )

        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    interactive_preview()
