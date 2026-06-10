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
from pathlib import Path
from typing import Optional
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

    processing_max_dim: int = 1600
    min_area_ratio: float = 0.04
    max_area_ratio: float = 0.98
    min_bbox_width_ratio: float = 0.18
    min_bbox_height_ratio: float = 0.18
    max_candidates_per_mask: int = 20
    min_confidence: float = 0.25
    fast_accept_confidence: float = 0.72
    edge_touch_margin_ratio: float = 0.012
    canny_sigma: float = 0.33
    grabcut_iterations: int = 4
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


def border_background_foreground_mask(image):
    """Segment foreground by comparing pixels to the image border color.

    This helps when the paper is colored or the lighting is uneven. Border
    pixels are treated as a rough background model; regions that differ from
    that model become document candidates.

    جداسازی تقریبی سند با مقایسه رنگ پیکسل‌ها با رنگ حاشیه تصویر.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    margin = max(5, int(min(height, width) * 0.04))

    border_samples = np.concatenate(
        [
            lab[:margin, :, :].reshape(-1, 3),
            lab[-margin:, :, :].reshape(-1, 3),
            lab[:, :margin, :].reshape(-1, 3),
            lab[:, -margin:, :].reshape(-1, 3),
        ],
        axis=0
    )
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


def score_quad(quad, image_shape, method):
    """Score a quadrilateral as a likely document rectangle."""
    height, width = image_shape[:2]
    ordered = order_quad_points(quad)
    ordered = clip_quad_to_image(ordered, width, height)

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
        RectifierConfig.edge_touch_margin_ratio
    )

    if area_ratio <= 0:
        return None

    top = edge_length(ordered[0], ordered[1])
    right = edge_length(ordered[1], ordered[2])
    bottom = edge_length(ordered[2], ordered[3])
    left = edge_length(ordered[3], ordered[0])
    min_edge = min(top, right, bottom, left)

    if min_edge < 20:
        return None

    angles = corner_angles(ordered)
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
    }.get(method, 0.0)

    confidence = (
        0.35 * fill_score
        + 0.25 * bbox_score
        + 0.20 * angle_score
        + 0.15 * opposite_balance
        + method_bonus
    )

    if edge_touch_count >= 2 and area_ratio < 0.90:
        confidence *= 0.35
    elif edge_touch_count == 1 and area_ratio < 0.70:
        confidence *= 0.75

    confidence = float(np.clip(confidence, 0.0, 1.0))

    return {
        "quad": ordered,
        "confidence": confidence,
        "area_ratio": round(float(area_ratio), 4),
        "bbox_width_ratio": round(float(bbox_width_ratio), 4),
        "bbox_height_ratio": round(float(bbox_height_ratio), 4),
        "opposite_balance": round(float(opposite_balance), 4),
        "min_angle": round(float(min_angle), 2),
        "max_angle": round(float(max_angle), 2),
        "edge_touch_count": int(edge_touch_count),
        "method": method,
    }


def contour_candidates_from_mask(mask, image_shape, mask_name, config):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    candidates = []

    for contour in contours[:config.max_candidates_per_mask]:
        for method, quad in approx_contour_variants(contour, image_shape):
            scored = score_quad(quad, image_shape, method)

            if scored is None:
                continue

            if scored["area_ratio"] < config.min_area_ratio:
                continue

            if scored["area_ratio"] > config.max_area_ratio:
                continue

            if scored["bbox_width_ratio"] < config.min_bbox_width_ratio:
                continue

            if scored["bbox_height_ratio"] < config.min_bbox_height_ratio:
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


def hough_candidate_from_edges(mask, image_shape):
    """Build a rectangle candidate from dominant border-like line segments."""
    height, width = image_shape[:2]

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

    return score_quad(quad, image_shape, "hough_lines")


def hough_standard_candidate_from_edges(mask, image_shape):
    """Build a candidate from dominant Hough border lines.

    Unlike the segment-based method above, this method can handle a document
    rotated in the image because it clusters Hough lines by their normal angle.
    """
    height, width = image_shape[:2]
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
        scored = score_quad(quad, image_shape, "hough_standard")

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
        scored = score_quad(quad, image_shape, "lsd_dominant_lines")

        if scored is not None:
            scored["lsd_segments"] = len(segments)
            candidates.append(scored)

    if not candidates:
        return None

    return max(candidates, key=lambda item: item["confidence"])


def collect_candidates_from_masks(
        masks,
        processing_image,
        config,
        include_hough=False,
        include_standard_hough=False
):
    candidates = []

    for mask_name, mask in masks:
        candidates.extend(
            contour_candidates_from_mask(
                mask,
                processing_image.shape,
                mask_name,
                config
            )
        )

        if include_hough:
            candidate = hough_candidate_from_edges(
                mask,
                processing_image.shape
            )

            if candidate is not None:
                candidate["mask"] = mask_name
                candidates.append(candidate)

        if include_standard_hough:
            standard_candidate = hough_standard_candidate_from_edges(
                mask,
                processing_image.shape
            )

            if standard_candidate is not None:
                standard_candidate["mask"] = mask_name
                candidates.append(standard_candidate)

    return candidates


def best_candidate(candidates):
    if not candidates:
        return None

    return max(candidates, key=lambda item: item["confidence"])


def candidate_is_fast_acceptable(candidate, config):
    if candidate is None:
        return False

    if candidate["confidence"] < config.fast_accept_confidence:
        return False

    if candidate.get("edge_touch_count", 0) >= 2 and candidate["area_ratio"] < 0.92:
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
            "opposite_balance": item["opposite_balance"],
            "min_angle": item["min_angle"],
            "max_angle": item["max_angle"],
            "edge_touch_count": item["edge_touch_count"],
        }
        for index, item in enumerate(all_candidates[:5], start=1)
    ]
    best_quad_original = scale_quad_to_original(best["quad"], scale)
    best_quad_original = order_quad_points(best_quad_original)
    best_quad_original = clip_quad_to_image(
        best_quad_original,
        original_width,
        original_height
    )

    clipped_or_partial = (
        best.get("edge_touch_count", 0) >= 2
        and best["area_ratio"] < 0.92
    )
    success = (
        best["confidence"] >= config.min_confidence
        and not clipped_or_partial
    )
    reason = "ok"

    if clipped_or_partial:
        reason = "clipped_or_partial_document"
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


def rectify_perspective(image, quad, output_size=None):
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
        borderMode=cv2.BORDER_REPLICATE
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


def resize_preview(image, max_dim=1200):
    height, width = image.shape[:2]
    largest = max(height, width)

    if largest <= max_dim:
        return image

    scale = max_dim / largest

    return cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA
    )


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

        rectified, detection, _ = detect_and_rectify(image)
        overlay = draw_detection_overlay(image, detection)

        cv2.imshow("Detected document corners", resize_preview(overlay))

        if rectified is not None:
            cv2.imshow(
                "Perspective corrected preview",
                resize_preview(rectified)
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
            cv2.imshow("Perspective corrected preview", blank)

        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    interactive_preview()
