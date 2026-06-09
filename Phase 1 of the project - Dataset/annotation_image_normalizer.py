"""
annotation_image_normalizer.py

English:
    In-memory normalization helper for Phase-1 image labeling.
    It corrects perspective and deskews the image before annotation, but it
    never writes a corrected image file to disk.

Persian:
    ماژول کمکی نرمال‌سازی در حافظه برای مرحله لیبل‌گذاری فاز یک.
    تصویر از نظر پرسپکتیو و زاویه اصلاح می‌شود، اما هیچ فایل تصویری
    جدیدی روی دیسک ذخیره نمی‌شود.
"""

import cv2
import numpy as np

from dataset_analyzer import (
    estimate_skew,
    find_document_quad,
    get_capture_device,
)


MIN_DESKEW_ANGLE = 0.5


def edge_length(p1, p2):
    return float(
        np.linalg.norm(
            np.array(p1, dtype=np.float32)
            - np.array(p2, dtype=np.float32)
        )
    )


def warp_document(image, quad):
    """Perspective-correct the detected document quadrilateral.

    اصلاح پرسپکتیو سند بر اساس چهارگوشه تشخیص‌داده‌شده.
    """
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

    width = max(width, 1)
    height = max(height, 1)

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
        quad.astype(np.float32),
        destination
    )

    return cv2.warpPerspective(
        image,
        transform,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


def rotate_bound_white(image, angle):
    """Deskew without saving or cropping the image.

    اصلاح چرخش در حافظه؛ حاشیه‌های جدید سفید پر می‌شوند.
    """
    if abs(angle) < MIN_DESKEW_ANGLE:
        return image.copy(), False

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])

    new_width = int((height * sin_val) + (width * cos_val))
    new_height = int((height * cos_val) + (width * sin_val))

    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return rotated, True


def normalize_image_for_labeling(image, image_path=None):
    """Return an annotation-ready image without writing it anywhere.

    خروجی فقط در حافظه است و برای نمایش در ابزار لیبل‌گذاری استفاده می‌شود.
    """
    source_height, source_width = image.shape[:2]
    capture_device = (
        get_capture_device(image_path)
        if image_path
        else "unknown"
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quad, document_area_ratio, detection_method = find_document_quad(gray)

    perspective_applied = detection_method == "contour"

    if perspective_applied:
        prepared = warp_document(image, quad)
    else:
        prepared = image.copy()

    prepared_gray = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)
    skew_before, skew_label_before = estimate_skew(prepared_gray)

    deskewed, deskew_applied = rotate_bound_white(
        prepared,
        skew_before
    )

    deskewed_gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    skew_after, skew_label_after = estimate_skew(deskewed_gray)
    output_height, output_width = deskewed.shape[:2]

    metadata = {
        "mode": "in_memory_before_labeling",
        "image_saved": 0,
        "capture_device": capture_device,
        "source_width": source_width,
        "source_height": source_height,
        "normalized_width": output_width,
        "normalized_height": output_height,
        "document_detection_method": detection_method,
        "document_area_ratio": round(document_area_ratio, 4),
        "perspective_applied": int(perspective_applied),
        "skew_before": round(skew_before, 2),
        "skew_label_before": skew_label_before,
        "deskew_applied": int(deskew_applied),
        "skew_after": round(skew_after, 2),
        "skew_label_after": skew_label_after,
    }

    return deskewed, metadata
