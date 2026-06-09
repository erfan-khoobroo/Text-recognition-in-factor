
"""
dataset_analyzer.py
Phase-1 dataset analyzer for invoice preprocessing feasibility study.

Features:
- Recursive scan of raw image folder
- Supported formats: jpg, jpeg, png, bmp, tif, tiff
- Manual capture device selection: mobile/scanner
- Brightness mean/std + label
- Skew angle estimation (HoughLinesP)
- Capture angle / perspective distortion estimation
- Blur estimation (Variance of Laplacian)
- Noise estimation (Estimated SNR using residual)
- CSV export
- Histogram reports
- JSON summary report
- Error handling + logging

فارسی:
- پیمایش بازگشتی پوشه تصاویر خام و خواندن امن مسیرهای فارسی/یونیکد
- استخراج شاخص‌های روشنایی، تاری، نویز، زاویه کجی و زاویه ثبت تصویر
- تولید خروجی CSV، گزارش خلاصه JSON و نمودارهای هیستوگرام

Important policy / سیاست مهم:
- review_required means the image needs review or preprocessing, but it is
  still usable for Phase-1 analysis.
- وضعیت review_required یعنی تصویر نیاز به بازبینی یا پیش‌پردازش دارد،
  اما همچنان برای تحلیل فاز یک قابل استفاده است.
- Only rejected images are counted as unusable.
- فقط تصاویر rejected غیرقابل استفاده حساب می‌شوند.
============================================================
dataset_analyzer.py
آنالیزگر مجموعه داده فاز ۱ برای مطالعه امکان‌سنجی پیش‌پردازش فاکتور.

ویژگی‌ها:
- اسکن بازگشتی پوشه تصویر خام
- فرمت‌های پشتیبانی شده: jpg، jpeg، png، bmp، tif، tiff
- انتخاب دستگاه ضبط دستی: موبایل/اسکنر
- میانگین روشنایی/برچسب std
- تخمین زاویه کجی (HoughLinesP)
- تخمین تاری (واریانس لاپلاسین)
- تخمین نویز (SNR تخمینی با استفاده از باقیمانده)
- خروجی CSV
- گزارش‌های هیستوگرام
- گزارش خلاصه JSON
- ثبت خطا در مدیریت
"""


import os
import cv2
import json
import logging
import asyncio
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# ==========================================================
# CONFIG
# ==========================================================

RAW_FOLDER = r"./raw-picture"

# "scanner" / "mobile" / "camera" / "mixed"
CAPTURE_MODE = "mixed"

# Only used when CAPTURE_MODE = "mixed"
# Example:
# DEVICE_MAPPING = {
#     "raw-picture/mobile/invoice1.jpg": "mobile",
#     "raw-picture/scan/invoice2.png": "scanner"
# }
DEVICE_MAPPING = {}

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}

OUTPUT_METADATA_DIR = "metadata"
OUTPUT_REPORTS_DIR = "reports"

# Quality status labels used in CSV/JSON outputs.
# لیبل‌های وضعیت کیفیت که در خروجی CSV/JSON استفاده می‌شوند.
QUALITY_USABLE = "usable"
QUALITY_REVIEW_REQUIRED = "review_required"
QUALITY_REJECTED = "rejected"

# review_required is intentionally usable. It means "needs attention",
# not "throw away".
# وضعیت review_required عمداً قابل استفاده است؛ یعنی نیازمند بازبینی،
# نه دورریز.
USABLE_QUALITY_STATUSES = {
    QUALITY_USABLE,
    QUALITY_REVIEW_REQUIRED
}

QUALITY_STATUS_DESCRIPTIONS = {
    QUALITY_USABLE:
        "Clean enough for Phase-1 analysis without manual review.",
    QUALITY_REVIEW_REQUIRED:
        "Usable, but marked for quality review or preprocessing.",
    QUALITY_REJECTED:
        "Not usable for Phase-1 analysis without replacement or repair."
}

# Main CSV column meanings. The full CSV is still kept flat so it can be
# opened easily in Excel, pandas, or spreadsheet tools.
# معنی ستون‌های اصلی CSV. خروجی عمداً تخت نگه داشته شده تا در Excel/pandas
# به راحتی قابل استفاده باشد.
CSV_COLUMN_DESCRIPTIONS = {
    "quality_status":
        "usable, review_required, or rejected",
    "quality_flags":
        "Pipe-separated quality warnings such as high_noise or high_skew",
    "usable":
        "1 for usable/review_required, 0 only for rejected",
    "failure_reason":
        "Empty for processed images; set when reading or processing fails",
    "capture_angle_estimate":
        "Perspective distortion proxy, not a calibrated physical angle",
    "analysis_resolution":
        "Resolution used for analysis after safe downscaling"
}

# Async/concurrent processing
MAX_WORKERS = min(8, max(1, os.cpu_count() or 1))

# Analysis image normalization. Original files are not modified.
ANALYSIS_MAX_LONG_SIDE = 1280
ANALYSIS_MAX_SHORT_SIDE = 720

# Blur thresholds (empirical)
BLUR_SHARP_THRESHOLD = 150
BLUR_MEDIUM_THRESHOLD = 80

# Brightness thresholds
DARK_THRESHOLD = 80
BRIGHT_THRESHOLD = 180

# Data cleaning thresholds
REJECT_BLUR_SCORE = 40
REVIEW_SKEW_ANGLE = 15
REVIEW_CAPTURE_ANGLE = 25
REVIEW_NOISE_SNR = 20

# Capture angle thresholds.
# This is a perspective-distortion proxy, not a calibrated physical camera angle.
CAPTURE_ANGLE_LOW_THRESHOLD = 5
CAPTURE_ANGLE_MEDIUM_THRESHOLD = 15
CAPTURE_ANGLE_HIGH_THRESHOLD = 25

# Document contour detection settings
DOCUMENT_DETECTION_MAX_DIM = 1200
DOCUMENT_MIN_AREA_RATIO = 0.25
DOCUMENT_MIN_WIDTH_RATIO = 0.55
DOCUMENT_MIN_HEIGHT_RATIO = 0.55
DOCUMENT_SCAN_LIKE_AREA_RATIO = 0.88
DOCUMENT_SCAN_LIKE_EDGE_RATIO = 0.98
DOCUMENT_BOUNDS_MARGIN_RATIO = 0.04


# ==========================================================
# UTILITIES
# ==========================================================

def setup_directories():
    os.makedirs(OUTPUT_METADATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_REPORTS_DIR, exist_ok=True)


def setup_logging():
    logging.basicConfig(
        filename=os.path.join(
            OUTPUT_METADATA_DIR,
            "dataset_analysis.log"
        ),
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )


def normalize_mapping_key(path):
    return Path(path).as_posix().lower()


def infer_capture_device_from_path(path):
    path_obj = Path(path)
    directory_parts = [
        part.lower()
        for part in path_obj.parts[:-1]
    ]

    if any(part in {"scan", "scanner", "scanned"} for part in directory_parts):
        return "scanner"

    if any(part in {"mobile", "phone", "smartphone"} for part in directory_parts):
        return "mobile"

    if any(part in {"camera", "cam", "photo"} for part in directory_parts):
        return "camera"

    return "unknown"


def get_capture_device(path):
    if CAPTURE_MODE in ["mobile", "scanner", "camera"]:
        return CAPTURE_MODE

    normalized_path = normalize_mapping_key(path)
    filename = os.path.basename(path)

    mapped_device = (
        DEVICE_MAPPING.get(normalized_path)
        or DEVICE_MAPPING.get(filename)
    )

    if mapped_device in ["mobile", "scanner", "camera"]:
        return mapped_device

    return infer_capture_device_from_path(path)


def get_all_images(folder):
    """Collect supported image files only.

    فقط فایل‌های تصویری پشتیبانی‌شده را جمع‌آوری می‌کند.
    """
    image_files = []

    for path in Path(folder).rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            image_files.append(str(path))

    return image_files


def read_image_unicode(path):
    """Read images from Unicode/Persian Windows paths.

    OpenCV imread can fail on Persian filenames in Windows. np.fromfile plus
    cv2.imdecode keeps the path handling in Python and avoids that issue.

    خواندن تصویر از مسیرهای فارسی/یونیکد در ویندوز.
    cv2.imread روی بعضی نام‌فایل‌های فارسی خطا می‌دهد؛ این روش امن‌تر است.
    """
    data = np.fromfile(path, dtype=np.uint8)

    if data.size == 0:
        return None

    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def normalize_gray_for_analysis(gray):
    """Resize only the analysis copy; original images stay untouched.

    فقط نسخه تحلیلی تصویر resize می‌شود و فایل اصلی تغییر نمی‌کند.
    """
    h, w = gray.shape

    if w >= h:
        max_width = ANALYSIS_MAX_LONG_SIDE
        max_height = ANALYSIS_MAX_SHORT_SIDE
    else:
        max_width = ANALYSIS_MAX_SHORT_SIDE
        max_height = ANALYSIS_MAX_LONG_SIDE

    scale = min(
        max_width / max(w, 1),
        max_height / max(h, 1),
        1.0
    )

    if scale >= 1.0:
        return gray, w, h, 1.0

    analysis_w = max(1, int(round(w * scale)))
    analysis_h = max(1, int(round(h * scale)))

    analysis_gray = cv2.resize(
        gray,
        (analysis_w, analysis_h),
        interpolation=cv2.INTER_AREA
    )

    return analysis_gray, analysis_w, analysis_h, scale


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

def estimate_brightness(gray):
    """Label overall lighting from mean and standard deviation.

    برچسب‌گذاری نور کلی تصویر با میانگین و انحراف معیار روشنایی.
    """

    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))

    if mean_val < DARK_THRESHOLD:
        label = "dark"
    elif mean_val <= BRIGHT_THRESHOLD:
        if std_val > 50:
            label = "uneven"
        else:
            label = "normal"
    else:
        label = "bright"

    return mean_val, std_val, label


def estimate_blur(gray):
    """Estimate blur with variance of Laplacian.

    تخمین تاری تصویر با واریانس لاپلاسین؛ مقدار کمتر یعنی تصویر تارتر است.
    """

    score = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    if score > BLUR_SHARP_THRESHOLD:
        label = "sharp"
    elif score > BLUR_MEDIUM_THRESHOLD:
        label = "semi_blur"
    else:
        label = "blurred"

    return score, label


def estimate_noise(gray):
    """Estimate SNR from the residual after median denoising.

    تخمین نسبت سیگنال به نویز باقیمانده پس از median denoising.
    """

    denoised = cv2.medianBlur(gray, 5)

    residual = (
        gray.astype(np.float32)
        - denoised.astype(np.float32)
    )

    noise_std = np.std(residual)
    signal_mean = max(float(np.mean(gray)), 1e-6)

    # noinspection PyTypeChecker
    snr = float(
        20 * np.log10(
            signal_mean / (noise_std + 1e-6)
        )
    )

    if snr >= 25:
        label = "low_noise"
    elif snr >= 20:
        label = "medium_noise"
    else:
        label = "high_noise"

    return snr, label


def estimate_skew(gray):
    """Estimate document/text skew angle using Hough line segments.

    تخمین زاویه کجی متن/سند با خط‌های Hough. این مقدار برای deskew و
    گزارش کیفیت استفاده می‌شود، نه حذف قطعی تصویر.
    """

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=100,
        maxLineGap=10
    )

    angles = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            angle = np.degrees(
                np.arctan2(
                    y2 - y1,
                    x2 - x1
                )
            )

            if -45 < angle < 45:
                angles.append(angle)

    if len(angles) == 0:
        skew_angle = 0.0
    else:
        skew_angle = float(np.median(angles))

    abs_angle = abs(skew_angle)

    if abs_angle <= 5:
        skew_label = "0_5"
    elif abs_angle <= 15:
        skew_label = "5_15"
    elif abs_angle <= 25:
        skew_label = "15_25"
    else:
        skew_label = "gt_25"

    return skew_angle, skew_label


def edge_length(p1, p2):

    return float(
        np.linalg.norm(
            np.array(p1, dtype=np.float32)
            - np.array(p2, dtype=np.float32)
        )
    )


def order_quad_points(points):

    pts = np.array(points, dtype=np.float32)

    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)

    top_left = pts[np.argmin(sums)]
    bottom_right = pts[np.argmax(sums)]
    top_right = pts[np.argmin(diffs)]
    bottom_left = pts[np.argmax(diffs)]

    return np.array(
        [
            top_left,
            top_right,
            bottom_right,
            bottom_left
        ],
        dtype=np.float32
    )


def resize_for_document_detection(gray):

    h, w = gray.shape
    max_dim = max(h, w)

    if max_dim <= DOCUMENT_DETECTION_MAX_DIM:
        return gray.copy(), 1.0

    scale = DOCUMENT_DETECTION_MAX_DIM / max_dim

    resized = cv2.resize(
        gray,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


def approx_contour_as_quad(contour):

    perimeter = cv2.arcLength(contour, True)

    for epsilon_ratio in (0.015, 0.025, 0.04, 0.06):
        approx = cv2.approxPolyDP(
            contour,
            epsilon_ratio * perimeter,
            True
        )

        if len(approx) == 4:
            return approx.reshape(4, 2)

    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)

    for epsilon_ratio in (0.025, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(
            hull,
            epsilon_ratio * hull_perimeter,
            True
        )

        if len(approx) == 4:
            return approx.reshape(4, 2)

    return None


def polygon_area(points):

    pts = np.array(points, dtype=np.float32)
    x = pts[:, 0]
    y = pts[:, 1]

    return float(
        0.5 * abs(
            np.dot(x, np.roll(y, -1))
            - np.dot(y, np.roll(x, -1))
        )
    )


def quad_bbox_metrics(quad, image_width, image_height):

    x_values = quad[:, 0]
    y_values = quad[:, 1]

    x_min = float(np.min(x_values))
    y_min = float(np.min(y_values))
    x_max = float(np.max(x_values))
    y_max = float(np.max(y_values))

    bbox_width_ratio = (x_max - x_min) / max(image_width, 1)
    bbox_height_ratio = (y_max - y_min) / max(image_height, 1)

    margin_ratio = max(
        x_min / max(image_width, 1),
        y_min / max(image_height, 1),
        (image_width - x_max) / max(image_width, 1),
        (image_height - y_max) / max(image_height, 1)
    )

    return bbox_width_ratio, bbox_height_ratio, margin_ratio


def is_document_quad_candidate(quad, image_width, image_height):

    image_area = image_width * image_height
    area_ratio = polygon_area(quad) / max(image_area, 1)

    bbox_width_ratio, bbox_height_ratio, margin_ratio = (
        quad_bbox_metrics(
            quad,
            image_width,
            image_height
        )
    )

    near_image_bounds = margin_ratio <= DOCUMENT_BOUNDS_MARGIN_RATIO

    if near_image_bounds:
        return True, area_ratio

    if area_ratio < DOCUMENT_MIN_AREA_RATIO:
        return False, area_ratio

    if bbox_width_ratio < DOCUMENT_MIN_WIDTH_RATIO:
        return False, area_ratio

    if bbox_height_ratio < DOCUMENT_MIN_HEIGHT_RATIO:
        return False, area_ratio

    return True, area_ratio


def find_document_quad(gray):
    """Find an approximate document quadrilateral for perspective analysis.

    یافتن چهارضلعی تقریبی سند برای تحلیل پرسپکتیو. اگر سند پیدا نشود،
    کل تصویر به عنوان محدوده سند در نظر گرفته می‌شود.
    """

    original_h, original_w = gray.shape
    image_area = original_h * original_w
    min_area = image_area * DOCUMENT_MIN_AREA_RATIO

    small_gray, scale = resize_for_document_detection(gray)

    blur = cv2.GaussianBlur(small_gray, (5, 5), 0)

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    edges = cv2.dilate(
        edges,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    for contour in contours:
        contour_area = cv2.contourArea(contour) / (scale * scale)

        if contour_area < min_area:
            continue

        quad = approx_contour_as_quad(contour)

        if quad is None:
            continue

        quad = quad / scale
        ordered_quad = order_quad_points(quad)

        is_valid, area_ratio = is_document_quad_candidate(
            ordered_quad,
            original_w,
            original_h
        )

        if not is_valid:
            continue

        return ordered_quad, float(area_ratio), "contour"

    fallback_quad = np.array(
        [
            [0, 0],
            [original_w - 1, 0],
            [original_w - 1, original_h - 1],
            [0, original_h - 1]
        ],
        dtype=np.float32
    )

    return fallback_quad, 1.0, "scan_like_image_bounds"


def angle_proxy_from_opposite_edges(edge_a, edge_b):

    max_edge = max(edge_a, edge_b, 1e-6)
    min_edge = min(edge_a, edge_b)
    ratio = np.clip(min_edge / max_edge, 0.0, 1.0)

    return float(np.degrees(np.arccos(ratio))), float(ratio)


def label_capture_angle(angle):

    if angle <= CAPTURE_ANGLE_LOW_THRESHOLD:
        return "0_5"
    if angle <= CAPTURE_ANGLE_MEDIUM_THRESHOLD:
        return "5_15"
    if angle <= CAPTURE_ANGLE_HIGH_THRESHOLD:
        return "15_25"

    return "gt_25"


def is_scan_like_capture(
        document_area_ratio,
        top_bottom_ratio,
        left_right_ratio,
        detection_method
):

    if detection_method == "scan_like_image_bounds":
        return True

    edge_ratio = min(
        top_bottom_ratio,
        left_right_ratio
    )

    return (
        document_area_ratio >= DOCUMENT_SCAN_LIKE_AREA_RATIO
        and edge_ratio >= DOCUMENT_SCAN_LIKE_EDGE_RATIO
    )


def scan_like_capture_features(detection_method):

    return {
        "capture_angle_estimate":
            0.0,

        "capture_angle_label":
            "0_5",

        "capture_angle_axis":
            "none",

        "perspective_vertical_angle":
            0.0,

        "perspective_horizontal_angle":
            0.0,

        "perspective_top_bottom_ratio":
            1.0,

        "perspective_left_right_ratio":
            1.0,

        "document_area_ratio":
            1.0,

        "document_detection_method":
            detection_method
    }


def estimate_capture_angle(gray, capture_device=None):
    """Estimate perspective/capture angle from opposite document edges.

    This is a proxy for perspective distortion, not a calibrated camera angle.

    تخمین زاویه ثبت تصویر از اختلاف طول اضلاع مقابل سند. این عدد زاویه
    فیزیکی دقیق دوربین نیست، بلکه شاخصی برای اعوجاج پرسپکتیو است.
    """

    if capture_device == "scanner":
        return scan_like_capture_features(
            "scan_like_device_metadata"
        )

    quad, document_area_ratio, detection_method = (
        find_document_quad(gray)
    )

    top_left, top_right, bottom_right, bottom_left = quad

    top_len = edge_length(top_left, top_right)
    bottom_len = edge_length(bottom_left, bottom_right)
    left_len = edge_length(top_left, bottom_left)
    right_len = edge_length(top_right, bottom_right)

    vertical_angle, top_bottom_ratio = (
        angle_proxy_from_opposite_edges(
            top_len,
            bottom_len
        )
    )

    horizontal_angle, left_right_ratio = (
        angle_proxy_from_opposite_edges(
            left_len,
            right_len
        )
    )

    if vertical_angle >= horizontal_angle:
        dominant_axis = "vertical_tilt"
        capture_angle = vertical_angle
    else:
        dominant_axis = "horizontal_tilt"
        capture_angle = horizontal_angle

    if capture_angle <= CAPTURE_ANGLE_LOW_THRESHOLD:
        dominant_axis = "none"

    if is_scan_like_capture(
            document_area_ratio,
            top_bottom_ratio,
            left_right_ratio,
            detection_method
    ):
        return scan_like_capture_features("scan_like")

    return {
        "capture_angle_estimate":
            capture_angle,

        "capture_angle_label":
            label_capture_angle(capture_angle),

        "capture_angle_axis":
            dominant_axis,

        "perspective_vertical_angle":
            vertical_angle,

        "perspective_horizontal_angle":
            horizontal_angle,

        "perspective_top_bottom_ratio":
            top_bottom_ratio,

        "perspective_left_right_ratio":
            left_right_ratio,

        "document_area_ratio":
            document_area_ratio,

        "document_detection_method":
            detection_method
    }


# ==========================================================
# REPORTS
# ==========================================================

def count_values(df, column, empty_label="none"):
    """Count labels while keeping empty/failed values explicit.

    شمارش لیبل‌ها با نگه داشتن مقدارهای خالی به صورت explicit.
    """
    if column not in df:
        return {}

    values = (
        df[column]
        .fillna(empty_label)
        .replace("", empty_label)
    )

    return values.value_counts().to_dict()


def numeric_stats(series):
    """Return safe min/mean/max stats for numeric report fields.

    تولید آمار امن برای فیلدهای عددی، حتی اگر همه مقدارها خالی باشند.
    """
    if series is None:
        return {
            "min": None,
            "mean": None,
            "max": None
        }

    numeric_series = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if numeric_series.empty:
        return {
            "min": None,
            "mean": None,
            "max": None
        }

    return {
        "min": round(float(numeric_series.min()), 2),
        "mean": round(float(numeric_series.mean()), 2),
        "max": round(float(numeric_series.max()), 2)
    }


def create_histogram(series, title, filename):
    """Create a histogram from numeric values and tolerate empty columns.

    ساخت نمودار هیستوگرام از مقدارهای عددی؛ اگر داده عددی نبود، خروجی
    خالی اما قابل خواندن تولید می‌شود.
    """
    if series is None:
        numeric_series = pd.Series(dtype=float)
    else:
        numeric_series = pd.to_numeric(
            series,
            errors="coerce"
        ).dropna()

    plt.figure(figsize=(8, 5))

    if numeric_series.empty:
        plt.text(
            0.5,
            0.5,
            "No numeric data",
            ha="center",
            va="center"
        )
    else:
        plt.hist(numeric_series, bins=30)

    plt.title(title)
    plt.xlabel(title)
    plt.ylabel("Count")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_REPORTS_DIR,
            filename
        )
    )

    plt.close()


def create_summary(df):
    """Create aggregate JSON summary from the per-image CSV rows.

    تولید گزارش خلاصه JSON از ردیف‌های CSV هر تصویر.
    """
    summary = {
        "total_images": int(len(df)),
        "csv_column_descriptions": CSV_COLUMN_DESCRIPTIONS,
        "quality_status_descriptions": QUALITY_STATUS_DESCRIPTIONS,
        "usable_policy":
            "usable=1 for usable and review_required; usable=0 only for rejected",

        "capture_device_distribution":
            count_values(df, "capture_device"),

        "lighting_distribution":
            count_values(df, "lighting_label"),

        "blur_distribution":
            count_values(df, "blur_label"),

        "noise_distribution":
            count_values(df, "noise_label"),

        "skew_distribution":
            count_values(df, "skew_label"),

        "capture_angle_distribution":
            count_values(df, "capture_angle_label"),

        "capture_angle_axis_distribution":
            count_values(df, "capture_angle_axis"),

        "document_detection_method_distribution":
            count_values(df, "document_detection_method"),

        "quality_status_distribution":
            count_values(df, "quality_status"),

        "quality_flags_distribution":
            count_values(df, "quality_flags"),

        "usable_distribution":
            count_values(df, "usable"),

        "failure_reason_distribution":
            count_values(df, "failure_reason"),

        "processing_time_ms":
            numeric_stats(df.get("processing_time_ms"))
    }

    with open(
        os.path.join(
            OUTPUT_METADATA_DIR,
            "summary_report.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4
        )


# ==========================================================
# MAIN
# ==========================================================

def is_usable_status(quality_status):
    """Return the final binary usable value for CSV.

    مقدار نهایی ستون usable را بر اساس status برمی‌گرداند.
    review_required همچنان usable است.
    """
    return quality_status in USABLE_QUALITY_STATUSES


def determine_quality_status(
        lighting_label,
        skew_angle,
        blur_score,
        blur_label,
        noise_snr,
        noise_label,
        capture_angle
):
    """Classify an image into usable, review_required, or rejected.

    English:
        - rejected: only severe blur/noise or processing failures.
        - review_required: usable image with quality flags for reporting.
        - usable: no important quality flags detected.

    فارسی:
        - rejected: فقط برای تاری/نویز شدید یا خطای پردازش.
        - review_required: تصویر قابل استفاده است، اما برای گزارش کیفیت
          نیازمند بازبینی یا پیش‌پردازش علامت‌گذاری می‌شود.
        - usable: مشکل مهمی در شاخص‌های کیفیت دیده نشده است.
    """

    flags = []
    rejected = False

    if blur_score < REJECT_BLUR_SCORE:
        flags.append("severe_blur")
        rejected = True
    elif blur_label == "blurred":
        flags.append("blurred")

    if noise_snr < 15:
        flags.append("severe_noise")
        rejected = True
    elif noise_label == "high_noise" or noise_snr < REVIEW_NOISE_SNR:
        flags.append("high_noise")

    if lighting_label in ["dark", "uneven"]:
        flags.append(f"lighting_{lighting_label}")

    if abs(skew_angle) > REVIEW_SKEW_ANGLE:
        flags.append("high_skew")

    if capture_angle > REVIEW_CAPTURE_ANGLE:
        flags.append("high_capture_angle")

    if rejected:
        status = QUALITY_REJECTED
    elif flags:
        status = QUALITY_REVIEW_REQUIRED
    else:
        status = QUALITY_USABLE

    return status, "|".join(flags)


def create_failed_row(path, failure_reason, processing_time_ms):
    """Create a CSV-compatible row for images that could not be processed.

    ساخت ردیف سازگار با CSV برای تصویری که پردازش آن شکست خورده است.
    """

    filename = os.path.basename(path)
    capture_device = get_capture_device(path)

    return {
        "file_name": filename,
        "relative_path": path,
        "capture_device": capture_device,
        "width": None,
        "height": None,
        "resolution": None,
        "analysis_width": None,
        "analysis_height": None,
        "analysis_resolution": None,
        "analysis_scale": None,
        "file_size_kb": round(os.path.getsize(path) / 1024, 2)
        if os.path.exists(path) else None,
        "brightness_mean": None,
        "brightness_std": None,
        "lighting_label": None,
        "skew_angle": None,
        "skew_label": None,
        "capture_angle_estimate": None,
        "capture_angle_label": None,
        "capture_angle_axis": None,
        "perspective_vertical_angle": None,
        "perspective_horizontal_angle": None,
        "perspective_top_bottom_ratio": None,
        "perspective_left_right_ratio": None,
        "document_area_ratio": None,
        "document_detection_method": None,
        "blur_score": None,
        "blur_label": None,
        "noise_snr": None,
        "noise_label": None,
        "quality_status": QUALITY_REJECTED,
        "quality_flags": "processing_failed",
        "usable": 0,
        "failure_reason": failure_reason,
        "processing_time_ms": round(processing_time_ms, 2)
    }


def process_image(path):
    started_at = time.perf_counter()

    try:
        image = read_image_unicode(path)

        if image is None:
            logging.warning(
                f"Unreadable image: {path}"
            )
            elapsed_ms = (
                time.perf_counter() - started_at
            ) * 1000

            return create_failed_row(
                path,
                "unreadable_image",
                elapsed_ms
            )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        h, w = gray.shape
        filename = os.path.basename(path)
        capture_device = get_capture_device(path)

        analysis_gray, analysis_w, analysis_h, analysis_scale = (
            normalize_gray_for_analysis(gray)
        )

        brightness_mean, brightness_std, lighting_label = (
            estimate_brightness(analysis_gray)
        )

        blur_score, blur_label = (
            estimate_blur(analysis_gray)
        )

        noise_snr, noise_label = (
            estimate_noise(analysis_gray)
        )

        skew_angle, skew_label = (
            estimate_skew(analysis_gray)
        )

        capture_angle_features = (
            estimate_capture_angle(
                analysis_gray,
                capture_device
            )
        )

        quality_status, quality_flags = determine_quality_status(
            lighting_label,
            skew_angle,
            blur_score,
            blur_label,
            noise_snr,
            noise_label,
            capture_angle_features["capture_angle_estimate"]
        )

        elapsed_ms = (
            time.perf_counter() - started_at
        ) * 1000

        file_size_kb = round(
            os.path.getsize(path) / 1024,
            2
        )

        return {
            "file_name":
                filename,

            "relative_path":
                path,

            "capture_device":
                capture_device,

            "width":
                w,

            "height":
                h,

            "resolution":
                f"{w}x{h}",

            "analysis_width":
                analysis_w,

            "analysis_height":
                analysis_h,

            "analysis_resolution":
                f"{analysis_w}x{analysis_h}",

            "analysis_scale":
                round(analysis_scale, 4),

            "file_size_kb":
                file_size_kb,

            "brightness_mean":
                round(brightness_mean, 2),

            "brightness_std":
                round(brightness_std, 2),

            "lighting_label":
                lighting_label,

            "skew_angle":
                round(skew_angle, 2),

            "skew_label":
                skew_label,

            "capture_angle_estimate":
                round(
                    capture_angle_features[
                        "capture_angle_estimate"
                    ],
                    2
                ),

            "capture_angle_label":
                capture_angle_features[
                    "capture_angle_label"
                ],

            "capture_angle_axis":
                capture_angle_features[
                    "capture_angle_axis"
                ],

            "perspective_vertical_angle":
                round(
                    capture_angle_features[
                        "perspective_vertical_angle"
                    ],
                    2
                ),

            "perspective_horizontal_angle":
                round(
                    capture_angle_features[
                        "perspective_horizontal_angle"
                    ],
                    2
                ),

            "perspective_top_bottom_ratio":
                round(
                    capture_angle_features[
                        "perspective_top_bottom_ratio"
                    ],
                    4
                ),

            "perspective_left_right_ratio":
                round(
                    capture_angle_features[
                        "perspective_left_right_ratio"
                    ],
                    4
                ),

            "document_area_ratio":
                round(
                    capture_angle_features[
                        "document_area_ratio"
                    ],
                    4
                ),

            "document_detection_method":
                capture_angle_features[
                    "document_detection_method"
                ],

            "blur_score":
                round(blur_score, 2),

            "blur_label":
                blur_label,

            "noise_snr":
                round(noise_snr, 2),

            "noise_label":
                noise_label,

            "quality_status":
                quality_status,

            "quality_flags":
                quality_flags,

            # Review-required images are still usable for Phase-1 analysis.
            "usable":
                1 if is_usable_status(quality_status) else 0,

            "failure_reason":
                "",

            "processing_time_ms":
                round(elapsed_ms, 2)
        }

    except Exception as e:
        logging.exception(
            f"Error processing {path}: {e}"
        )
        elapsed_ms = (
            time.perf_counter() - started_at
        ) * 1000

        return create_failed_row(
            path,
            "processing_exception",
            elapsed_ms
        )


async def process_image_async(path, executor, semaphore):

    async with semaphore:
        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(
            executor,
            process_image,
            path
        )


async def analyze_images_async(image_files):

    if not image_files:
        return []

    worker_count = min(MAX_WORKERS, len(image_files))
    semaphore = asyncio.Semaphore(worker_count)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        tasks = [
            asyncio.create_task(
                process_image_async(
                    path,
                    executor,
                    semaphore
                )
            )
            for path in image_files
        ]

        rows = []

        for task in tqdm(
                asyncio.as_completed(tasks),
                total=len(tasks)
        ):
            row = await task

            if row is not None:
                rows.append(row)

    rows.sort(key=lambda item: item["relative_path"])

    return rows


def main():

    setup_directories()
    setup_logging()

    image_files = get_all_images(RAW_FOLDER)

    print(f"Found {len(image_files)} images")
    print(f"Using {min(MAX_WORKERS, max(1, len(image_files)))} async workers")

    rows = asyncio.run(
        analyze_images_async(image_files)
    )

    df = pd.DataFrame(rows)

    if df.empty:
        print("No images were analyzed. Check RAW_FOLDER and file extensions.")
        return

    csv_path = os.path.join(
        OUTPUT_METADATA_DIR,
        "dataset_analysis.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    create_histogram(
        df.get("brightness_mean"),
        "Brightness Distribution",
        "brightness_histogram.png"
    )

    create_histogram(
        df.get("blur_score"),
        "Blur Distribution",
        "blur_histogram.png"
    )

    create_histogram(
        df.get("noise_snr"),
        "Noise SNR Distribution",
        "noise_histogram.png"
    )

    create_histogram(
        df.get("skew_angle"),
        "Skew Angle Distribution",
        "skew_histogram.png"
    )

    create_histogram(
        df.get("capture_angle_estimate"),
        "Capture Angle Distribution",
        "capture_angle_histogram.png"
    )

    create_summary(df)

    print("Done!")
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
