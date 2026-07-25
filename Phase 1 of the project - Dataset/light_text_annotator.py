"""
light_text_annotator.py

Phase-1 light annotation tool for invoice text regions.

Purpose:
- Select at most 20% of the raw dataset by default.
- Keep that selection reproducible while spreading it across each data group.
- Manually mark coarse text regions with bounding boxes.
- Save annotations for preprocessing evaluation only, not OCR/HTR training.
- Export JSON, CSV, and a summary report.

Controls in annotation window:
- Drag mouse: add a text-region bounding box
- u: undo last box
- c: clear boxes for current image
- s or n: save current image and go next
- k: mark current image as skipped and go next
- r: mark current image as rejected/out of scope and go next
- q or Esc: save and quit

فارسی:
- این فایل منطق انتخاب نمونه، ادغام وضعیت‌های قبلی و ذخیرهٔ ناحیه‌های متنی را
  برای ارزیابی پیش‌پردازش فاز یک پیاده‌سازی می‌کند؛ خروجی آن دادهٔ آموزش OCR نیست.
- CSV/JSON موجود حفظ و با انتخاب‌های جدید ادغام می‌شود و مسیر ``source_path``
  مرجع اتصال هر برچسب به تصویر اصلی است.
- تصاویر Scan مستقیماً از فایل اصلی نمایش داده می‌شوند. تصاویر Mobile فقط در
  صورت وجود خروجی معتبر اصلاح پرسپکتیو می‌توانند از نمای موقت استفاده کنند.
- ابزار هیچ تصویر اصلی را حذف، جابه‌جا یا بازنویسی نمی‌کند.
- نمونه‌گیری با Seed ثابت انجام می‌شود، اما هر گروه به بازه‌های مساوی تقسیم
  می‌شود تا انتخاب‌ها در کل پوشه پراکنده باشند و روی چند فایل نزدیک متمرکز نشوند.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


RAW_FOLDER = r"./raw-picture"
OUTPUT_ANNOTATION_DIR = "annotations"
ANNOTATION_JSON = "light_text_regions.json"
ANNOTATION_CSV = "light_text_regions.csv"
SUMMARY_JSON = "light_text_regions_summary.json"

BASE_DIR = Path(__file__).resolve().parent
DATASET_METADATA_CSV = BASE_DIR / "metadata" / "dataset_analysis.csv"
PERSPECTIVE_LABELS_CSV = (
    BASE_DIR / "prespective-model" / "dataset" / "labels.csv"
)
MOBILE_IMAGE_ROOT = BASE_DIR / "raw-picture" / "Mobile"

MAX_PHASE1_SAMPLE_RATIO = 0.20
DEFAULT_SAMPLE_RATIO = 0.20
SAMPLING_STRATEGY = "group_balanced_stratified_random_v2"
PERSPECTIVE_LABEL_MODEL = "MODEL"
PERSPECTIVE_LABEL_ORIGINAL = "ORIGINAL IMAGE"
PERSPECTIVE_LABEL_MANUAL = "Manual perspective"
PERSPECTIVE_LABEL_VALUES = (
    PERSPECTIVE_LABEL_MODEL,
    PERSPECTIVE_LABEL_ORIGINAL,
    PERSPECTIVE_LABEL_MANUAL,
)
DEFAULT_DISPLAY_MAX_WIDTH = 1400
DEFAULT_DISPLAY_MAX_HEIGHT = 900

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}


def ensure_output_dir(output_dir):
    """Handle ensure output dir for this workflow.

    فارسی: عملیات «ensure output dir» را در این گردش‌کار انجام می‌دهد.
    """
    os.makedirs(output_dir, exist_ok=True)


def normalize_path(path):
    """Normalize path for this workflow.

    فارسی: عملیات نرمال‌سازی «path» را در این گردش‌کار انجام می‌دهد.
    """
    return Path(path).as_posix()


def perspective_label_from_processing_mode(processing_mode):
    """Map the technical processing branch to the user-facing image label.

    فارسی: شاخهٔ فنی پردازش را به لیبل قابل‌نمایش نوع پرسپکتیو تبدیل می‌کند.
    """
    if processing_mode == "manual_perspective":
        return PERSPECTIVE_LABEL_MANUAL
    if processing_mode == "mobile_perspective_model":
        return PERSPECTIVE_LABEL_MODEL
    return PERSPECTIVE_LABEL_ORIGINAL


def normalize_manual_perspective_points(points):
    """Return exactly four numeric manual corner points or an empty list.

    فارسی: فقط چهار نقطهٔ دستی معتبر و عددی را برمی‌گرداند؛ در غیر این صورت
    فهرست خالی تولید می‌شود تا دادهٔ ناقص به‌عنوان پرسپکتیو دستی ثبت نشود.
    """
    if not isinstance(points, (list, tuple)) or len(points) != 4:
        return []
    normalized = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return []
        try:
            normalized.append([float(point[0]), float(point[1])])
        except (TypeError, ValueError):
            return []
    return normalized


def ensure_perspective_annotation_metadata(item):
    """Attach a perspective label and valid manual points to one item.

    فارسی: لیبل نوع پرسپکتیو و در حالت دستی چهار نقطهٔ معتبر را به آیتم متصل
    می‌کند. نقاط مدل هرگز به‌اشتباه به‌عنوان نقاط دستی ذخیره نمی‌شوند.
    """
    processing_mode = item.get("processing_mode", "original")
    label = perspective_label_from_processing_mode(processing_mode)
    item["perspective_label"] = label
    if label == PERSPECTIVE_LABEL_MANUAL:
        points = item.get("manual_perspective_points")
        if not points:
            points = item.get("perspective_quad")
        item["manual_perspective_points"] = (
            normalize_manual_perspective_points(points)
        )
    else:
        item["manual_perspective_points"] = []
    return item


def canonical_path(path, base_dir=None):
    """Handle canonical path for this workflow.

    فارسی: عملیات «canonical path» را در این گردش‌کار انجام می‌دهد.
    """
    path_obj = Path(path)

    if not path_obj.is_absolute() and base_dir is not None:
        path_obj = Path(base_dir) / path_obj

    return str(path_obj.resolve()).casefold()


def load_rejected_image_paths(metadata_csv=DATASET_METADATA_CSV):
    """Load rejected image paths for this workflow.

    فارسی: عملیات بارگذاری «rejected image paths» را در این گردش‌کار انجام می‌دهد.
    """
    rejected = set()
    metadata_path = Path(metadata_csv)

    if not metadata_path.exists():
        return rejected

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            status = (row.get("quality_status") or "").strip().lower()
            usable = (row.get("usable") or "").strip().lower()
            if status != "rejected" and usable not in {"0", "false"}:
                continue

            relative_path = row.get("relative_path")
            if relative_path:
                rejected.add(canonical_path(relative_path, BASE_DIR))

    return rejected


def load_perspective_labeled_image_paths(labels_csv=PERSPECTIVE_LABELS_CSV):
    """Load perspective labeled image paths for this workflow.

    فارسی: عملیات بارگذاری «perspective labeled image paths» را در این گردش‌کار انجام می‌دهد.
    """
    labeled = set()
    labels_path = Path(labels_csv)

    if not labels_path.exists():
        return labeled

    with labels_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            image_path = row.get("image_path")
            points = (row.get("points") or "").strip()
            if image_path and points:
                labeled.add(canonical_path(image_path))

    return labeled


def filter_phase1_text_label_images(image_files):
    """Keep quality-approved images and require perspective labels for Mobile."""
    rejected_paths = load_rejected_image_paths()
    perspective_paths = load_perspective_labeled_image_paths()
    mobile_root = canonical_path(MOBILE_IMAGE_ROOT).rstrip("\\/")

    eligible = []
    stats = {
        "input_images": len(image_files),
        "eligible_images": 0,
        "excluded_images": 0,
        "rejected_quality": 0,
        "mobile_without_perspective_label": 0,
        "excluded_by_both_rules": 0,
    }

    for path in image_files:
        key = canonical_path(path)
        is_rejected = key in rejected_paths
        is_mobile = key.startswith(mobile_root + "\\")
        missing_perspective_label = is_mobile and key not in perspective_paths

        if is_rejected:
            stats["rejected_quality"] += 1
        if missing_perspective_label:
            stats["mobile_without_perspective_label"] += 1
        if is_rejected and missing_perspective_label:
            stats["excluded_by_both_rules"] += 1

        if is_rejected or missing_perspective_label:
            continue

        eligible.append(path)

    stats["eligible_images"] = len(eligible)
    stats["excluded_images"] = len(image_files) - len(eligible)
    return eligible, stats


def get_all_images(folder):
    """Return all images for this workflow.

    فارسی: عملیات دریافت «all images» را در این گردش‌کار انجام می‌دهد.
    """
    image_files = []

    for path in Path(folder).rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            image_files.append(str(path))

    image_files.sort(key=lambda item: normalize_path(item).lower())

    return image_files


def get_group_name(path):
    """Return group name for this workflow.

    فارسی: عملیات دریافت «group name» را در این گردش‌کار انجام می‌دهد.
    """
    path_obj = Path(path)
    parent_parts = list(path_obj.parent.parts)

    if len(parent_parts) >= 2:
        # Keep capture device and text type balanced separately.
        # Examples: Mobile/Typed, Mobile/Handwritten, scan/Typed.
        return normalize_path(
            Path(parent_parts[-2]) / parent_parts[-1]
        )

    if parent_parts:
        return parent_parts[-1]

    return "ungrouped"


def stable_image_id(relative_path):
    """Handle stable image id for this workflow.

    فارسی: عملیات «stable image id» را در این گردش‌کار انجام می‌دهد.
    """
    return hashlib.sha1(
        normalize_path(relative_path).encode("utf-8")
    ).hexdigest()[:16]


def read_image_unicode(path):
    """Read images from Persian/Unicode Windows paths.

    cv2.imread can fail on Persian filenames. np.fromfile + imdecode keeps
    path handling in Python and works with the dataset's Persian digits.
    """
    data = np.fromfile(path, dtype=np.uint8)

    if data.size == 0:
        return None

    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resize_for_display(image, max_width, max_height):
    """Resize for display for this workflow.

    فارسی: عملیات تغییر اندازه «for display» را در این گردش‌کار انجام می‌دهد.
    """
    h, w = image.shape[:2]

    scale = min(
        max_width / max(w, 1),
        max_height / max(h, 1),
        1.0
    )

    if scale >= 1.0:
        return image.copy(), 1.0

    display_w = max(1, int(round(w * scale)))
    display_h = max(1, int(round(h * scale)))

    display_image = cv2.resize(
        image,
        (display_w, display_h),
        interpolation=cv2.INTER_AREA
    )

    return display_image, scale


def stable_group_random(seed, group_name):
    """Return a reproducible RNG isolated to one dataset group.

    Adding files to another group does not change this group's random stream.

    فارسی: مولد تصادفی ثابت و مستقل هر گروه را می‌سازد؛ تغییر گروه دیگر، انتخاب
    این گروه را بی‌دلیل جابه‌جا نمی‌کند.
    """
    digest = hashlib.sha256(
        f"{seed}\0{group_name}".encode("utf-8")
    ).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def stratified_random_sample(group_files, sample_count, seed, group_name):
    """Choose one deterministic random item from each ordered stratum.

    The sorted group is divided into equal consecutive regions. One item is
    chosen from the inner part of every region, producing random-looking but
    well-spread and fully reproducible selections.

    فارسی: فهرست مرتب هر گروه به بازه‌های مساوی تقسیم می‌شود و از بخش میانی هر
    بازه یک تصویر تصادفیِ ثابت انتخاب می‌شود؛ نتیجه هم پراکنده است و هم تکرارپذیر.
    """
    ordered_files = sorted(
        group_files,
        key=lambda item: normalize_path(item).casefold(),
    )
    if sample_count <= 0:
        return []
    if sample_count >= len(ordered_files):
        return ordered_files

    rng = stable_group_random(seed, group_name)
    selected = []
    total_count = len(ordered_files)
    for stratum_index in range(sample_count):
        start = math.floor(stratum_index * total_count / sample_count)
        stop = math.floor((stratum_index + 1) * total_count / sample_count)
        span = max(1, stop - start)
        margin = span // 5
        candidate_start = start + margin
        candidate_stop = stop - margin
        if candidate_start >= candidate_stop:
            candidate_start = start
            candidate_stop = stop
        selected_index = rng.randrange(candidate_start, candidate_stop)
        selected.append(ordered_files[selected_index])
    return selected


def balanced_sample(image_files, sample_ratio, seed):
    """Select a fixed, group-balanced, spatially dispersed random sample.

    فارسی: نمونه‌ای ثابت، متوازن میان گروه‌ها و پراکنده در سراسر فهرست تصاویر
    انتخاب می‌کند؛ Seed یکسان همیشه دقیقاً همان خروجی را تولید می‌کند.
    """
    if sample_ratio <= 0:
        return []

    if sample_ratio > MAX_PHASE1_SAMPLE_RATIO:
        raise ValueError(
            "sample_ratio must be <= 0.20 for Phase-1 light annotation"
        )

    target_count = int(math.floor(len(image_files) * sample_ratio))

    if len(image_files) > 0 and target_count == 0:
        target_count = 1

    groups = {}

    for path in image_files:
        groups.setdefault(get_group_name(path), []).append(path)

    group_counts = {}
    remainders = []

    for group_name, group_files in sorted(groups.items()):
        exact_count = len(group_files) * sample_ratio
        group_count = int(math.floor(exact_count))
        group_counts[group_name] = group_count
        tie_breaker = stable_group_random(seed, group_name).random()
        remainders.append(
            (
                exact_count - group_count,
                tie_breaker,
                group_name,
            )
        )

    remaining_slots = target_count - sum(group_counts.values())

    for _, _, group_name in sorted(remainders, reverse=True):
        if remaining_slots <= 0:
            break
        if group_counts[group_name] < len(groups[group_name]):
            group_counts[group_name] += 1
            remaining_slots -= 1

    selected = []
    for group_name, group_files in sorted(groups.items()):
        selected.extend(
            stratified_random_sample(
                group_files,
                group_counts[group_name],
                seed,
                group_name,
            )
        )

    selected = selected[:target_count]
    selected.sort(key=lambda item: normalize_path(item).lower())

    return selected


def build_item(
        path,
        raw_folder,
        source_path=None,
        relative_path=None,
        group_name=None,
        file_name=None,
        processing_mode="original",
        temporary_image=False,
        perspective_quad=None,
        manual_perspective_points=None,
        perspective_review_decision=None,
):
    """Build item for this workflow.

    فارسی: عملیات ساخت «item» را در این گردش‌کار انجام می‌دهد.
    """
    if relative_path is None:
        relative_path = os.path.relpath(path, raw_folder)
    relative_path = normalize_path(relative_path)

    image = read_image_unicode(path)

    if image is None:
        width = None
        height = None
    else:
        height, width = image.shape[:2]

    stable_source = source_path or relative_path
    item = {
        "image_id": stable_image_id(normalize_path(stable_source)),
        "file_name": file_name or os.path.basename(path),
        "relative_path": relative_path,
        "image_path": normalize_path(path),
        "source_path": normalize_path(source_path) if source_path else "",
        "processing_mode": processing_mode,
        "perspective_quad": perspective_quad,
        "manual_perspective_points": manual_perspective_points or [],
        "perspective_review_decision": perspective_review_decision,
        "temporary_image": bool(temporary_image),
        "group_name": group_name or get_group_name(source_path or path),
        "width": width,
        "height": height,
        "status": "unlabeled",
        "boxes": [],
        "notes": ""
    }
    return ensure_perspective_annotation_metadata(item)


def load_annotation_file(path):
    """Load annotations and recover a complete interrupted-save candidate.

    If an IDE stop happened after a complete ``.tmp`` JSON was written but
    before the final commit, the newer valid candidate is promoted first.

    فارسی: اگر توقف IDE بعد از تکمیل JSON موقت و پیش از جایگزینی نهایی رخ داده
    باشد، نسخهٔ موقت معتبر و جدیدتر ابتدا بازیابی می‌شود.
    """
    temporary_path = f"{path}.tmp"
    if os.path.exists(temporary_path):
        try:
            with open(temporary_path, "r", encoding="utf-8") as file:
                temporary_payload = json.load(file)
            main_mtime = os.path.getmtime(path) if os.path.exists(path) else -1
            if os.path.getmtime(temporary_path) >= main_mtime:
                os.replace(temporary_path, path)
                return temporary_payload
        except (OSError, json.JSONDecodeError):
            pass

    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def merge_existing_items(items, existing_data):
    """Merge a new selection without invalidating existing text-box geometry.

    Display geometry (perspective mode, quad, image size, and display path)
    is part of the coordinate system in which saved boxes were drawn.  Once an
    item has boxes, a later pipeline run must not silently replace that
    coordinate system while retaining the old box coordinates.  Identity and
    source metadata may still be refreshed.  Unlabeled items can safely adopt
    the newly prepared display metadata.

    فارسی: انتخاب جدید را بدون خراب‌کردن هندسهٔ کادرهای ذخیره‌شده ادغام می‌کند.
    پس از ثبت کادر، نوع پرسپکتیو، چهار نقطه، ابعاد و مسیر تصویر نمایشی جزئی از
    دستگاه مختصات لیبل هستند و اجرای بعدی نباید آن‌ها را بدون تبدیل کادرها
    بازنویسی کند. اطلاعات هویتی منبع به‌روزرسانی می‌شوند و فقط تصاویر بدون کادر
    می‌توانند هندسهٔ نمایشی اجرای جدید را بپذیرند.
    """
    if not existing_data:
        return items

    existing_items = existing_data.get("items", [])
    existing_by_id = {
        item.get("image_id"): item
        for item in existing_items
        if item.get("image_id")
    }
    existing_by_path = {
        item.get("relative_path"): item
        for item in existing_items
        if item.get("relative_path")
    }

    merged = []

    for item in items:
        # Prefer the source-derived stable ID. The relative display path may
        # change between temporary perspective runs.
        # فارسی: ابتدا شناسهٔ پایدار منبع بررسی می‌شود؛ چون مسیر فایل موقت ممکن
        # است بین دو اجرای پایپ‌لاین تغییر کند.
        existing_item = existing_by_id.get(item.get("image_id"))
        if existing_item is None:
            existing_item = existing_by_path.get(item["relative_path"])

        if existing_item:
            # Source identity is safe to refresh even after annotation.
            # فارسی: اطلاعات هویتی منبع مستقل از هندسهٔ کادر است.
            for key in (
                "file_name",
                "relative_path",
                "source_path",
                "group_name",
            ):
                existing_item[key] = item.get(key)

            # Display metadata may be refreshed only before any boxes exist.
            # Otherwise old absolute coordinates would be attached to a new
            # perspective image or image size.
            # فارسی: هندسهٔ نمایش فقط پیش از رسم نخستین کادر قابل تعویض است.
            if not existing_item.get("boxes"):
                for key in (
                    "image_path",
                    "processing_mode",
                    "perspective_label",
                    "perspective_quad",
                    "manual_perspective_points",
                    "perspective_review_decision",
                    "temporary_image",
                    "width",
                    "height",
                ):
                    existing_item[key] = item.get(key)
            for key, value in item.items():
                existing_item.setdefault(key, value)
            merged.append(existing_item)
        else:
            merged.append(item)

    return merged


def build_items_from_selection(selection_json, raw_folder):
    """Build annotation items from a fixed selection JSON.

    This is optional and prevents re-sampling when a fixed Phase-1 sample
    already exists.

    ساخت آیتم‌های لیبل‌گذاری از لیست ثابت تصاویر انتخاب‌شده.
    """
    selection_data = load_annotation_file(selection_json)

    if not selection_data:
        raise FileNotFoundError(
            f"Selection JSON not found or empty: {selection_json}"
        )

    items = []
    image_files = []

    selected_entries = []

    for selected_item in selection_data.get("items", []):
        relative_path = selected_item.get("relative_path")

        if not relative_path:
            continue

        explicit_image_path = selected_item.get("image_path")
        if explicit_image_path:
            image_path = explicit_image_path
        else:
            image_path = os.path.join(
                raw_folder,
                relative_path.replace("/", os.sep)
            )
        selected_entries.append((selected_item, image_path))

    eligible_files, _ = filter_phase1_text_label_images(
        [image_path for _, image_path in selected_entries]
    )
    eligible_keys = {canonical_path(path) for path in eligible_files}

    for selected_item, image_path in selected_entries:
        if canonical_path(image_path) not in eligible_keys:
            continue

        image_files.append(image_path)
        items.append(
            build_item(
                image_path,
                raw_folder,
                source_path=selected_item.get("source_path"),
                relative_path=selected_item.get(
                    "annotation_relative_path",
                    selected_item.get("relative_path")
                ),
                group_name=selected_item.get("group_name"),
                file_name=selected_item.get("file_name"),
                processing_mode=selected_item.get(
                    "processing_mode",
                    "original"
                ),
                temporary_image=selected_item.get(
                    "temporary_image",
                    False
                ),
                perspective_quad=selected_item.get("perspective_quad"),
                manual_perspective_points=selected_item.get(
                    "manual_perspective_points"
                ),
                perspective_review_decision=selected_item.get(
                    "perspective_review_decision"
                ),
            )
        )

    return items, image_files


def box_to_json(box, image_width, image_height):
    """Handle box to json for this workflow.

    فارسی: عملیات «box to json» را در این گردش‌کار انجام می‌دهد.
    """
    x, y, w, h = box

    return {
        "label": "text_region",
        "x": int(x),
        "y": int(y),
        "width": int(w),
        "height": int(h),
        "x_norm": round(x / image_width, 6) if image_width else None,
        "y_norm": round(y / image_height, 6) if image_height else None,
        "width_norm": round(w / image_width, 6) if image_width else None,
        "height_norm": round(h / image_height, 6) if image_height else None
    }


def create_summary(items):
    """Create summary for this workflow.

    فارسی: عملیات ساخت «summary» را در این گردش‌کار انجام می‌دهد.
    """
    status_counts = {}
    group_counts = {}
    perspective_counts = {}
    total_boxes = 0

    for item in items:
        status = item.get("status", "unlabeled")
        group_name = item.get("group_name", "ungrouped")
        perspective_label = perspective_label_from_processing_mode(
            item.get("processing_mode", "original")
        )
        status_counts[status] = status_counts.get(status, 0) + 1
        group_counts[group_name] = group_counts.get(group_name, 0) + 1
        perspective_counts[perspective_label] = (
            perspective_counts.get(perspective_label, 0) + 1
        )
        total_boxes += len(item.get("boxes", []))

    annotated_count = status_counts.get("annotated", 0)

    return {
        "total_selected_images": len(items),
        "annotated_images": annotated_count,
        "total_boxes": total_boxes,
        "selected_group_distribution": group_counts,
        "perspective_label_distribution": perspective_counts,
        "status_distribution": status_counts,
        "mean_boxes_per_annotated_image": round(
            total_boxes / annotated_count,
            4
        ) if annotated_count else 0
    }


def merge_annotation_batches(items, existing_data):
    """Merge annotation batches for this workflow.

    فارسی: عملیات ادغام «annotation batches» را در این گردش‌کار انجام می‌دهد.
    """
    if not existing_data:
        return items

    merged_by_id = {
        item.get("image_id"): item
        for item in existing_data.get("items", [])
        if item.get("image_id")
    }

    for item in items:
        image_id = item.get("image_id")
        if image_id:
            merged_by_id[image_id] = item

    return sorted(
        merged_by_id.values(),
        key=lambda item: (
            normalize_path(item.get("source_path") or "").lower(),
            normalize_path(item.get("relative_path") or "").lower(),
        )
    )


def save_annotations(
        items,
        output_dir,
        raw_folder,
        sample_ratio,
        seed,
        append_existing=False
):
    """Persist annotations for this workflow.

    فارسی: عملیات ذخیره «annotations» را در این گردش‌کار انجام می‌دهد.
    """
    ensure_output_dir(output_dir)

    json_path = os.path.join(output_dir, ANNOTATION_JSON)
    csv_path = os.path.join(output_dir, ANNOTATION_CSV)
    summary_path = os.path.join(output_dir, SUMMARY_JSON)
    output_items = items

    if append_existing:
        output_items = merge_annotation_batches(
            items,
            load_annotation_file(json_path)
        )

    for item in output_items:
        ensure_perspective_annotation_metadata(item)

    summary = create_summary(output_items)

    payload = {
        "version": "1.0",
        "purpose": "phase1_light_text_region_annotation",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "raw_folder": normalize_path(raw_folder),
        "sample_ratio": sample_ratio,
        "seed": seed,
        "sampling_strategy": SAMPLING_STRATEGY,
        "label_schema": {
            "label": "text_region",
            "description": (
                "Coarse text region used only for Phase-1 preprocessing "
                "evaluation, IoU, Precision, and Recall."
            )
        },
        "perspective_label_schema": {
            "values": list(PERSPECTIVE_LABEL_VALUES),
            "manual_points_field": "manual_perspective_points",
            "manual_points_rule": (
                "Exactly four [x, y] points are stored only for "
                "Manual perspective."
            ),
        },
        "summary": summary,
        "items": output_items
    }

    json_temporary_path = f"{json_path}.tmp"
    csv_temporary_path = f"{csv_path}.tmp"
    summary_temporary_path = f"{summary_path}.tmp"

    # Each file is fully written beside its destination and then atomically
    # replaced. A forced IDE stop can therefore leave either the old complete
    # file or the new complete file, never a half-written annotation document.
    # فارسی: ابتدا فایل کامل در مسیر موقت نوشته و سپس اتمی جایگزین می‌شود تا
    # توقف ناگهانی PyCharm باعث ناقص‌شدن JSON/CSV اصلی نشود.
    with open(json_temporary_path, "w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=4
        )
    with open(csv_temporary_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "image_id",
                "relative_path",
                "source_path",
                "processing_mode",
                "temporary_image",
                "group_name",
                "file_name",
                "image_width",
                "image_height",
                "perspective_label",
                "manual_point_1_x",
                "manual_point_1_y",
                "manual_point_2_x",
                "manual_point_2_y",
                "manual_point_3_x",
                "manual_point_3_y",
                "manual_point_4_x",
                "manual_point_4_y",
                "status",
                "box_index",
                "label",
                "x",
                "y",
                "box_width",
                "box_height",
                "x_norm",
                "y_norm",
                "width_norm",
                "height_norm"
            ]
        )

        for item in output_items:
            boxes = item.get("boxes", [])
            manual_points = normalize_manual_perspective_points(
                item.get("manual_perspective_points")
            )
            manual_point_values = (
                [coordinate for point in manual_points for coordinate in point]
                if manual_points
                else [""] * 8
            )
            common_values = [
                item.get("image_id"),
                item.get("relative_path"),
                item.get("source_path", ""),
                item.get("processing_mode", "original"),
                int(bool(item.get("temporary_image", False))),
                item.get("group_name"),
                item.get("file_name"),
                item.get("width"),
                item.get("height"),
                item.get("perspective_label"),
                *manual_point_values,
                item.get("status"),
            ]

            if not boxes:
                writer.writerow(common_values + [""] * 10)
                continue

            for index, box in enumerate(boxes, start=1):
                writer.writerow(
                    common_values + [
                        index,
                        box.get("label"),
                        box.get("x"),
                        box.get("y"),
                        box.get("width"),
                        box.get("height"),
                        box.get("x_norm"),
                        box.get("y_norm"),
                        box.get("width_norm"),
                        box.get("height_norm")
                    ]
                )
    with open(summary_temporary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )
    # Commit JSON last. It is the restart source used by the GUI; if the
    # process stops before this final replace, load_annotation_file() promotes
    # the already-complete JSON .tmp on the next run.
    # فارسی: JSON در پایان commit می‌شود و نسخهٔ موقت کامل در شروع بعدی قابل
    # بازیابی است؛ بنابراین توقف میان ذخیره باعث گم‌شدن کادر جدید نمی‌شود.
    os.replace(csv_temporary_path, csv_path)
    os.replace(summary_temporary_path, summary_path)
    os.replace(json_temporary_path, json_path)

    return json_path, csv_path, summary_path


class LightTextAnnotator:
    """Manage the lightweight OpenCV annotation session and persistence.

    فارسی: جلسهٔ سبک برچسب‌گذاری OpenCV و ذخیرهٔ وضعیت آن را مدیریت می‌کند.
    """
    def __init__(
            self,
            items,
            raw_folder,
            output_dir,
            sample_ratio,
            seed,
            display_max_width,
            display_max_height
    ):
        """Initialize the instance and its workflow state.

        فارسی: نمونه و وضعیت موردنیاز گردش‌کار را مقداردهی اولیه می‌کند.
        """
        self.items = items
        self.raw_folder = raw_folder
        self.output_dir = output_dir
        self.sample_ratio = sample_ratio
        self.seed = seed
        self.display_max_width = display_max_width
        self.display_max_height = display_max_height
        self.current_index = 0
        self.current_item = None
        self.current_image = None
        self.display_image = None
        self.display_scale = 1.0
        self.drag_start = None
        self.preview_box = None
        self.window_name = "Phase-1 Light Text Region Annotator"

    def image_path(self, item):
        """Return the source path for the current annotation item.

        فارسی: مسیر منبع تصویر جاری را برمی‌گرداند.
        """
        return os.path.join(
            self.raw_folder,
            item["relative_path"]
        )

    def draw(self):
        """Handle draw for this workflow.

        فارسی: عملیات «draw» را در این گردش‌کار انجام می‌دهد.
        """
        canvas = self.display_image.copy()

        for box in self.current_item.get("boxes", []):
            x = int(box["x"] * self.display_scale)
            y = int(box["y"] * self.display_scale)
            w = int(box["width"] * self.display_scale)
            h = int(box["height"] * self.display_scale)

            cv2.rectangle(
                canvas,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        if self.preview_box:
            x, y, w, h = self.preview_box
            cv2.rectangle(
                canvas,
                (x, y),
                (x + w, y + h),
                (0, 255, 255),
                2
            )

        help_text = (
            f"{self.current_index + 1}/{len(self.items)} | "
            "drag: box | s/n: save-next | u: undo | c: clear | "
            "k: skip | r: reject | q/esc: quit"
        )

        cv2.rectangle(
            canvas,
            (0, 0),
            (canvas.shape[1], 32),
            (0, 0, 0),
            -1
        )
        cv2.putText(
            canvas,
            help_text,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.imshow(self.window_name, canvas)

    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse callback for this workflow.

        فارسی: عملیات «mouse callback» را در این گردش‌کار انجام می‌دهد.
        """
        del flags, param

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.preview_box = None

        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start:
            x0, y0 = self.drag_start
            self.preview_box = (
                min(x0, x),
                min(y0, y),
                abs(x - x0),
                abs(y - y0)
            )
            self.draw()

        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            x0, y0 = self.drag_start
            self.drag_start = None
            self.preview_box = None

            display_x = min(x0, x)
            display_y = min(y0, y)
            display_w = abs(x - x0)
            display_h = abs(y - y0)

            if display_w < 5 or display_h < 5:
                self.draw()
                return

            original_x = int(round(display_x / self.display_scale))
            original_y = int(round(display_y / self.display_scale))
            original_w = int(round(display_w / self.display_scale))
            original_h = int(round(display_h / self.display_scale))

            box = box_to_json(
                (
                    original_x,
                    original_y,
                    original_w,
                    original_h
                ),
                self.current_item["width"],
                self.current_item["height"]
            )

            self.current_item.setdefault("boxes", []).append(box)
            self.current_item["status"] = "annotated"
            self.draw()

    def load_current_image(self):
        """Load current image for this workflow.

        فارسی: عملیات بارگذاری «current image» را در این گردش‌کار انجام می‌دهد.
        """
        self.current_item = self.items[self.current_index]
        image = read_image_unicode(
            self.image_path(self.current_item)
        )

        if image is None:
            self.current_item["status"] = "rejected"
            self.current_item["notes"] = "unreadable_image"
            return False

        self.current_image = image
        self.display_image, self.display_scale = resize_for_display(
            image,
            self.display_max_width,
            self.display_max_height
        )

        h, w = image.shape[:2]
        self.current_item["width"] = w
        self.current_item["height"] = h

        return True

    def save(self):
        """Handle save for this workflow.

        فارسی: عملیات «save» را در این گردش‌کار انجام می‌دهد.
        """
        save_annotations(
            self.items,
            self.output_dir,
            self.raw_folder,
            self.sample_ratio,
            self.seed
        )

    def run(self):
        """Handle run for this workflow.

        فارسی: عملیات «run» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.items:
            print("No images selected for annotation.")
            return

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(
            self.window_name,
            self.mouse_callback
        )

        while self.current_index < len(self.items):
            if not self.load_current_image():
                self.current_index += 1
                continue

            self.draw()

            while True:
                key = cv2.waitKey(50) & 0xFF

                if key in (ord("q"), 27):
                    self.save()
                    cv2.destroyAllWindows()
                    return

                if key in (ord("s"), ord("n")):
                    if self.current_item.get("boxes"):
                        self.current_item["status"] = "annotated"
                    elif self.current_item.get("status") == "unlabeled":
                        self.current_item["status"] = "skipped"

                    self.save()
                    self.current_index += 1
                    break

                if key == ord("u"):
                    if self.current_item.get("boxes"):
                        self.current_item["boxes"].pop()
                    self.draw()

                if key == ord("c"):
                    self.current_item["boxes"] = []
                    self.current_item["status"] = "unlabeled"
                    self.draw()

                if key == ord("k"):
                    self.current_item["status"] = "skipped"
                    self.save()
                    self.current_index += 1
                    break

                if key == ord("r"):
                    self.current_item["status"] = "rejected"
                    self.save()
                    self.current_index += 1
                    break

        self.save()
        cv2.destroyAllWindows()


def prepare_items(
        raw_folder,
        output_dir,
        sample_ratio,
        seed,
        selection_json=None
):
    """Prepare items for this workflow.

    فارسی: عملیات آماده‌سازی «items» را در این گردش‌کار انجام می‌دهد.
    """
    if selection_json:
        items, image_files = build_items_from_selection(
            selection_json,
            raw_folder
        )
    else:
        image_files = get_all_images(raw_folder)
        image_files, eligibility_summary = filter_phase1_text_label_images(
            image_files
        )
        selected_files = balanced_sample(
            image_files,
            sample_ratio,
            seed
        )

        items = [
            build_item(path, raw_folder)
            for path in selected_files
        ]

        print(
            "Eligibility filter: "
            f"{eligibility_summary['eligible_images']} eligible, "
            f"{eligibility_summary['excluded_images']} excluded"
        )

    existing_path = os.path.join(
        output_dir,
        ANNOTATION_JSON
    )
    existing_data = None

    if not selection_json or normalize_path(existing_path) != normalize_path(selection_json):
        existing_data = load_annotation_file(existing_path)

    return merge_existing_items(items, existing_data), image_files


def parse_args():
    """Parse and validate command-line arguments.

    فارسی: آرگومان‌های خط فرمان را تجزیه و اعتبارسنجی می‌کند.
    """
    parser = argparse.ArgumentParser(
        description="Phase-1 light text-region annotation tool"
    )
    parser.add_argument(
        "--raw-folder",
        default=RAW_FOLDER
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_ANNOTATION_DIR
    )
    parser.add_argument(
        "--selection-json",
        default=None,
        help=(
            "Optional existing light_text_regions.json. When set, the tool "
            "uses that fixed image list instead of sampling again."
        )
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=DEFAULT_SAMPLE_RATIO
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )
    parser.add_argument(
        "--display-max-width",
        type=int,
        default=DEFAULT_DISPLAY_MAX_WIDTH
    )
    parser.add_argument(
        "--display-max-height",
        type=int,
        default=DEFAULT_DISPLAY_MAX_HEIGHT
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Create/update annotation files without opening the GUI"
    )
    parser.add_argument(
        "--append-existing",
        action="store_true",
        help="Append/update this selection in existing annotation outputs"
    )

    return parser.parse_args()


def main():
    """Run the command-line entry point for this program.

    فارسی: نقطهٔ ورود خط فرمان این برنامه را اجرا می‌کند.
    """
    args = parse_args()

    ensure_output_dir(args.output_dir)

    items, image_files = prepare_items(
        args.raw_folder,
        args.output_dir,
        args.sample_ratio,
        args.seed,
        args.selection_json
    )

    print(f"Found {len(image_files)} images")
    print(f"Selected {len(items)} images for light annotation")
    print(f"Sample ratio: {args.sample_ratio}")

    if not image_files:
        print(
            "No images found in the selected folder. "
            "Check --raw-folder and try again."
        )
        return

    if args.dry_run:
        paths = save_annotations(
            items,
            args.output_dir,
            args.raw_folder,
            args.sample_ratio,
            args.seed,
            append_existing=args.append_existing
        )
        print("Dry run complete.")
        print("JSON:", paths[0])
        print("CSV:", paths[1])
        print("Summary:", paths[2])
        return

    annotator = LightTextAnnotator(
        items,
        args.raw_folder,
        args.output_dir,
        args.sample_ratio,
        args.seed,
        args.display_max_width,
        args.display_max_height
    )
    annotator.run()


if __name__ == "__main__":
    main()
