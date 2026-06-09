"""
light_text_annotator.py

Phase-1 light annotation tool for invoice text regions.

Purpose:
- Select at most 20% of the raw dataset by default.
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

MAX_PHASE1_SAMPLE_RATIO = 0.20
DEFAULT_SAMPLE_RATIO = 0.20
DEFAULT_DISPLAY_MAX_WIDTH = 1400
DEFAULT_DISPLAY_MAX_HEIGHT = 900

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}


def ensure_output_dir(output_dir):
    os.makedirs(output_dir, exist_ok=True)


def normalize_path(path):
    return Path(path).as_posix()


def get_all_images(folder):
    image_files = []

    for path in Path(folder).rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            image_files.append(str(path))

    image_files.sort(key=lambda item: normalize_path(item).lower())

    return image_files


def get_group_name(path):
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


def raw_image_metadata(image):
    height, width = image.shape[:2]

    return {
        "mode": "raw_image",
        "image_saved": 0,
        "source_width": width,
        "source_height": height,
        "normalized_width": width,
        "normalized_height": height,
        "perspective_applied": 0,
        "deskew_applied": 0,
    }


def load_image_for_labeling(path, normalize_before_labeling=False):
    """Load image and optionally normalize it only in memory.

    اگر normalize_before_labeling فعال باشد، تصویر فقط در حافظه اصلاح می‌شود
    و هیچ فایل تصویری جدیدی ذخیره نمی‌شود.
    """
    image = read_image_unicode(path)

    if image is None:
        return None, None

    if not normalize_before_labeling:
        return image, raw_image_metadata(image)

    from annotation_image_normalizer import normalize_image_for_labeling

    return normalize_image_for_labeling(
        image,
        image_path=path
    )


def resize_for_display(image, max_width, max_height):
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


def balanced_sample(image_files, sample_ratio, seed):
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

    rng = random.Random(seed)
    selected = []
    remainders = []

    for group_name, group_files in sorted(groups.items()):
        group_files = list(group_files)
        rng.shuffle(group_files)

        exact_count = len(group_files) * sample_ratio
        group_count = int(math.floor(exact_count))
        selected.extend(group_files[:group_count])

        remainders.append(
            (
                exact_count - group_count,
                group_name,
                group_files[group_count:]
            )
        )

    remaining_slots = target_count - len(selected)

    for _, _, remaining_files in sorted(remainders, reverse=True):
        if remaining_slots <= 0:
            break

        if remaining_files:
            selected.append(remaining_files[0])
            remaining_slots -= 1

    selected = selected[:target_count]
    selected.sort(key=lambda item: normalize_path(item).lower())

    return selected


def build_item(path, raw_folder):
    relative_path = normalize_path(
        os.path.relpath(path, raw_folder)
    )

    image = read_image_unicode(path)

    if image is None:
        width = None
        height = None
    else:
        height, width = image.shape[:2]

    return {
        "image_id": stable_image_id(relative_path),
        "file_name": os.path.basename(path),
        "relative_path": relative_path,
        "group_name": get_group_name(path),
        "width": width,
        "height": height,
        "status": "unlabeled",
        "boxes": [],
        "notes": ""
    }


def load_annotation_file(path):
    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def merge_existing_items(items, existing_data):
    if not existing_data:
        return items

    existing_by_path = {
        item["relative_path"]: item
        for item in existing_data.get("items", [])
    }

    merged = []

    for item in items:
        existing_item = existing_by_path.get(item["relative_path"])

        if existing_item:
            # Preserve existing boxes/status while adding newer metadata fields.
            # This lets old annotation files survive dataset growth.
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

    for selected_item in selection_data.get("items", []):
        relative_path = selected_item.get("relative_path")

        if not relative_path:
            continue

        image_path = os.path.join(
            raw_folder,
            relative_path.replace("/", os.sep)
        )
        image_files.append(image_path)
        items.append(build_item(image_path, raw_folder))

    return items, image_files


def box_to_json(box, image_width, image_height):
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
    status_counts = {}
    group_counts = {}
    total_boxes = 0

    for item in items:
        status = item.get("status", "unlabeled")
        group_name = item.get("group_name", "ungrouped")
        status_counts[status] = status_counts.get(status, 0) + 1
        group_counts[group_name] = group_counts.get(group_name, 0) + 1
        total_boxes += len(item.get("boxes", []))

    annotated_count = status_counts.get("annotated", 0)

    return {
        "total_selected_images": len(items),
        "annotated_images": annotated_count,
        "total_boxes": total_boxes,
        "selected_group_distribution": group_counts,
        "status_distribution": status_counts,
        "mean_boxes_per_annotated_image": round(
            total_boxes / annotated_count,
            4
        ) if annotated_count else 0
    }


def normalization_csv_values(item):
    metadata = item.get("normalization") or {}

    return [
        metadata.get("mode", "raw_image"),
        metadata.get("image_saved", 0),
        metadata.get("perspective_applied", 0),
        metadata.get("deskew_applied", 0),
        metadata.get("skew_before", ""),
        metadata.get("skew_after", "")
    ]


def save_annotations(
        items,
        output_dir,
        raw_folder,
        sample_ratio,
        seed,
        normalize_before_labeling=False
):
    ensure_output_dir(output_dir)

    summary = create_summary(items)
    json_path = os.path.join(output_dir, ANNOTATION_JSON)
    csv_path = os.path.join(output_dir, ANNOTATION_CSV)
    summary_path = os.path.join(output_dir, SUMMARY_JSON)

    payload = {
        "version": "1.0",
        "purpose": "phase1_light_text_region_annotation",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "raw_folder": normalize_path(raw_folder),
        "sample_ratio": sample_ratio,
        "seed": seed,
        "image_processing": {
            "normalize_before_labeling": bool(normalize_before_labeling),
            "corrected_image_saved": False,
            "box_coordinate_space": (
                "in_memory_normalized_image"
                if normalize_before_labeling
                else "raw_image"
            )
        },
        "label_schema": {
            "label": "text_region",
            "description": (
                "Coarse text region used only for Phase-1 preprocessing "
                "evaluation, IoU, Precision, and Recall."
            )
        },
        "summary": summary,
        "items": items
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=4
        )

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "image_id",
                "relative_path",
                "group_name",
                "file_name",
                "image_width",
                "image_height",
                "status",
                "normalization_mode",
                "normalized_image_saved",
                "perspective_applied",
                "deskew_applied",
                "skew_before",
                "skew_after",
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

        for item in items:
            boxes = item.get("boxes", [])

            if not boxes:
                base_row = [
                    item.get("image_id"),
                    item.get("relative_path"),
                    item.get("group_name"),
                    item.get("file_name"),
                    item.get("width"),
                    item.get("height"),
                    item.get("status"),
                ] + normalization_csv_values(item)

                writer.writerow(
                    base_row + [
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        ""
                    ]
                )
                continue

            for index, box in enumerate(boxes, start=1):
                base_row = [
                    item.get("image_id"),
                    item.get("relative_path"),
                    item.get("group_name"),
                    item.get("file_name"),
                    item.get("width"),
                    item.get("height"),
                    item.get("status"),
                ] + normalization_csv_values(item)

                writer.writerow(
                    base_row + [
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

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    return json_path, csv_path, summary_path


class LightTextAnnotator:
    def __init__(
            self,
            items,
            raw_folder,
            output_dir,
            sample_ratio,
            seed,
            display_max_width,
            display_max_height,
            normalize_before_labeling=False
    ):
        self.items = items
        self.raw_folder = raw_folder
        self.output_dir = output_dir
        self.sample_ratio = sample_ratio
        self.seed = seed
        self.display_max_width = display_max_width
        self.display_max_height = display_max_height
        self.normalize_before_labeling = normalize_before_labeling
        self.current_index = 0
        self.current_item = None
        self.current_image = None
        self.display_image = None
        self.display_scale = 1.0
        self.drag_start = None
        self.preview_box = None
        self.window_name = "Phase-1 Light Text Region Annotator"

    def image_path(self, item):
        return os.path.join(
            self.raw_folder,
            item["relative_path"]
        )

    def draw(self):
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
        self.current_item = self.items[self.current_index]
        image_path = self.image_path(self.current_item)
        image, normalization_metadata = load_image_for_labeling(
            image_path,
            self.normalize_before_labeling
        )

        if image is None:
            self.current_item["status"] = "rejected"
            self.current_item["notes"] = "unreadable_image"
            return False

        self.current_image = image
        self.current_item["normalization"] = normalization_metadata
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
        save_annotations(
            self.items,
            self.output_dir,
            self.raw_folder,
            self.sample_ratio,
            self.seed,
            self.normalize_before_labeling
        )

    def run(self):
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
    if selection_json:
        items, image_files = build_items_from_selection(
            selection_json,
            raw_folder
        )
    else:
        image_files = get_all_images(raw_folder)
        selected_files = balanced_sample(
            image_files,
            sample_ratio,
            seed
        )

        items = [
            build_item(path, raw_folder)
            for path in selected_files
        ]

    existing_path = os.path.join(
        output_dir,
        ANNOTATION_JSON
    )
    existing_data = None

    if not selection_json or normalize_path(existing_path) != normalize_path(selection_json):
        existing_data = load_annotation_file(existing_path)

    return merge_existing_items(items, existing_data), image_files


def parse_args():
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
        "--normalize-before-labeling",
        action="store_true",
        help=(
            "Normalize perspective/skew in memory before labeling. "
            "No corrected image file is saved."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Create/update annotation files without opening the GUI"
    )

    return parser.parse_args()


def main():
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
            args.normalize_before_labeling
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
        args.display_max_height,
        args.normalize_before_labeling
    )
    annotator.run()


if __name__ == "__main__":
    main()
