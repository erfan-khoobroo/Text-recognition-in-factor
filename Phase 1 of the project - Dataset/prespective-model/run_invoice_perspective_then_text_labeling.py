"""Run Phase-1 perspective preparation and light text-region labeling.

English:
    This is the orchestration entry point for the current Phase-1 workflow.
    Mobile images may pass through YOLO invoice segmentation and perspective
    rectification into run-local temporary files. Scan images bypass the model,
    use their originals directly, and create no rectified temporary image.
    ``source_path`` remains the stable identity used to synchronize annotations,
    failures, replacements, reports, and explicit current-image review requests.
    Original dataset images are never overwritten or deleted.

فارسی:
    این فایل نقطهٔ اجرای اصلی گردش‌کار فعلی فاز یک است. تصاویر Mobile می‌توانند
    پس از بخش‌بندی YOLO و اصلاح پرسپکتیو در فایل موقت مخصوص همان اجرا آماده شوند.
    تصاویر Scan مدل و اصلاح پرسپکتیو را دور می‌زنند، مستقیماً از اصل استفاده
    می‌کنند و فایل موقت اصلاح‌شده نمی‌سازند. ``source_path`` شناسهٔ پایدار برای
    همگام‌سازی برچسب، خطا، جایگزین، گزارش و درخواست بازبینی صریح تصویر جاری است.
    هیچ تصویر اصلی مجموعه‌داده بازنویسی یا حذف نمی‌شود.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import math
import re
import shutil
import subprocess
import sys
import tkinter as tk
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import Tk, filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PHASE_DIR = ROOT.parent
TEXT_LABELER_SCRIPT = PHASE_DIR / "light_text_annotator_gui.py"

OUTPUT_ROOT = ROOT / "pipeline_outputs"
PERSISTENT_LABELER_OUTPUT_DIR = PHASE_DIR / "annotations_labeling"
PERSPECTIVE_FAILED_REGISTRY = ROOT / "perspective_failed_images.json"
SELECTION_RECALCULATION_XLSX = ROOT / "phase1_text_labeling_recalculation.xlsx"
PERSPECTIVE_DATASET_LABELS_CSV = ROOT / "dataset" / "labels.csv"
TEMP_RECTIFIED_DIR_NAME = "_temp_rectified_images"
KEEP_TEMP_RECTIFIED_IMAGES = False
SAVE_DEBUG_IMAGES = False
TEXT_LABEL_BATCH_SIZE = 10
HISTORICAL_LABEL_IMPORT_STATE = "historical_annotation_import.json"
LAST_SAVED_TEMPLATE_JSON = "last_saved_box_template.json"
PHASE1_SAMPLE_RATIO = 0.20
PHASE1_SAMPLE_SEED = 42

MODEL_IMGSZ = 640
MODEL_CONF = 0.25
MODEL_IOU = 0.70
MODEL_AUGMENT = False
MODEL_RETINA_MASKS = True
MODEL_MAX_DET = 3
MODEL_DEVICE = None

PERSPECTIVE_OUTPUT_SIZE = None
PERSPECTIVE_BORDER_VALUE = (255, 255, 255)
MASK_EPSILON_RATIO = 0.025
MASK_USE_CONVEX_HULL = True

REVIEW_MIN_CONFIDENCE = 0.35
REVIEW_MIN_QUAD_AREA_RATIO = 0.12
REVIEW_MIN_EDGE_RATIO = 0.08
REVIEW_MIN_CORNER_ANGLE = 20.0
REVIEW_MAX_CORNER_ANGLE = 160.0

LABELER_INITIAL_ZOOM = "actual"
LABELER_DISPLAY_MAX_WIDTH = 1400
LABELER_DISPLAY_MAX_HEIGHT = 900

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PHASE_DIR))

from document_perspective_rectifier_v2 import (  # noqa: E402
    corner_angles,
    edge_length,
    order_quad_points,
    read_image_unicode,
    rectify_perspective,
    write_image_unicode,
)
from invoice_mask_postprocess import (  # noqa: E402
    clean_invoice_mask,
    draw_quad,
    invoice_quad_from_mask,
)
from light_text_annotator import (  # noqa: E402
    ANNOTATION_CSV,
    ANNOTATION_JSON,
    PERSPECTIVE_LABEL_MANUAL,
    SAMPLING_STRATEGY,
    SUMMARY_JSON,
    balanced_sample,
    filter_phase1_text_label_images,
    get_group_name,
    load_annotation_file,
    normalize_manual_perspective_points,
    perspective_label_from_processing_mode,
    save_annotations,
)


@dataclass
class PipelineResult:
    """Store the outcome and provenance of one processed image.

    فارسی: نتیجه و منشأ پردازش یک تصویر را نگهداری می‌کند.
    """
    source_path: Path
    success: bool
    reason: str
    confidence: float | None = None
    rectified_path: Path | None = None
    mask_path: Path | None = None
    quad_preview_path: Path | None = None
    quad: list[list[float]] | None = None
    image_width: int | None = None
    image_height: int | None = None
    rectified_width: int | None = None
    rectified_height: int | None = None
    label_image_path: Path | None = None
    processing_mode: str = "perspective_model"
    label_image_is_temporary: bool = False
    perspective_review_shown: bool = False
    perspective_review_required: bool = False
    perspective_review_decision: str = "not_required"
    perspective_quality_issues: list[str] | None = None


@dataclass
class PipelineSetup:
    """Store validated pipeline startup selections.

    فارسی: انتخاب‌های اعتبارسنجی‌شدهٔ شروع خط لوله را نگهداری می‌کند.
    """
    model_path: Path
    image_paths: list[Path]
    review_each_mobile: bool = False


@dataclass
class Phase1SelectionState:
    """Track stable Phase-1 eligibility, failures, and replacements.

    فارسی: وضعیت واجدشرایط بودن، خطاها و جایگزین‌های فاز یک را نگهداری می‌کند.
    """
    eligible_paths: list[Path]
    selected_paths: list[Path]
    registry: dict
    sample_ratio: float = PHASE1_SAMPLE_RATIO
    sample_seed: int = PHASE1_SAMPLE_SEED
    registry_path: Path = PERSPECTIVE_FAILED_REGISTRY
    selection_roles: dict[str, str] = field(default_factory=dict)
    selection_history: dict[str, Path] = field(default_factory=dict)
    recalculation_events: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate and derive state after dataclass initialization.

        فارسی: پس از مقداردهی dataclass، وضعیت مشتق‌شده را اعتبارسنجی و آماده می‌کند.
        """
        self.eligible_paths = unique_paths(self.eligible_paths)
        self.selected_paths = unique_paths(self.selected_paths)
        for path in self.selected_paths:
            key = canonical_path_key(path)
            self.selection_roles.setdefault(key, "initial")
            self.selection_history.setdefault(key, path)

    @property
    def target_count(self) -> int:
        """Handle target count for this workflow.

        فارسی: عملیات «target count» را در این گردش‌کار انجام می‌دهد.
        """
        return phase1_sample_target(len(self.eligible_paths), self.sample_ratio)

    def mark_perspective_failed(
        self,
        result: PipelineResult,
        run_dir: Path,
    ) -> list[Path]:
        """Mark perspective failed for this workflow.

        فارسی: عملیات علامت‌گذاری «perspective failed» را در این گردش‌کار انجام می‌دهد.
        """
        failed_key = canonical_path_key(result.source_path)
        eligible_keys = {canonical_path_key(path) for path in self.eligible_paths}
        if failed_key not in eligible_keys:
            record_perspective_failure(
                self.registry,
                result,
                run_dir,
                self.registry_path,
            )
            return []

        usable_before = len(self.eligible_paths)
        target_before = self.target_count
        self.eligible_paths = [
            path for path in self.eligible_paths
            if canonical_path_key(path) != failed_key
        ]
        self.selected_paths = [
            path for path in self.selected_paths
            if canonical_path_key(path) != failed_key
        ]
        self.selection_history.setdefault(failed_key, result.source_path)
        record_perspective_failure(
            self.registry,
            result,
            run_dir,
            self.registry_path,
        )

        self.selected_paths, replacements = recalculate_phase1_selection(
            self.eligible_paths,
            self.selected_paths,
            self.sample_ratio,
            self.sample_seed,
        )
        for path in replacements:
            key = canonical_path_key(path)
            self.selection_roles[key] = "replacement"
            self.selection_history[key] = path

        now = datetime.now().isoformat(timespec="seconds")
        self.recalculation_events.append(
            {
                "recalculated_at": now,
                "failed_source_path": normalize_for_json(result.source_path),
                "usable_before": usable_before,
                "usable_after": len(self.eligible_paths),
                "target_before": target_before,
                "target_after": self.target_count,
                "replacement_count": len(replacements),
                "replacement_paths": [
                    normalize_for_json(path) for path in replacements
                ],
            }
        )
        return replacements


@dataclass
class PerspectiveReviewDecision:
    """Represent the user decision for one perspective review.

    فارسی: تصمیم کاربر برای یک بازبینی پرسپکتیو را نمایش می‌دهد.
    """
    mode: str
    points: list[tuple[float, float]] | None = None


def is_scanned_image(path: Path) -> bool:
    """Return whether the path belongs to the Scan branch.

    فارسی: بررسی می‌کند آیا مسیر متعلق به شاخهٔ Scan است یا نه.
    """
    return any(
        part.casefold() in {"scan", "scanner"}
        for part in path.resolve().parts
    )


def dataset_relative_path(path: Path) -> str:
    """Handle dataset relative path for this workflow.

    فارسی: عملیات «dataset relative path» را در این گردش‌کار انجام می‌دهد.
    """
    raw_root = (PHASE_DIR / "raw-picture").resolve()
    try:
        return normalize_for_json(path.resolve().relative_to(raw_root))
    except ValueError:
        return path.name


def is_supported_image(path: Path) -> bool:
    """Return whether the file has a supported image extension.

    فارسی: بررسی می‌کند آیا پسوند فایل تصویر پشتیبانی می‌شود یا نه.
    """
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def normalize_for_json(path: Path) -> str:
    """Normalize for json for this workflow.

    فارسی: عملیات نرمال‌سازی «for json» را در این گردش‌کار انجام می‌دهد.
    """
    return str(path).replace("\\", "/")


def canonical_path_key(path: str | Path) -> str:
    """Build a stable normalized key for path comparison.

    فارسی: برای مقایسهٔ پایدار مسیرها کلید نرمال‌شده می‌سازد.
    """
    return str(Path(path).expanduser().resolve()).casefold()


def parse_dataset_normalized_quad(points_text: str) -> list[list[float]]:
    """Parse exactly four normalized dataset corner points.

    فارسی: چهار نقطهٔ نرمال‌شدهٔ لیبل انسانی دیتاست را می‌خواند و دادهٔ ناقص
    یا خارج از بازهٔ صفر تا یک را رد می‌کند.
    """
    points: list[list[float]] = []
    for pair in (points_text or "").split(";"):
        pair = pair.strip()
        if not pair:
            continue
        parts = [value.strip() for value in pair.split(",")]
        if len(parts) != 2:
            return []
        try:
            x_value, y_value = (float(parts[0]), float(parts[1]))
        except ValueError:
            return []
        if not (0.0 <= x_value <= 1.0 and 0.0 <= y_value <= 1.0):
            return []
        points.append([x_value, y_value])
    return points if len(points) == 4 else []


@lru_cache(maxsize=4)
def load_dataset_manual_quads(
    labels_csv: Path = PERSPECTIVE_DATASET_LABELS_CSV,
) -> dict[str, list[list[float]]]:
    """Load human four-corner labels keyed by the original image path.

    These normalized points are ground truth from ``dataset/labels.csv`` and
    take precedence over model inference when preparing a Mobile image for
    text-box labeling.

    فارسی: چهار نقطهٔ مرجع انسانی را با کلید مسیر تصویر اصلی بارگذاری می‌کند.
    برای نمایش تصویر Mobile در ابزار کادر متن، این نقاط بر پیش‌بینی مدل مقدم‌اند.
    """
    quads: dict[str, list[list[float]]] = {}
    labels_path = Path(labels_csv)
    if not labels_path.exists():
        return quads
    with labels_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            image_path = (row.get("image_path") or "").strip()
            quad = parse_dataset_normalized_quad(row.get("points") or "")
            if image_path and quad:
                quads[canonical_path_key(image_path)] = quad
    return quads


def unique_paths(paths: list[Path]) -> list[Path]:
    """Handle unique paths for this workflow.

    فارسی: عملیات «unique paths» را در این گردش‌کار انجام می‌دهد.
    """
    unique: dict[str, Path] = {}
    for path in paths:
        unique.setdefault(canonical_path_key(path), Path(path))
    return list(unique.values())


def phase1_sample_target(image_count: int, sample_ratio: float) -> int:
    """Handle phase1 sample target for this workflow.

    فارسی: عملیات «phase1 sample target» را در این گردش‌کار انجام می‌دهد.
    """
    if image_count <= 0 or sample_ratio <= 0:
        return 0
    target = int(math.floor(image_count * sample_ratio))
    return max(1, target)


def empty_perspective_failure_registry() -> dict:
    """Handle empty perspective failure registry for this workflow.

    فارسی: عملیات «empty perspective failure registry» را در این گردش‌کار انجام می‌دهد.
    """
    return {
        "version": "1.0",
        "purpose": "phase1_perspective_failed_unusable_images",
        "updated_at": None,
        "items": [],
    }


def load_perspective_failure_registry(path: Path) -> dict:
    """Load perspective failure registry for this workflow.

    فارسی: عملیات بارگذاری «perspective failure registry» را در این گردش‌کار انجام می‌دهد.
    """
    if not path.exists():
        return empty_perspective_failure_registry()
    try:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read perspective failure registry: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError(f"Invalid perspective failure registry: {path}")
    return payload


def save_perspective_failure_registry(registry: dict, path: Path) -> None:
    """Persist perspective failure registry for this workflow.

    فارسی: عملیات ذخیره «perspective failure registry» را در این گردش‌کار انجام می‌دهد.
    """
    registry["updated_at"] = datetime.now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(registry, file, ensure_ascii=False, indent=4)
    temporary_path.replace(path)


def perspective_failure_keys(registry: dict) -> set[str]:
    """Handle perspective failure keys for this workflow.

    فارسی: عملیات «perspective failure keys» را در این گردش‌کار انجام می‌دهد.
    """
    keys = set()
    for item in registry.get("items", []):
        source_path = item.get("source_path")
        if source_path:
            keys.add(canonical_path_key(source_path))
    return keys


def record_perspective_failure(
    registry: dict,
    result: PipelineResult,
    run_dir: Path,
    registry_path: Path = PERSPECTIVE_FAILED_REGISTRY,
) -> None:
    """Persist a Mobile perspective failure in the failure registry.

    فارسی: خطای پرسپکتیو تصویر Mobile را در رجیستری خطا ثبت می‌کند.
    """
    now = datetime.now().isoformat(timespec="seconds")
    source_key = canonical_path_key(result.source_path)
    existing = next(
        (
            item for item in registry.get("items", [])
            if item.get("source_path")
            and canonical_path_key(item["source_path"]) == source_key
        ),
        None,
    )
    values = {
        "source_path": normalize_for_json(result.source_path.resolve()),
        "relative_path": dataset_relative_path(result.source_path),
        "file_name": result.source_path.name,
        "group_name": get_group_name(result.source_path),
        "status": "perspective_failed_skipped",
        "reason": result.reason,
        "last_marked_at": now,
        "last_run_dir": normalize_for_json(run_dir.resolve()),
    }
    if existing is None:
        values["first_marked_at"] = now
        registry.setdefault("items", []).append(values)
    else:
        first_marked_at = existing.get("first_marked_at", now)
        existing.update(values)
        existing["first_marked_at"] = first_marked_at
    registry["items"].sort(
        key=lambda item: str(item.get("source_path", "")).casefold()
    )
    save_perspective_failure_registry(registry, registry_path)


def exclude_registered_perspective_failures(
    eligible_paths: list[str],
    registry: dict,
) -> tuple[list[str], int]:
    """Exclude registered perspective failures for this workflow.

    فارسی: عملیات کنارگذاشتن «registered perspective failures» را در این گردش‌کار انجام می‌دهد.
    """
    failed_keys = perspective_failure_keys(registry)
    filtered = [
        path for path in eligible_paths
        if canonical_path_key(path) not in failed_keys
    ]
    return filtered, len(eligible_paths) - len(filtered)


def recalculate_phase1_selection(
    eligible_paths: list[Path],
    selected_paths: list[Path],
    sample_ratio: float,
    sample_seed: int,
) -> tuple[list[Path], list[Path]]:
    """Recalculate eligible selections while keeping existing valid selections stable.

    فارسی: انتخاب‌های واجدشرایط را با حفظ انتخاب‌های معتبر موجود محاسبه می‌کند.
    """
    eligible_paths = unique_paths(eligible_paths)
    eligible_by_key = {
        canonical_path_key(path): path for path in eligible_paths
    }
    selected = [
        path for path in unique_paths(selected_paths)
        if canonical_path_key(path) in eligible_by_key
    ]
    target_count = phase1_sample_target(len(eligible_paths), sample_ratio)
    if len(selected) >= target_count:
        return selected[:target_count], []

    preferred = [
        Path(path) for path in balanced_sample(
            [str(path) for path in eligible_paths],
            sample_ratio,
            sample_seed,
        )
    ]
    selected_keys = {canonical_path_key(path) for path in selected}
    candidates = preferred + sorted(
        eligible_paths,
        key=lambda path: normalize_for_json(path).casefold(),
    )
    replacements = []
    for candidate in candidates:
        key = canonical_path_key(candidate)
        if key in selected_keys:
            continue
        selected.append(eligible_by_key[key])
        replacements.append(eligible_by_key[key])
        selected_keys.add(key)
        if len(selected) >= target_count:
            break
    return selected, replacements


def collect_image_paths(inputs: list[Path]) -> list[Path]:
    """Collect image paths for this workflow.

    فارسی: عملیات گردآوری «image paths» را در این گردش‌کار انجام می‌دهد.
    """
    images: list[Path] = []

    for input_path in inputs:
        if input_path.is_dir():
            for candidate in input_path.rglob("*"):
                if is_supported_image(candidate):
                    images.append(candidate)
        elif is_supported_image(input_path):
            images.append(input_path)

    unique: dict[str, Path] = {}
    for path in images:
        unique[str(path.resolve()).lower()] = path

    return sorted(unique.values(), key=lambda item: str(item).lower())


def discover_latest_model() -> Path | None:
    """Discover latest model for this workflow.

    فارسی: عملیات یافتن «latest model» را در این گردش‌کار انجام می‌دهد.
    """
    candidates = list((ROOT / "runs").glob("*/weights/best.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


class PipelineSetupWindow:
    """Collect model and input selections before pipeline execution.

    فارسی: مدل و ورودی‌ها را پیش از اجرای خط لوله از کاربر می‌گیرد.
    """
    def __init__(self) -> None:
        """Initialize the instance and its workflow state.

        فارسی: نمونه و وضعیت موردنیاز گردش‌کار را مقداردهی اولیه می‌کند.
        """
        self.root = Tk()
        self.root.title("Invoice preprocessing setup")
        self.root.geometry("760x310")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.cancel)

        latest_model = discover_latest_model()
        self.model_var = tk.StringVar(
            value=str(latest_model) if latest_model else ""
        )
        self.images_var = tk.StringVar(value="No input images selected")
        self.image_paths: list[Path] = []
        self.result: PipelineSetup | None = None

        frame = ttk.Frame(self.root, padding=18)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)

        ttk.Label(frame, text="Perspective model (.pt)").grid(
            row=0, column=0, sticky="w"
        )
        model_row = ttk.Frame(frame)
        model_row.grid(row=1, column=0, sticky="ew", pady=(5, 18))
        model_row.columnconfigure(0, weight=1)
        ttk.Entry(model_row, textvariable=self.model_var).grid(
            row=0, column=0, sticky="ew"
        )
        ttk.Button(model_row, text="Browse...", command=self.choose_model).grid(
            row=0, column=1, padx=(8, 0)
        )

        ttk.Label(frame, text="Invoice images").grid(
            row=2, column=0, sticky="w"
        )
        input_row = ttk.Frame(frame)
        input_row.grid(row=3, column=0, sticky="ew", pady=(5, 6))
        ttk.Button(
            input_row,
            text="Choose folder...",
            command=self.choose_folder,
        ).pack(side="left")
        ttk.Button(
            input_row,
            text="Choose files...",
            command=self.choose_files,
        ).pack(side="left", padx=(8, 0))
        ttk.Label(frame, textvariable=self.images_var, wraplength=710).grid(
            row=4, column=0, sticky="w"
        )
        action_row = ttk.Frame(frame)
        action_row.grid(row=5, column=0, sticky="e", pady=(28, 0))
        ttk.Button(action_row, text="Cancel", command=self.cancel).pack(
            side="left"
        )
        ttk.Button(action_row, text="Start", command=self.start).pack(
            side="left", padx=(8, 0)
        )

    def choose_model(self) -> None:
        """Let the user choose model for this workflow.

        فارسی: عملیات انتخاب کاربر «model» را در این گردش‌کار انجام می‌دهد.
        """
        current = Path(self.model_var.get()).expanduser()
        initial_dir = current.parent if current.parent.exists() else ROOT
        selected = filedialog.askopenfilename(
            title="Select trained perspective model",
            initialdir=str(initial_dir),
            filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")],
        )
        if selected:
            self.model_var.set(selected)

    def choose_folder(self) -> None:
        """Let the user choose folder for this workflow.

        فارسی: عملیات انتخاب کاربر «folder» را در این گردش‌کار انجام می‌دهد.
        """
        selected = filedialog.askdirectory(
            title="Select invoice image folder",
            initialdir=str(PHASE_DIR / "raw-picture"),
        )
        if selected:
            self.set_images(collect_image_paths([Path(selected)]))

    def choose_files(self) -> None:
        """Let the user choose files for this workflow.

        فارسی: عملیات انتخاب کاربر «files» را در این گردش‌کار انجام می‌دهد.
        """
        selected = filedialog.askopenfilenames(
            title="Select invoice image files",
            initialdir=str(PHASE_DIR / "raw-picture"),
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self.set_images(collect_image_paths([Path(path) for path in selected]))

    def set_images(self, image_paths: list[Path]) -> None:
        """Set images for this workflow.

        فارسی: عملیات تنظیم «images» را در این گردش‌کار انجام می‌دهد.
        """
        self.image_paths = image_paths
        if image_paths:
            self.images_var.set(
                f"Selected {len(image_paths)} images from: {image_paths[0].parent}"
            )
        else:
            self.images_var.set("No supported images found")

    def start(self) -> None:
        """Handle start for this workflow.

        فارسی: عملیات «start» را در این گردش‌کار انجام می‌دهد.
        """
        model_path = Path(self.model_var.get().strip()).expanduser().resolve()
        if not model_path.is_file() or model_path.suffix.lower() != ".pt":
            messagebox.showerror(
                "Invalid model",
                "Select an existing .pt model file.",
                parent=self.root,
            )
            return
        if not self.image_paths:
            messagebox.showerror(
                "No images",
                "Select a folder or one or more invoice images.",
                parent=self.root,
            )
            return

        self.result = PipelineSetup(
            model_path,
            self.image_paths,
        )
        self.root.destroy()

    def cancel(self) -> None:
        """Handle cancel for this workflow.

        فارسی: عملیات «cancel» را در این گردش‌کار انجام می‌دهد.
        """
        self.result = None
        self.root.destroy()

    def show(self) -> PipelineSetup | None:
        """Handle show for this workflow.

        فارسی: عملیات «show» را در این گردش‌کار انجام می‌دهد.
        """
        self.root.mainloop()
        return self.result


class PerspectiveReviewWindow:
    """Review the current Mobile perspective result on explicit request.

    فارسی: نتیجهٔ پرسپکتیو تصویر Mobile جاری را فقط با درخواست صریح بازبینی می‌کند.
    """
    def __init__(
        self,
        image_path: Path,
        image: np.ndarray,
        model_quad: np.ndarray | None,
        quality_issues: list[str],
        allow_accept_model: bool,
    ) -> None:
        """Initialize the instance and its workflow state.

        فارسی: نمونه و وضعیت موردنیاز گردش‌کار را مقداردهی اولیه می‌کند.
        """
        self.root = Tk()
        self.root.title(f"Perspective review - {image_path.name}")
        self.root.geometry("1180x860")
        self.root.minsize(900, 680)
        self.root.protocol("WM_DELETE_WINDOW", self.close_as_skipped)

        self.image_path = image_path
        self.image = image
        self.model_quad = model_quad
        self.quality_issues = quality_issues
        self.allow_accept_model = allow_accept_model
        self.points: list[tuple[float, float]] = []
        self.decision: PerspectiveReviewDecision | None = None
        self.photo_image: ImageTk.PhotoImage | None = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        if quality_issues:
            review_message = (
                "Perspective needs review: "
                f"{', '.join(quality_issues)}"
            )
            message_color = "#9b2c2c"
        else:
            review_message = "Review the model perspective result."
            message_color = "#204f7a"
        ttk.Label(
            outer,
            text=(
                f"{review_message}\n"
                "For manual correction, click the four invoice corners."
            ),
            foreground=message_color,
            wraplength=1120,
        ).pack(fill="x", pady=(0, 8))

        self.canvas = tk.Canvas(
            outer,
            background="#202020",
            cursor="crosshair",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.add_manual_point)
        self.canvas.bind("<Button-3>", lambda _event: self.reset_points())
        self.canvas.bind("<Configure>", lambda _event: self.redraw())

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(10, 0))
        if allow_accept_model:
            ttk.Button(
                controls,
                text="Keep current result",
                command=self.accept_model_result,
            ).pack(side="left")
        self.manual_button = ttk.Button(
            controls,
            text="1. Use manual 4 corners",
            command=self.use_manual_corners,
            state="disabled",
        )
        self.manual_button.pack(
            side="left",
            padx=(8, 0) if allow_accept_model else 0,
        )
        ttk.Button(
            controls,
            text="2. Use original image",
            command=self.use_original,
        ).pack(side="left", padx=(8, 0))
        ttk.Button(
            controls,
            text="3. Mark perspective_failed / skip",
            command=self.skip_image,
        ).pack(side="left", padx=(8, 0))
        ttk.Button(
            controls,
            text="Reset points",
            command=self.reset_points,
        ).pack(side="right")

        self.status_var = tk.StringVar(value="Manual corners: 0/4")
        ttk.Label(outer, textvariable=self.status_var).pack(
            fill="x", pady=(6, 0)
        )

        self.root.update_idletasks()
        self.redraw()

    def redraw(self) -> None:
        """Handle redraw for this workflow.

        فارسی: عملیات «redraw» را در این گردش‌کار انجام می‌دهد.
        """
        self.canvas.delete("all")
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        image_height, image_width = self.image.shape[:2]
        self.scale = min(
            canvas_width / max(image_width, 1),
            canvas_height / max(image_height, 1),
            1.0,
        )
        display_width = max(1, int(round(image_width * self.scale)))
        display_height = max(1, int(round(image_height * self.scale)))
        self.offset_x = (canvas_width - display_width) // 2
        self.offset_y = (canvas_height - display_height) // 2

        rgb_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        if pil_image.size != (display_width, display_height):
            pil_image = pil_image.resize(
                (display_width, display_height),
                Image.Resampling.LANCZOS,
            )
        self.photo_image = ImageTk.PhotoImage(pil_image)
        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            anchor="nw",
            image=self.photo_image,
        )

        if self.model_quad is not None:
            self.draw_polygon(self.model_quad, "#00d47b", width=3)
        if self.points:
            self.draw_polygon(
                np.asarray(self.points, dtype=np.float32),
                "#ffd43b",
                width=3,
                close=len(self.points) == 4,
            )

    def draw_polygon(
        self,
        points: np.ndarray,
        color: str,
        width: int,
        close: bool = True,
    ) -> None:
        """Draw polygon for this workflow.

        فارسی: عملیات ترسیم «polygon» را در این گردش‌کار انجام می‌دهد.
        """
        scaled = [
            (
                self.offset_x + float(x) * self.scale,
                self.offset_y + float(y) * self.scale,
            )
            for x, y in np.asarray(points).reshape(-1, 2)
        ]
        if len(scaled) >= 2:
            line_points = scaled + ([scaled[0]] if close else [])
            self.canvas.create_line(
                *[value for point in line_points for value in point],
                fill=color,
                width=width,
            )
        for index, (x, y) in enumerate(scaled, start=1):
            self.canvas.create_oval(
                x - 5,
                y - 5,
                x + 5,
                y + 5,
                fill=color,
                outline="",
            )
            self.canvas.create_text(
                x + 10,
                y - 10,
                text=str(index),
                fill=color,
                anchor="sw",
            )

    def add_manual_point(self, event) -> None:
        """Handle add manual point for this workflow.

        فارسی: عملیات «add manual point» را در این گردش‌کار انجام می‌دهد.
        """
        if len(self.points) >= 4:
            return
        image_height, image_width = self.image.shape[:2]
        x = (event.x - self.offset_x) / max(self.scale, 1e-9)
        y = (event.y - self.offset_y) / max(self.scale, 1e-9)
        if 0 <= x < image_width and 0 <= y < image_height:
            self.points.append((float(x), float(y)))
            self.status_var.set(f"Manual corners: {len(self.points)}/4")
            if len(self.points) == 4:
                self.manual_button.config(state="normal")
            self.redraw()

    def reset_points(self) -> None:
        """Handle reset points for this workflow.

        فارسی: عملیات «reset points» را در این گردش‌کار انجام می‌دهد.
        """
        self.points = []
        self.manual_button.config(state="disabled")
        self.status_var.set("Manual corners: 0/4")
        self.redraw()

    def use_manual_corners(self) -> None:
        """Handle use manual corners for this workflow.

        فارسی: عملیات «use manual corners» را در این گردش‌کار انجام می‌دهد.
        """
        if len(self.points) != 4:
            return
        self.decision = PerspectiveReviewDecision(
            "manual_corners",
            list(self.points),
        )
        self.root.destroy()

    def accept_model_result(self) -> None:
        """Handle accept model result for this workflow.

        فارسی: عملیات «accept model result» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.allow_accept_model:
            return
        self.decision = PerspectiveReviewDecision("accept_model")
        self.root.destroy()

    def use_original(self) -> None:
        """Handle use original for this workflow.

        فارسی: عملیات «use original» را در این گردش‌کار انجام می‌دهد.
        """
        self.decision = PerspectiveReviewDecision("use_original")
        self.root.destroy()

    def skip_image(self) -> None:
        """Handle skip image for this workflow.

        فارسی: عملیات «skip image» را در این گردش‌کار انجام می‌دهد.
        """
        self.decision = PerspectiveReviewDecision("perspective_failed_skip")
        self.root.destroy()

    def close_as_skipped(self) -> None:
        """Handle close as skipped for this workflow.

        فارسی: عملیات «close as skipped» را در این گردش‌کار انجام می‌دهد.
        """
        confirmed = messagebox.askyesno(
            "Skip image",
            "Close review and mark this image as perspective_failed?",
            parent=self.root,
        )
        if confirmed:
            self.skip_image()

    def show(self) -> PerspectiveReviewDecision:
        """Handle show for this workflow.

        فارسی: عملیات «show» را در این گردش‌کار انجام می‌دهد.
        """
        self.root.mainloop()
        return self.decision or PerspectiveReviewDecision(
            "perspective_failed_skip"
        )


def pick_images_with_dialog() -> list[Path]:
    """Handle pick images with dialog for this workflow.

    فارسی: عملیات «pick images with dialog» را در این گردش‌کار انجام می‌دهد.
    """
    root = Tk()
    root.withdraw()

    choice = messagebox.askyesnocancel(
        "Invoice images",
        "Select input for the trained model.\n\nYes: choose a folder\nNo: choose image files\nCancel: stop",
    )

    selected: list[Path] = []
    if choice is True:
        folder = filedialog.askdirectory(title="Select invoice image folder")
        if folder:
            selected = collect_image_paths([Path(folder)])
    elif choice is False:
        files = filedialog.askopenfilenames(
            title="Select invoice image files",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        selected = collect_image_paths([Path(path) for path in files])

    root.destroy()
    return selected


def show_message(kind: str, title: str, text: str) -> None:
    """Show message for this workflow.

    فارسی: عملیات نمایش «message» را در این گردش‌کار انجام می‌دهد.
    """
    try:
        root = Tk()
        root.withdraw()
        if kind == "error":
            messagebox.showerror(title, text)
        else:
            messagebox.showinfo(title, text)
        root.destroy()
    except Exception:
        print(f"{title}: {text}")


def safe_stem(path: Path, index: int) -> str:
    """Handle safe stem for this workflow.

    فارسی: عملیات «safe stem» را در این گردش‌کار انجام می‌دهد.
    """
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", path.stem).strip(" ._")
    if not stem:
        stem = "image"
    return f"{index:05d}_{stem}"


def create_run_dirs() -> dict[str, Path]:
    """Create run-local artifacts plus the persistent annotation directory.

    The labeler writes to one stable directory across pipeline restarts. A
    run-local snapshot is still retained for provenance and auditing.

    فارسی: خروجی اصلی لیبل‌ها بین اجراها پایدار است و یک نسخهٔ مخصوص همان اجرا
    نیز برای منشأ و ممیزی در پوشهٔ run نگهداری می‌شود.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"invoice_pipeline_{timestamp}"
    dirs = {
        "run": run_dir,
        "rectified": run_dir / TEMP_RECTIFIED_DIR_NAME,
        "labeler_output": PERSISTENT_LABELER_OUTPUT_DIR,
        "labeler_snapshot": run_dir / "text_box_annotations",
    }
    if SAVE_DEBUG_IMAGES:
        dirs["debug_masks"] = run_dir / "debug_masks"
        dirs["debug_quads"] = run_dir / "debug_quads"

    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def save_json_atomic(path: Path, payload: dict) -> None:
    """Write a UTF-8 JSON document by atomic same-directory replacement.

    فارسی: سند JSON را ابتدا کامل در فایل موقت می‌نویسد و سپس اتمی جایگزین می‌کند.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def recover_historical_text_annotations(output_dir: Path) -> int:
    """Recover labeled items from older run-local outputs exactly once.

    Previous pipeline versions stored each batch under a timestamped run. This
    migration collects only genuinely annotated items into the stable output
    directory. A fingerprint registry prevents a deliberately deleted label
    from being imported again on every restart.

    فارسی: نسخه‌های قبلی لیبل هر اجرا را جدا نگه می‌داشتند. این تابع فقط
    آیتم‌های واقعاً لیبل‌خورده را یک‌بار به خروجی پایدار منتقل می‌کند و با ثبت
    اثرانگشت فایل‌ها مانع بازگشت دوبارهٔ لیبلی می‌شود که بعداً حذف شده است.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / HISTORICAL_LABEL_IMPORT_STATE
    state = load_annotation_file(state_path) or {"version": "1.0", "sources": {}}
    imported_sources = state.setdefault("sources", {})
    persistent_path = output_dir / ANNOTATION_JSON
    existing_data = load_annotation_file(persistent_path) or {}
    merged_items = list(existing_data.get("items", []))
    merged_by_id = {
        item.get("image_id"): item
        for item in merged_items
        if item.get("image_id")
    }
    recovered_count = 0
    state_changed = False

    historical_paths = sorted(
        OUTPUT_ROOT.rglob(f"text_box_annotations/{ANNOTATION_JSON}"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    for source_path in historical_paths:
        source_key = str(source_path.resolve()).casefold()
        stat = source_path.stat()
        fingerprint = f"{stat.st_mtime_ns}:{stat.st_size}"
        if imported_sources.get(source_key) == fingerprint:
            continue
        try:
            source_data = load_annotation_file(source_path) or {}
        except (OSError, json.JSONDecodeError):
            continue

        for item in source_data.get("items", []):
            image_id = item.get("image_id")
            if (
                    not image_id
                    or item.get("status") != "annotated"
                    or not item.get("boxes")
            ):
                continue
            current = merged_by_id.get(image_id)
            if current and current.get("status") == "annotated" and current.get("boxes"):
                continue
            recovered_item = dict(item)
            merged_by_id[image_id] = recovered_item
            if current is None:
                merged_items.append(recovered_item)
            else:
                merged_items[merged_items.index(current)] = recovered_item
            recovered_count += 1

        imported_sources[source_key] = fingerprint
        state_changed = True

    if recovered_count:
        save_annotations(
            merged_items,
            str(output_dir),
            existing_data.get("raw_folder", str(PHASE_DIR)),
            float(existing_data.get("sample_ratio", PHASE1_SAMPLE_RATIO)),
            int(existing_data.get("seed", PHASE1_SAMPLE_SEED)),
            append_existing=False,
        )
    if state_changed:
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        save_json_atomic(state_path, state)
    return recovered_count


def snapshot_text_annotations(output_dir: Path, snapshot_dir: Path) -> None:
    """Copy persistent annotation state into the current run for provenance.

    فارسی: خروجی پایدار لیبل را برای ثبت منشأ در پوشهٔ اجرای جاری کپی می‌کند.
    """
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    for file_name in (
            ANNOTATION_JSON,
            ANNOTATION_CSV,
            SUMMARY_JSON,
            LAST_SAVED_TEMPLATE_JSON,
    ):
        source_path = output_dir / file_name
        if source_path.exists():
            shutil.copy2(source_path, snapshot_dir / file_name)


def predict_best_mask(model: YOLO, image: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """Handle predict best mask for this workflow.

    فارسی: عملیات «predict best mask» را در این گردش‌کار انجام می‌دهد.
    """
    predict_args = {
        "imgsz": MODEL_IMGSZ,
        "conf": MODEL_CONF,
        "iou": MODEL_IOU,
        "augment": MODEL_AUGMENT,
        "retina_masks": MODEL_RETINA_MASKS,
        "max_det": MODEL_MAX_DET,
        "verbose": False,
    }
    if MODEL_DEVICE is not None:
        predict_args["device"] = MODEL_DEVICE

    results = model.predict(source=image, **predict_args)
    if not results:
        return None, None

    result = results[0]
    if result.masks is None or result.masks.data is None:
        return None, None

    masks = result.masks.data.detach().cpu().numpy()
    if masks.size == 0:
        return None, None

    confidences = None
    if result.boxes is not None and result.boxes.conf is not None:
        raw_conf = result.boxes.conf.detach().cpu().numpy()
        if len(raw_conf) == len(masks):
            confidences = raw_conf

    if confidences is not None:
        best_index = int(np.argmax(confidences))
        confidence = float(confidences[best_index])
    else:
        areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
        best_index = int(np.argmax(areas))
        confidence = None

    mask = (masks[best_index] > 0.5).astype(np.uint8) * 255
    image_height, image_width = image.shape[:2]
    if mask.shape[:2] != (image_height, image_width):
        mask = cv2.resize(mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)

    return mask, confidence


def process_one_image(
    model: YOLO,
    image_path: Path,
    index: int,
    dirs: dict[str, Path],
) -> PipelineResult:
    """Process one Mobile image through segmentation and perspective rectification.

    فارسی: یک تصویر Mobile را با بخش‌بندی و اصلاح پرسپکتیو پردازش می‌کند.
    """
    image = read_image_unicode(image_path)
    if image is None:
        return PipelineResult(
            image_path,
            False,
            "could_not_read_image",
            processing_mode="mobile_perspective_model",
        )

    height, width = image.shape[:2]
    result = PipelineResult(
        image_path,
        False,
        "not_processed",
        image_width=width,
        image_height=height,
        processing_mode="mobile_perspective_model",
    )

    try:
        mask, confidence = predict_best_mask(model, image)
        result.confidence = confidence
        if mask is None:
            result.reason = "model_did_not_return_mask"
            return result

        output_stem = safe_stem(image_path, index)
        cleaned_mask = clean_invoice_mask(mask)
        quad = invoice_quad_from_mask(
            cleaned_mask,
            epsilon_ratio=MASK_EPSILON_RATIO,
            use_convex_hull=MASK_USE_CONVEX_HULL,
        )
        if quad is None:
            result.reason = "could_not_build_invoice_quad_from_mask"
            return result

        rectified = rectify_perspective(
            image,
            quad,
            output_size=PERSPECTIVE_OUTPUT_SIZE,
            border_value=PERSPECTIVE_BORDER_VALUE,
        )

        mask_path = None
        quad_preview_path = None
        if SAVE_DEBUG_IMAGES:
            mask_path = dirs["debug_masks"] / f"{output_stem}_mask.png"
            quad_preview_path = dirs["debug_quads"] / f"{output_stem}_quad.jpg"

        rectified_path = dirs["rectified"] / f"{output_stem}_rectified.png"

        if mask_path is not None:
            write_image_unicode(mask_path, cleaned_mask)
        if quad_preview_path is not None:
            write_image_unicode(quad_preview_path, draw_quad(image, quad))
        write_image_unicode(rectified_path, rectified)

        rectified_height, rectified_width = rectified.shape[:2]
        result.success = True
        result.reason = "ok"
        result.rectified_path = rectified_path
        result.mask_path = mask_path
        result.quad_preview_path = quad_preview_path
        result.quad = [[float(x), float(y)] for x, y in quad.reshape(4, 2)]
        result.rectified_width = rectified_width
        result.rectified_height = rectified_height
        result.label_image_path = rectified_path
        result.processing_mode = "mobile_perspective_model"
        result.label_image_is_temporary = True
        return result
    except Exception as exc:
        result.reason = f"error: {exc}"
        return result


def prepare_scanned_image(image_path: Path) -> PipelineResult:
    """Prepare a Scan item from its original path without inference or a temporary image.

    فارسی: تصویر Scan را از مسیر اصلی و بدون اجرای مدل یا ساخت فایل موقت آماده می‌کند.
    """
    image = read_image_unicode(image_path)
    if image is None:
        return PipelineResult(
            image_path,
            False,
            "could_not_read_scanned_image",
            processing_mode="scanner_direct",
        )

    height, width = image.shape[:2]
    return PipelineResult(
        source_path=image_path,
        success=True,
        reason="scanner_direct_without_perspective",
        image_width=width,
        image_height=height,
        rectified_width=width,
        rectified_height=height,
        label_image_path=image_path,
        processing_mode="scanner_direct",
        label_image_is_temporary=False,
    )


def prepare_dataset_manual_image(
    image_path: Path,
    index: int,
    dirs: dict[str, Path],
    normalized_quad: list[list[float]],
) -> PipelineResult:
    """Rectify a Mobile image from its human dataset corners.

    No model inference is performed. The four normalized points from
    ``dataset/labels.csv`` are converted to source-image pixels, persisted as
    manual perspective provenance, and used to create the exact display image
    shown by the text-box labeler.

    فارسی: تصویر Mobile را مستقیماً با چهار نقطهٔ انسانی دیتاست اصلاح می‌کند؛
    مدل اجرا نمی‌شود و همان نقاط مبنای تصویر نمایشی ابزار کادر متن قرار می‌گیرند.
    """
    image = read_image_unicode(image_path)
    if image is None:
        return PipelineResult(
            image_path,
            False,
            "could_not_read_dataset_labeled_image",
            processing_mode="manual_perspective",
            perspective_review_decision="dataset_manual_points",
        )

    image_height, image_width = image.shape[:2]
    normalized = np.asarray(normalized_quad, dtype=np.float32).reshape(4, 2)
    quad = normalized * np.asarray(
        [image_width, image_height],
        dtype=np.float32,
    )
    ordered = order_quad_points(quad)
    rectified = rectify_perspective(
        image,
        ordered,
        output_size=PERSPECTIVE_OUTPUT_SIZE,
        border_value=PERSPECTIVE_BORDER_VALUE,
    )

    output_stem = safe_stem(image_path, index)
    rectified_path = dirs["rectified"] / (
        f"{output_stem}_dataset_manual_rectified.png"
    )
    write_image_unicode(rectified_path, rectified)

    quad_preview_path = None
    if SAVE_DEBUG_IMAGES:
        quad_preview_path = dirs["debug_quads"] / (
            f"{output_stem}_dataset_manual_quad.jpg"
        )
        write_image_unicode(
            quad_preview_path,
            draw_quad(image, ordered),
        )

    rectified_height, rectified_width = rectified.shape[:2]
    return PipelineResult(
        source_path=image_path,
        success=True,
        reason="dataset_manual_points",
        rectified_path=rectified_path,
        quad_preview_path=quad_preview_path,
        quad=[
            [float(x_value), float(y_value)]
            for x_value, y_value in ordered
        ],
        image_width=image_width,
        image_height=image_height,
        rectified_width=rectified_width,
        rectified_height=rectified_height,
        label_image_path=rectified_path,
        processing_mode="manual_perspective",
        label_image_is_temporary=True,
        perspective_review_decision="dataset_manual_points",
    )


def assess_perspective_quality(result: PipelineResult) -> list[str]:
    """Assess perspective quality for this workflow.

    فارسی: عملیات ارزیابی «perspective quality» را در این گردش‌کار انجام می‌دهد.
    """
    if not result.success:
        return [result.reason]
    if result.quad is None:
        return ["missing_invoice_quad"]
    if not result.image_width or not result.image_height:
        return ["missing_image_dimensions"]

    issues: list[str] = []
    quad = np.asarray(result.quad, dtype=np.float32).reshape(4, 2)
    ordered = order_quad_points(quad)
    unique_points = len(np.unique(ordered.round(2), axis=0))
    if unique_points < 4:
        issues.append("duplicate_quad_points")
        return issues

    image_area = float(result.image_width * result.image_height)
    quad_area = abs(float(cv2.contourArea(ordered)))
    area_ratio = quad_area / max(image_area, 1.0)
    if area_ratio < REVIEW_MIN_QUAD_AREA_RATIO:
        issues.append(f"quad_area_too_small:{area_ratio:.3f}")

    contour = np.round(ordered).astype(np.int32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        issues.append("quad_not_convex")

    minimum_image_side = float(min(result.image_width, result.image_height))
    edge_ratios = [
        edge_length(ordered[index], ordered[(index + 1) % 4])
        / max(minimum_image_side, 1.0)
        for index in range(4)
    ]
    if min(edge_ratios) < REVIEW_MIN_EDGE_RATIO:
        issues.append(f"quad_edge_too_short:{min(edge_ratios):.3f}")

    angles = corner_angles(ordered)
    if angles and (
        min(angles) < REVIEW_MIN_CORNER_ANGLE
        or max(angles) > REVIEW_MAX_CORNER_ANGLE
    ):
        issues.append(
            f"extreme_corner_angle:{min(angles):.1f}-{max(angles):.1f}"
        )

    if (
        result.confidence is not None
        and result.confidence < REVIEW_MIN_CONFIDENCE
    ):
        issues.append(f"low_confidence:{result.confidence:.3f}")

    if not result.rectified_width or not result.rectified_height:
        issues.append("missing_rectified_dimensions")
    elif min(result.rectified_width, result.rectified_height) < 64:
        issues.append("rectified_image_too_small")

    return issues


def remove_temporary_result_image(result: PipelineResult, dirs: dict[str, Path]) -> None:
    """Remove only a verified run-local temporary result image.

    فارسی: فقط فایل نتیجهٔ موقت و تأییدشدهٔ همان اجرا را پاک می‌کند.
    """
    path = result.rectified_path
    if path is None or not path.exists():
        return
    rectified_root = dirs["rectified"].resolve()
    resolved = path.resolve()
    if resolved.parent != rectified_root:
        raise ValueError(f"Refusing to delete unexpected image: {resolved}")
    resolved.unlink()


def apply_perspective_review_decision(
    result: PipelineResult,
    decision: PerspectiveReviewDecision,
    image: np.ndarray,
    index: int,
    dirs: dict[str, Path],
) -> PipelineResult:
    """Apply perspective review decision for this workflow.

    فارسی: عملیات اعمال «perspective review decision» را در این گردش‌کار انجام می‌دهد.
    """
    result.perspective_review_shown = True
    result.perspective_review_decision = decision.mode

    if decision.mode == "accept_model":
        if not result.success or result.label_image_path is None:
            raise ValueError("There is no valid model result to accept.")
        result.reason = "user_accepted_model_perspective"
        return result

    if decision.mode == "use_original":
        remove_temporary_result_image(result, dirs)
        height, width = image.shape[:2]
        result.success = True
        result.reason = "user_selected_original_without_perspective"
        result.rectified_path = None
        result.label_image_path = result.source_path
        result.processing_mode = "original_without_perspective"
        result.label_image_is_temporary = False
        result.rectified_width = width
        result.rectified_height = height
        return result

    if decision.mode == "perspective_failed_skip":
        remove_temporary_result_image(result, dirs)
        result.success = False
        result.reason = "perspective_failed_user_skipped"
        result.rectified_path = None
        result.label_image_path = None
        result.processing_mode = "perspective_failed_skipped"
        result.label_image_is_temporary = False
        result.rectified_width = None
        result.rectified_height = None
        return result

    if decision.mode != "manual_corners" or not decision.points:
        raise ValueError(f"Unknown perspective review decision: {decision.mode}")

    quad = np.asarray(decision.points, dtype=np.float32).reshape(4, 2)
    ordered = order_quad_points(quad)
    if len(np.unique(ordered.round(2), axis=0)) < 4:
        raise ValueError("The four manual corners must be different.")
    if abs(float(cv2.contourArea(ordered))) < 100:
        raise ValueError("The manual four-corner area is too small.")

    rectified = rectify_perspective(
        image,
        ordered,
        output_size=PERSPECTIVE_OUTPUT_SIZE,
        border_value=PERSPECTIVE_BORDER_VALUE,
    )
    dirs["rectified"].mkdir(parents=True, exist_ok=True)
    rectified_path = (
        dirs["rectified"]
        / f"{safe_stem(result.source_path, index)}_manual_rectified.png"
    )
    remove_temporary_result_image(result, dirs)
    write_image_unicode(rectified_path, rectified)
    rectified_height, rectified_width = rectified.shape[:2]

    result.success = True
    result.reason = "user_selected_manual_perspective"
    result.rectified_path = rectified_path
    result.label_image_path = rectified_path
    result.processing_mode = "manual_perspective"
    result.label_image_is_temporary = True
    result.quad = [[float(x), float(y)] for x, y in ordered]
    result.rectified_width = rectified_width
    result.rectified_height = rectified_height
    return result


def review_perspective_result(
    result: PipelineResult,
    index: int,
    dirs: dict[str, Path],
    force_review: bool = False,
) -> PipelineResult:
    """Review perspective result for this workflow.

    فارسی: عملیات بازبینی «perspective result» را در این گردش‌کار انجام می‌دهد.
    """
    issues = assess_perspective_quality(result)
    result.perspective_quality_issues = issues
    if not issues and not force_review:
        return result

    result.perspective_review_required = bool(issues)
    result.perspective_review_shown = True
    image = read_image_unicode(result.source_path)
    if image is None:
        result.success = False
        result.reason = "could_not_read_image_for_perspective_review"
        result.perspective_review_decision = "perspective_failed_skip"
        return result

    model_quad = None
    if result.quad is not None:
        model_quad = np.asarray(result.quad, dtype=np.float32)

    while True:
        decision = PerspectiveReviewWindow(
            result.source_path,
            image,
            model_quad,
            issues,
            allow_accept_model=(
                result.success and result.label_image_path is not None
            ),
        ).show()
        try:
            return apply_perspective_review_decision(
                result,
                decision,
                image,
                index,
                dirs,
            )
        except (ValueError, cv2.error) as exc:
            show_message(
                "error",
                "Invalid manual perspective",
                f"Manual perspective could not be applied:\n{exc}",
            )


def write_manifest(results: list[PipelineResult], run_dir: Path) -> Path:
    """Write manifest for this workflow.

    فارسی: عملیات نوشتن «manifest» را در این گردش‌کار انجام می‌دهد.
    """
    manifest_path = run_dir / "pipeline_manifest.csv"
    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "source_path",
                "processing_mode",
                "perspective_label",
                "manual_perspective_points_json",
                "perspective_review_shown",
                "perspective_review_required",
                "perspective_review_decision",
                "perspective_quality_issues",
                "success",
                "reason",
                "confidence",
                "image_width",
                "image_height",
                "rectified_width",
                "rectified_height",
                "temporary_rectified_path",
                "label_image_path",
                "label_image_is_temporary",
                "mask_path",
                "quad_preview_path",
                "quad_json",
            ]
        )
        for item in results:
            writer.writerow(
                [
                    str(item.source_path),
                    item.processing_mode,
                    perspective_label_from_processing_mode(
                        item.processing_mode
                    ),
                    json.dumps(
                        normalize_manual_perspective_points(item.quad)
                        if item.processing_mode == "manual_perspective"
                        else [],
                        ensure_ascii=False,
                    ),
                    int(item.perspective_review_shown),
                    int(item.perspective_review_required),
                    item.perspective_review_decision,
                    json.dumps(
                        item.perspective_quality_issues or [],
                        ensure_ascii=False,
                    ),
                    int(item.success),
                    item.reason,
                    "" if item.confidence is None else f"{item.confidence:.6f}",
                    item.image_width or "",
                    item.image_height or "",
                    item.rectified_width or "",
                    item.rectified_height or "",
                    str(item.rectified_path) if item.rectified_path else "",
                    str(item.label_image_path) if item.label_image_path else "",
                    int(item.label_image_is_temporary),
                    str(item.mask_path) if item.mask_path else "",
                    str(item.quad_preview_path) if item.quad_preview_path else "",
                    json.dumps(item.quad, ensure_ascii=False) if item.quad else "",
                ]
            )
    return manifest_path


def write_summary(
    results: list[PipelineResult],
    run_dir: Path,
    model_path: Path,
    eligibility_summary: dict,
    selected_count: int,
    review_each_mobile: bool = True,
) -> Path:
    """Write summary for this workflow.

    فارسی: عملیات نوشتن «summary» را در این گردش‌کار انجام می‌دهد.
    """
    summary_path = run_dir / "pipeline_summary.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": str(model_path),
        "model_settings": {
            "imgsz": MODEL_IMGSZ,
            "conf": MODEL_CONF,
            "iou": MODEL_IOU,
            "augment": MODEL_AUGMENT,
            "retina_masks": MODEL_RETINA_MASKS,
            "max_det": MODEL_MAX_DET,
            "device": MODEL_DEVICE,
        },
        "perspective_settings": {
            "output_size": PERSPECTIVE_OUTPUT_SIZE,
            "border_value": PERSPECTIVE_BORDER_VALUE,
            "mask_epsilon_ratio": MASK_EPSILON_RATIO,
            "mask_use_convex_hull": MASK_USE_CONVEX_HULL,
        },
        "perspective_review": {
            "review_every_mobile_result": review_each_mobile,
            "minimum_confidence": REVIEW_MIN_CONFIDENCE,
            "minimum_quad_area_ratio": REVIEW_MIN_QUAD_AREA_RATIO,
            "minimum_edge_ratio": REVIEW_MIN_EDGE_RATIO,
            "corner_angle_range": [
                REVIEW_MIN_CORNER_ANGLE,
                REVIEW_MAX_CORNER_ANGLE,
            ],
            "choices": [
                "manual_corners",
                "use_original",
                "perspective_failed_skip",
            ],
        },
        "temporary_rectified_images": {
            "folder_name": TEMP_RECTIFIED_DIR_NAME,
            "kept_after_labeling": KEEP_TEMP_RECTIFIED_IMAGES,
            "note": (
                "Only Mobile images use temporary rectified files. Scanner images "
                "are labeled directly from their original paths."
            ),
        },
        "debug_images_saved": SAVE_DEBUG_IMAGES,
        "phase1_text_label_selection": {
            "sample_ratio": PHASE1_SAMPLE_RATIO,
            "sample_seed": PHASE1_SAMPLE_SEED,
            "sampling_strategy": SAMPLING_STRATEGY,
            "batch_size": TEXT_LABEL_BATCH_SIZE,
            "selected_images": selected_count,
            "eligibility": eligibility_summary,
        },
        "total_images": len(results),
        "mobile_perspective_images": sum(
            1 for item in results
            if item.processing_mode == "mobile_perspective_model"
        ),
        "scanner_direct_images": sum(
            1 for item in results
            if item.processing_mode == "scanner_direct"
        ),
        "perspective_review_required_images": sum(
            1 for item in results if item.perspective_review_required
        ),
        "perspective_review_shown_images": sum(
            1 for item in results if item.perspective_review_shown
        ),
        "manual_perspective_images": sum(
            1 for item in results
            if item.processing_mode == "manual_perspective"
        ),
        "original_without_perspective_images": sum(
            1 for item in results
            if item.processing_mode == "original_without_perspective"
        ),
        "perspective_failed_skipped_images": sum(
            1 for item in results
            if item.processing_mode == "perspective_failed_skipped"
        ),
        "successful_images": sum(1 for item in results if item.success),
        "failed_images": sum(1 for item in results if not item.success),
    }
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=4)
    return summary_path


def write_phase1_source_selection(
    image_paths: list[Path],
    run_dir: Path,
    eligibility_summary: dict,
    selection_state: Phase1SelectionState | None = None,
) -> Path:
    """Write phase1 source selection for this workflow.

    فارسی: عملیات نوشتن «phase1 source selection» را در این گردش‌کار انجام می‌دهد.
    """
    path = run_dir / "phase1_text_label_source_selection.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sample_ratio": PHASE1_SAMPLE_RATIO,
        "sample_seed": PHASE1_SAMPLE_SEED,
        "sampling_strategy": SAMPLING_STRATEGY,
        "eligibility": eligibility_summary,
        "selected_images": [normalize_for_json(item) for item in image_paths],
    }
    if selection_state is not None:
        payload["current_target_count"] = selection_state.target_count
        payload["recalculation_events"] = selection_state.recalculation_events
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=4)
    return path


def update_dynamic_eligibility_summary(
    eligibility_summary: dict,
    selection_state: Phase1SelectionState,
) -> None:
    """Update dynamic eligibility summary for this workflow.

    فارسی: عملیات به‌روزرسانی «dynamic eligibility summary» را در این گردش‌کار انجام می‌دهد.
    """
    eligibility_summary["perspective_failed_unusable"] = max(
        0,
        eligibility_summary.get("eligible_before_perspective_failures", 0)
        - len(selection_state.eligible_paths),
    )
    eligibility_summary["eligible_images"] = len(selection_state.eligible_paths)
    eligibility_summary["excluded_images"] = (
        eligibility_summary["input_images"] - len(selection_state.eligible_paths)
    )
    eligibility_summary["phase1_target_images"] = selection_state.target_count


def style_excel_table(worksheet) -> None:
    """Handle style excel table for this workflow.

    فارسی: عملیات «style excel table» را در این گردش‌کار انجام می‌دهد.
    """
    if worksheet.max_row < 1 or worksheet.max_column < 1:
        return
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions
    for column_cells in worksheet.columns:
        max_length = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in column_cells
        )
        column_letter = get_column_letter(column_cells[0].column)
        worksheet.column_dimensions[column_letter].width = min(
            max(max_length + 2, 12),
            70,
        )


def write_selection_recalculation_excel(
    path: Path,
    selection_state: Phase1SelectionState,
    eligibility_summary: dict,
    results: list[PipelineResult],
) -> Path:
    """Write selection recalculation excel for this workflow.

    فارسی: عملیات نوشتن «selection recalculation excel» را در این گردش‌کار انجام می‌دهد.
    """
    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "Summary"
    summary_sheet.append(["Metric", "Value"])
    summary_rows = [
        ("generated_at", datetime.now().isoformat(timespec="seconds")),
        ("sample_ratio", selection_state.sample_ratio),
        ("sample_seed", selection_state.sample_seed),
        ("sampling_strategy", SAMPLING_STRATEGY),
        ("input_images", eligibility_summary.get("input_images", 0)),
        (
            "eligible_before_perspective_failures",
            eligibility_summary.get("eligible_before_perspective_failures", 0),
        ),
        (
            "rejected_quality",
            eligibility_summary.get("rejected_quality", 0),
        ),
        (
            "mobile_without_perspective_label",
            eligibility_summary.get("mobile_without_perspective_label", 0),
        ),
        (
            "perspective_failed_unusable",
            eligibility_summary.get("perspective_failed_unusable", 0),
        ),
        ("currently_usable_images", len(selection_state.eligible_paths)),
        ("current_target_images", selection_state.target_count),
        ("active_selected_images", len(selection_state.selected_paths)),
        ("selection_attempts", len(selection_state.selection_history)),
        ("processed_attempts", len(results)),
        ("recalculation_events", len(selection_state.recalculation_events)),
        (
            "replacement_images",
            sum(
                1 for role in selection_state.selection_roles.values()
                if role == "replacement"
            ),
        ),
    ]
    for row in summary_rows:
        summary_sheet.append(row)
    style_excel_table(summary_sheet)

    result_by_key = {
        canonical_path_key(result.source_path): result for result in results
    }
    active_keys = {
        canonical_path_key(path) for path in selection_state.selected_paths
    }
    failed_keys = perspective_failure_keys(selection_state.registry)

    selected_sheet = workbook.create_sheet("Selected Images")
    selected_sheet.append(
        [
            "source_path",
            "relative_path",
            "group_name",
            "selection_role",
            "current_state",
            "processing_mode",
            "result_reason",
        ]
    )
    for key, source_path in selection_state.selection_history.items():
        result = result_by_key.get(key)
        if key in failed_keys:
            current_state = "perspective_failed_unusable"
        elif key in active_keys:
            current_state = "active_selected"
        else:
            current_state = "selection_history"
        selected_sheet.append(
            [
                normalize_for_json(source_path),
                dataset_relative_path(source_path),
                get_group_name(source_path),
                selection_state.selection_roles.get(key, "initial"),
                current_state,
                result.processing_mode if result else "not_processed",
                result.reason if result else "",
            ]
        )
    style_excel_table(selected_sheet)

    failed_sheet = workbook.create_sheet("Perspective Failed")
    failed_sheet.append(
        [
            "source_path",
            "relative_path",
            "group_name",
            "status",
            "reason",
            "first_marked_at",
            "last_marked_at",
            "last_run_dir",
        ]
    )
    for item in selection_state.registry.get("items", []):
        failed_sheet.append(
            [
                item.get("source_path", ""),
                item.get("relative_path", ""),
                item.get("group_name", ""),
                item.get("status", ""),
                item.get("reason", ""),
                item.get("first_marked_at", ""),
                item.get("last_marked_at", ""),
                item.get("last_run_dir", ""),
            ]
        )
    style_excel_table(failed_sheet)

    event_sheet = workbook.create_sheet("Recalculation Events")
    event_sheet.append(
        [
            "recalculated_at",
            "failed_source_path",
            "usable_before",
            "usable_after",
            "target_before",
            "target_after",
            "replacement_count",
            "replacement_paths",
        ]
    )
    for event in selection_state.recalculation_events:
        event_sheet.append(
            [
                event.get("recalculated_at", ""),
                event.get("failed_source_path", ""),
                event.get("usable_before", 0),
                event.get("usable_after", 0),
                event.get("target_before", 0),
                event.get("target_after", 0),
                event.get("replacement_count", 0),
                "\n".join(event.get("replacement_paths", [])),
            ]
        )
    style_excel_table(event_sheet)

    selected_keys = {
        canonical_path_key(item) for item in selection_state.selected_paths
    }
    eligible_sheet = workbook.create_sheet("Eligible Pool")
    eligible_sheet.append(
        ["source_path", "relative_path", "group_name", "selected_for_labeling"]
    )
    for source_path in sorted(
        selection_state.eligible_paths,
        key=lambda item: normalize_for_json(item).casefold(),
    ):
        eligible_sheet.append(
            [
                normalize_for_json(source_path),
                dataset_relative_path(source_path),
                get_group_name(source_path),
                "yes" if canonical_path_key(source_path) in selected_keys else "no",
            ]
        )
    style_excel_table(eligible_sheet)

    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


def write_selection_recalculation_reports(
    run_dir: Path,
    selection_state: Phase1SelectionState,
    eligibility_summary: dict,
    results: list[PipelineResult],
) -> tuple[Path, Path]:
    """Write selection recalculation reports for this workflow.

    فارسی: عملیات نوشتن «selection recalculation reports» را در این گردش‌کار انجام می‌دهد.
    """
    run_report = run_dir / SELECTION_RECALCULATION_XLSX.name
    write_selection_recalculation_excel(
        run_report,
        selection_state,
        eligibility_summary,
        results,
    )
    try:
        write_selection_recalculation_excel(
            SELECTION_RECALCULATION_XLSX,
            selection_state,
            eligibility_summary,
            results,
        )
    except PermissionError:
        print(
            "Current Excel report is open and could not be updated: "
            f"{SELECTION_RECALCULATION_XLSX}"
        )
    return run_report, SELECTION_RECALCULATION_XLSX


def write_labeler_selection(
    results: list[PipelineResult],
    rectified_dir: Path,
    run_dir: Path,
    batch_number: int,
    preferred_source_path: Path | None = None,
) -> Path:
    """Write labeler selection for this workflow.

    فارسی: عملیات نوشتن «labeler selection» را در این گردش‌کار انجام می‌دهد.
    """
    selection_path = run_dir / f"text_labeler_selection_batch_{batch_number:03d}.json"
    items = []
    ordered_results = list(results)
    if preferred_source_path is not None:
        preferred_key = str(preferred_source_path.resolve()).casefold()
        ordered_results.sort(
            key=lambda item: (
                str(item.source_path.resolve()).casefold() != preferred_key,
                str(item.source_path).casefold(),
            )
        )

    for result in ordered_results:
        image_path = result.label_image_path
        if not result.success or image_path is None:
            continue
        annotation_relative_path = dataset_relative_path(result.source_path)
        perspective_label = perspective_label_from_processing_mode(
            result.processing_mode
        )
        manual_points = (
            normalize_manual_perspective_points(result.quad)
            if perspective_label == PERSPECTIVE_LABEL_MANUAL
            else []
        )
        items.append(
            {
                "relative_path": annotation_relative_path,
                "annotation_relative_path": annotation_relative_path,
                "image_path": normalize_for_json(image_path),
                "source_path": normalize_for_json(result.source_path),
                "file_name": result.source_path.name,
                "group_name": get_group_name(result.source_path),
                "processing_mode": result.processing_mode,
                "perspective_label": perspective_label,
                "manual_perspective_points": manual_points,
                "temporary_image": result.label_image_is_temporary,
                "perspective_review_decision": (
                    result.perspective_review_decision
                ),
                "perspective_review_required": (
                    result.perspective_review_required
                ),
                "perspective_quality_issues": (
                    result.perspective_quality_issues or []
                ),
                "perspective_quad": result.quad,
            }
        )

    payload = {
        "version": "1.0",
        "purpose": "rectified_invoice_text_box_labeling_selection",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "raw_folder": str(rectified_dir),
        "items": items,
    }
    with open(selection_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=4)
    return selection_path


def start_text_labeler(
    rectified_dir: Path,
    output_dir: Path,
    selection_json: Path,
    perspective_review_request: Path,
) -> subprocess.Popen:
    """Start the labeler without blocking the preparation process.

    فارسی: پنجرهٔ لیبل‌گذاری را بدون مسدودکردن آماده‌سازی تصاویر بعدی اجرا می‌کند.
    """
    command = [
        sys.executable,
        str(TEXT_LABELER_SCRIPT),
        "--raw-folder",
        str(rectified_dir),
        "--output-dir",
        str(output_dir),
        "--selection-json",
        str(selection_json),
        "--initial-zoom",
        LABELER_INITIAL_ZOOM,
        "--display-max-width",
        str(LABELER_DISPLAY_MAX_WIDTH),
        "--display-max-height",
        str(LABELER_DISPLAY_MAX_HEIGHT),
        "--append-existing",
        "--perspective-review-request",
        str(perspective_review_request),
    ]
    creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    return subprocess.Popen(
        command,
        cwd=str(PHASE_DIR),
        creationflags=creation_flags,
    )


def launch_text_labeler(
    rectified_dir: Path,
    output_dir: Path,
    selection_json: Path,
    perspective_review_request: Path,
) -> int:
    """Launch the labeler and wait; retained for direct callers and tests.

    فارسی: برای سازگاری فراخوان‌های مستقیم، پنجره را اجرا و تا پایان آن صبر می‌کند.
    """
    return int(
        start_text_labeler(
            rectified_dir,
            output_dir,
            selection_json,
            perspective_review_request,
        ).wait()
    )


def prepare_label_image_without_review(
    model: YOLO | None,
    image_path: Path,
    result_index: int,
    dirs: dict[str, Path],
) -> PipelineResult:
    """Prepare one label image while deferring any interactive review.

    فارسی: تصویر را آماده می‌کند اما بازبینی تعاملی را تا بسته‌شدن GUI جاری
    به تعویق می‌اندازد؛ بنابراین هنگام لیبل‌گذاری پنجرهٔ مزاحم باز نمی‌شود.
    """
    if is_scanned_image(image_path):
        return prepare_scanned_image(image_path)
    dataset_quad = load_dataset_manual_quads().get(
        canonical_path_key(image_path)
    )
    if dataset_quad:
        dirs["rectified"].mkdir(parents=True, exist_ok=True)
        return prepare_dataset_manual_image(
            image_path,
            result_index,
            dirs,
            dataset_quad,
        )
    if model is None:
        raise RuntimeError("Perspective model is required for Mobile images.")
    return process_one_image(model, image_path, result_index, dirs)


def prefetch_next_label_batch(
    processing_queue: list[Path],
    queue_position: int,
    model: YOLO | None,
    dirs: dict[str, Path],
    prefetched_results: dict[str, PipelineResult],
) -> int:
    """Prepare at most one future batch while the current GUI is open.

    The cache holds only raw preparation results. Quality review and shared
    selection/report mutations remain on the main sequential path.

    فارسی: حداکثر ۱۰ تصویر دستهٔ بعدی را هم‌زمان با بازبودن GUI آماده می‌کند؛
    بازبینی کیفیت و تغییر گزارش‌ها همچنان ترتیبی و امن باقی می‌ماند.
    """
    next_paths = processing_queue[
        queue_position:queue_position + TEXT_LABEL_BATCH_SIZE
    ]
    prepared_count = 0
    if any(not is_scanned_image(path) for path in next_paths):
        dirs["rectified"].mkdir(parents=True, exist_ok=True)

    for offset, image_path in enumerate(next_paths):
        key = canonical_path_key(image_path)
        if key in prefetched_results:
            continue
        result_index = queue_position + offset + 1
        prefetched_results[key] = prepare_label_image_without_review(
            model,
            image_path,
            result_index,
            dirs,
        )
        prepared_count += 1
        print(
            f"    prefetched {offset + 1}/{len(next_paths)}: "
            f"{image_path.name}"
        )
    return prepared_count


def read_perspective_review_request(path: Path) -> dict | None:
    """Read perspective review request for this workflow.

    فارسی: عملیات خواندن «perspective review request» را در این گردش‌کار انجام می‌دهد.
    """
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    finally:
        path.unlink(missing_ok=True)
    return payload


def sync_perspective_decision_to_annotations(
    output_dir: Path,
    result: PipelineResult,
) -> None:
    """Synchronize a review decision by stable source_path identity.

    فارسی: تصمیم بازبینی را با شناسهٔ پایدار source_path در برچسب‌ها همگام می‌کند.
    """
    annotation_path = output_dir / ANNOTATION_JSON
    data = load_annotation_file(annotation_path)
    if not data:
        return

    source_key = str(result.source_path.resolve()).casefold()
    matched = False
    for item in data.get("items", []):
        item_source = item.get("source_path")
        if not item_source:
            continue
        if str(Path(item_source).resolve()).casefold() != source_key:
            continue

        matched = True
        item["processing_mode"] = result.processing_mode
        item["perspective_quad"] = result.quad
        item["perspective_label"] = perspective_label_from_processing_mode(
            result.processing_mode
        )
        item["manual_perspective_points"] = (
            normalize_manual_perspective_points(result.quad)
            if item["perspective_label"] == PERSPECTIVE_LABEL_MANUAL
            else []
        )
        item["perspective_review_decision"] = (
            result.perspective_review_decision
        )
        item["temporary_image"] = result.label_image_is_temporary
        if result.label_image_path is not None:
            item["image_path"] = normalize_for_json(result.label_image_path)
        item["width"] = result.rectified_width or result.image_width
        item["height"] = result.rectified_height or result.image_height
        item["boxes"] = []
        if result.processing_mode == "perspective_failed_skipped":
            item["status"] = "rejected"
            item["notes"] = "perspective_failed_user_skipped"
        else:
            item["status"] = "unlabeled"
            item["notes"] = f"perspective_review:{result.perspective_review_decision}"
        break

    if not matched:
        return

    save_annotations(
        data.get("items", []),
        str(output_dir),
        data.get("raw_folder", str(output_dir)),
        float(data.get("sample_ratio", PHASE1_SAMPLE_RATIO)),
        int(data.get("seed", PHASE1_SAMPLE_SEED)),
        append_existing=False,
    )


def cleanup_temporary_image_outputs(dirs: dict[str, Path]) -> None:
    """Clean verified temporary outputs while preserving every source image.

    فارسی: خروجی‌های موقت تأییدشده را با حفظ همهٔ تصاویر اصلی پاک‌سازی می‌کند.
    """
    if KEEP_TEMP_RECTIFIED_IMAGES:
        print(f"Temporary rectified images were kept: {dirs['rectified']}")
        return

    run_dir = dirs["run"].resolve()
    rectified_dir = dirs["rectified"].resolve()
    if not rectified_dir.exists() or not rectified_dir.is_dir():
        return
    if rectified_dir == run_dir or run_dir not in rectified_dir.parents:
        raise ValueError(f"Refusing to delete unexpected temp folder: {rectified_dir}")

    shutil.rmtree(rectified_dir)
    print(f"Removed temporary rectified images: {rectified_dir}")


def cleanup_completed_batch_images(
    batch_results: list[PipelineResult],
    dirs: dict[str, Path],
) -> int:
    """Remove only temporary images belonging to a completed GUI batch.

    Future prefetched files remain available for the next window.

    فارسی: فقط فایل‌های موقت دستهٔ تمام‌شده را حذف می‌کند و تصاویر ازپیش‌آمادهٔ
    پنجرهٔ بعدی را دست‌نخورده نگه می‌دارد.
    """
    if KEEP_TEMP_RECTIFIED_IMAGES:
        return 0
    removed_count = 0
    for result in batch_results:
        path = result.rectified_path
        existed = bool(path and path.exists())
        remove_temporary_result_image(result, dirs)
        if existed and path and not path.exists():
            removed_count += 1
    if removed_count:
        print(f"Removed {removed_count} completed-batch temporary image(s).")
    return removed_count


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line arguments.

    فارسی: آرگومان‌های خط فرمان را تجزیه و اعتبارسنجی می‌کند.
    """
    parser = argparse.ArgumentParser(
        description="Detect invoice, rectify perspective, then open text-box labeling GUI."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Image files or image folders. If empty, a Windows picker is shown.",
    )
    parser.add_argument(
        "--model",
        help="Path to a trained .pt model. If omitted, the setup window is shown.",
    )
    parser.add_argument(
        "--no-labeler",
        action="store_true",
        help="Run preprocessing without opening the text-box GUI. Temporary rectified images are still cleaned up.",
    )
    parser.add_argument(
        "--review-each-mobile",
        action="store_true",
        help=(
            "Open perspective review for every Mobile result. By default, "
            "review opens only after a request from the text-labeling GUI or "
            "when automatic processing fails."
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Run the command-line entry point for this program.

    فارسی: نقطهٔ ورود خط فرمان این برنامه را اجرا می‌کند.
    """
    args = parse_args()

    if args.inputs:
        image_paths = collect_image_paths([Path(path) for path in args.inputs])
        review_each_mobile = args.review_each_mobile
        if args.model:
            model_path = Path(args.model).expanduser().resolve()
        else:
            default_model = discover_latest_model()
            root = Tk()
            root.withdraw()
            selected_model = filedialog.askopenfilename(
                title="Select trained perspective model",
                initialdir=str(default_model.parent if default_model else ROOT),
                filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")],
            )
            root.destroy()
            if not selected_model:
                return 0
            model_path = Path(selected_model).resolve()
    else:
        setup = PipelineSetupWindow().show()
        if setup is None:
            return 0
        model_path = setup.model_path
        image_paths = setup.image_paths
        review_each_mobile = (
            setup.review_each_mobile or args.review_each_mobile
        )

    if not model_path.exists():
        message = f"Model file was not found:\n{model_path}"
        print(message)
        show_message("error", "Model not found", message)
        return 1

    if not TEXT_LABELER_SCRIPT.exists():
        message = f"Text labeler GUI was not found:\n{TEXT_LABELER_SCRIPT}"
        print(message)
        show_message("error", "Labeler not found", message)
        return 1

    if not image_paths:
        print("No supported images selected.")
        return 0

    eligible_paths, eligibility_summary = filter_phase1_text_label_images(
        [str(path) for path in image_paths]
    )
    eligibility_summary["eligible_before_perspective_failures"] = len(
        eligible_paths
    )
    try:
        perspective_failure_registry = load_perspective_failure_registry(
            PERSPECTIVE_FAILED_REGISTRY
        )
    except ValueError as exc:
        print(exc)
        show_message("error", "Invalid perspective failure registry", str(exc))
        return 1
    eligible_paths, registered_failure_count = (
        exclude_registered_perspective_failures(
            eligible_paths,
            perspective_failure_registry,
        )
    )
    eligibility_summary["perspective_failed_unusable"] = (
        registered_failure_count
    )
    eligibility_summary["eligible_images"] = len(eligible_paths)
    eligibility_summary["excluded_images"] = (
        eligibility_summary["input_images"] - len(eligible_paths)
    )
    selected_paths = balanced_sample(
        eligible_paths,
        PHASE1_SAMPLE_RATIO,
        PHASE1_SAMPLE_SEED,
    )
    selection_state = Phase1SelectionState(
        eligible_paths=[Path(path) for path in eligible_paths],
        selected_paths=[Path(path) for path in selected_paths],
        registry=perspective_failure_registry,
        registry_path=PERSPECTIVE_FAILED_REGISTRY,
    )
    update_dynamic_eligibility_summary(eligibility_summary, selection_state)

    if not selection_state.selected_paths:
        message = (
            "No images remain after the Phase-1 eligibility filter.\n"
            "Rejected images, Mobile images without perspective labels, and "
            "registered perspective failures are excluded."
        )
        print(message)
        show_message("error", "No eligible images", message)
        return 0

    dirs = create_run_dirs()
    recovered_annotation_count = recover_historical_text_annotations(
        dirs["labeler_output"]
    )
    source_selection_path = write_phase1_source_selection(
        selection_state.selected_paths,
        dirs["run"],
        eligibility_summary,
        selection_state,
    )
    print(f"Model: {model_path}")
    print(f"Run: {dirs['run']}")
    print(f"Persistent text annotations: {dirs['labeler_output']}")
    if recovered_annotation_count:
        print(
            "Recovered labeled images from earlier run folders: "
            f"{recovered_annotation_count}"
        )
    print(
        f"Eligible images: {eligibility_summary['eligible_images']} / "
        f"{eligibility_summary['input_images']}"
    )
    print(
        "Registered perspective failures excluded: "
        f"{registered_failure_count}"
    )
    print(
        "Selected for Phase-1 text labeling: "
        f"{len(selection_state.selected_paths)}"
    )
    scanner_count = sum(
        1 for path in selection_state.selected_paths if is_scanned_image(path)
    )
    mobile_count = len(selection_state.selected_paths) - scanner_count
    print(f"Mobile through model/perspective: {mobile_count}")
    print(f"Scanner direct to text labeling: {scanner_count}")
    print(f"Review every Mobile result: {review_each_mobile}")
    print(f"Source selection: {source_selection_path}")

    model = YOLO(str(model_path)) if mobile_count else None
    results: list[PipelineResult] = []
    processing_queue = list(selection_state.selected_paths)
    queued_keys = {canonical_path_key(path) for path in processing_queue}
    queue_position = 0
    batch_number = 0
    prefetched_results: dict[str, PipelineResult] = {}

    def append_replacements(replacements: list[Path]) -> None:
        """Handle append replacements for this workflow.

        فارسی: عملیات «append replacements» را در این گردش‌کار انجام می‌دهد.
        """
        for replacement in replacements:
            key = canonical_path_key(replacement)
            if key in queued_keys:
                continue
            processing_queue.append(replacement)
            queued_keys.add(key)

    def register_skipped_perspective(result: PipelineResult) -> bool:
        """Handle register skipped perspective for this workflow.

        فارسی: عملیات «register skipped perspective» را در این گردش‌کار انجام می‌دهد.
        """
        if result.processing_mode != "perspective_failed_skipped":
            return False
        event_count_before = len(selection_state.recalculation_events)
        replacements = selection_state.mark_perspective_failed(
            result,
            dirs["run"],
        )
        append_replacements(replacements)
        update_dynamic_eligibility_summary(
            eligibility_summary,
            selection_state,
        )
        print(
            "    usable pool recalculated: "
            f"{len(selection_state.eligible_paths)} usable, "
            f"target {selection_state.target_count}, "
            f"{len(replacements)} replacement(s) queued"
        )
        return len(selection_state.recalculation_events) > event_count_before

    def refresh_run_reports(
        update_excel: bool = False,
    ) -> tuple[Path, Path, Path, Path]:
        """Refresh run reports for this workflow.

        فارسی: عملیات نوسازی «run reports» را در این گردش‌کار انجام می‌دهد.
        """
        update_dynamic_eligibility_summary(
            eligibility_summary,
            selection_state,
        )
        selection_path = write_phase1_source_selection(
            selection_state.selected_paths,
            dirs["run"],
            eligibility_summary,
            selection_state,
        )
        manifest = write_manifest(results, dirs["run"])
        summary = write_summary(
            results,
            dirs["run"],
            model_path,
            eligibility_summary,
            len(selection_state.selected_paths),
            review_each_mobile,
        )
        run_excel = dirs["run"] / SELECTION_RECALCULATION_XLSX.name
        if update_excel:
            run_excel, _ = write_selection_recalculation_reports(
                dirs["run"],
                selection_state,
                eligibility_summary,
                results,
            )
        return selection_path, manifest, summary, run_excel

    write_selection_recalculation_reports(
        dirs["run"],
        selection_state,
        eligibility_summary,
        results,
    )

    while queue_position < len(processing_queue):
        batch_number += 1
        batch_paths = processing_queue[
            queue_position:queue_position + TEXT_LABEL_BATCH_SIZE
        ]
        queue_position += len(batch_paths)
        if any(not is_scanned_image(path) for path in batch_paths):
            dirs["rectified"].mkdir(parents=True, exist_ok=True)
        batch_results: list[PipelineResult] = []
        batch_recalculated = False

        current_batch_count = max(
            batch_number,
            math.ceil(len(processing_queue) / TEXT_LABEL_BATCH_SIZE),
        )
        print(
            f"Batch {batch_number}/{current_batch_count}: "
            f"{len(batch_paths)} images"
        )
        for image_path in batch_paths:
            result_index = len(results) + 1
            print(f"[{result_index}/{len(processing_queue)}] {image_path}")
            result_key = canonical_path_key(image_path)
            result = prefetched_results.pop(result_key, None)
            if result is None:
                result = prepare_label_image_without_review(
                    model,
                    image_path,
                    result_index,
                    dirs,
                )
            else:
                print("    using prefetched label image")
            if not is_scanned_image(image_path):
                result = review_perspective_result(
                    result,
                    result_index,
                    dirs,
                    force_review=review_each_mobile,
                )
            results.append(result)
            batch_results.append(result)
            batch_recalculated = (
                register_skipped_perspective(result) or batch_recalculated
            )
            print(f"    {result.reason}")
            if result.perspective_review_required:
                print(
                    "    review decision: "
                    f"{result.perspective_review_decision}"
                )

        refresh_run_reports(update_excel=batch_recalculated)
        successful_batch = [
            item for item in batch_results
            if item.success and item.label_image_path is not None
        ]

        if successful_batch and not args.no_labeler:
            review_request_path = (
                dirs["run"]
                / f"perspective_review_request_batch_{batch_number:03d}.json"
            )
            preferred_source_path = None

        while successful_batch and not args.no_labeler:
            review_request_path.unlink(missing_ok=True)
            selection_json = write_labeler_selection(
                successful_batch,
                dirs["rectified"],
                dirs["run"],
                batch_number,
                preferred_source_path=preferred_source_path,
            )
            print(f"Text labeler selection: {selection_json}")
            print(
                "Text-box labeler is opening for this batch. "
                "Close it to continue with the next batch."
            )
            labeler_process = start_text_labeler(
                dirs["rectified"],
                dirs["labeler_output"],
                selection_json,
                review_request_path,
            )
            prefetched_count = prefetch_next_label_batch(
                processing_queue,
                queue_position,
                model,
                dirs,
                prefetched_results,
            )
            if prefetched_count:
                print(
                    f"Prepared {prefetched_count} image(s) for the next GUI "
                    "while the current labeler was open."
                )
            labeler_exit_code = int(labeler_process.wait())
            print(f"Text-box labeler closed with exit code {labeler_exit_code}.")
            snapshot_text_annotations(
                dirs["labeler_output"],
                dirs["labeler_snapshot"],
            )
            if labeler_exit_code != 0:
                cleanup_temporary_image_outputs(dirs)
                show_message(
                    "error",
                    "Labeler stopped",
                    f"The text labeler exited with code {labeler_exit_code}.",
                )
                return labeler_exit_code

            review_request = read_perspective_review_request(
                review_request_path
            )
            if review_request is None:
                break

            requested_source = Path(
                review_request.get("source_path", "")
            ).expanduser().resolve()
            requested_key = str(requested_source).casefold()
            requested_result = next(
                (
                    item for item in batch_results
                    if str(item.source_path.resolve()).casefold()
                    == requested_key
                ),
                None,
            )
            if requested_result is None:
                show_message(
                    "error",
                    "Perspective review failed",
                    "The requested source image was not found in this batch.",
                )
                break

            requested_index = next(
                index for index, item in enumerate(results, start=1)
                if canonical_path_key(item.source_path) == requested_key
            )
            requested_result = review_perspective_result(
                requested_result,
                requested_index,
                dirs,
                force_review=True,
            )
            print(
                "Perspective review completed for "
                f"{requested_result.source_path.name}: "
                f"{requested_result.perspective_review_decision}"
            )
            sync_perspective_decision_to_annotations(
                dirs["labeler_output"],
                requested_result,
            )
            perspective_was_removed = register_skipped_perspective(
                requested_result
            )

            refresh_run_reports(update_excel=perspective_was_removed)
            successful_batch = [
                item for item in batch_results
                if item.success and item.label_image_path is not None
            ]
            preferred_source_path = (
                requested_result.source_path
                if requested_result in successful_batch
                else None
            )

        cleanup_completed_batch_images(batch_results, dirs)

    cleanup_temporary_image_outputs(dirs)
    source_selection_path, manifest_path, summary_path, excel_path = (
        refresh_run_reports(update_excel=True)
    )
    successful_count = sum(1 for item in results if item.success)
    print(f"Manifest: {manifest_path}")
    print(f"Summary: {summary_path}")
    print(f"Selection recalculation Excel: {excel_path}")
    print(f"Current Excel report: {SELECTION_RECALCULATION_XLSX}")

    if successful_count == 0:
        message = (
            "The model did not create any temporary rectified images.\n"
            f"Check manifest in:\n{dirs['run']}"
        )
        print(message)
        show_message("error", "No rectified images", message)
        return 2

    if args.no_labeler:
        print("Text-box labeler was not opened because --no-labeler was used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
