"""Label invoice outlines and prepare reproducible YOLO segmentation runs.

English:
    The GUI asks for the source-image folder, stores polygon annotations in
    ``dataset/labels.csv`` as the annotation source of truth, writes a deterministic
    train/validation split, and prepares run-local training files with provenance.
    Source images are referenced by path (or hard link when explicitly prepared)
    and are never modified by this program.

فارسی:
    این رابط پوشهٔ تصاویر منبع را از کاربر می‌گیرد، چندضلعی دور فاکتور را در
    ``dataset/labels.csv`` به‌عنوان مرجع اصلی برچسب‌ها ذخیره می‌کند، تقسیم
    آموزش/اعتبارسنجی قابل بازتولید می‌سازد و فایل‌های هر اجرای آموزش را همراه
    منشأ داده آماده می‌کند. تصاویر اصلی در این برنامه تغییر یا حذف نمی‌شوند.
"""

from __future__ import annotations

import csv
import random
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import (
    BOTH,
    END,
    LEFT,
    RIGHT,
    Button,
    Canvas,
    Entry,
    Frame,
    Label,
    Listbox,
    StringVar,
    Tk,
    filedialog,
    messagebox,
    ttk,
)

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
LABELS_CSV = DATASET_DIR / "labels.csv"
CURRENT_SPLIT_CSV = DATASET_DIR / "current_split.csv"
SOURCE_PATH_TXT = DATASET_DIR / "source_image_folder.txt"
RUNS_DIR = ROOT / "runs"

# Legacy paths are read only for migrating the first YOLO txt labels to CSV.
LEGACY_IMAGES_ALL = DATASET_DIR / "images" / "all"
LEGACY_LABELS_ALL = DATASET_DIR / "labels" / "all"
LEGACY_METADATA_CSV = DATASET_DIR / "metadata.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = ["invoice"]
SUBSET_NAMES = ["standard", "excel_simple"]
CSV_FIELDS = ["image_path", "image_name", "subset", "class_id", "points"]


@dataclass
class ImageItem:
    """Represent one source image and its polygon-label state.

    فارسی: یک تصویر منبع و وضعیت برچسب چندضلعی آن را نمایش می‌دهد.
    """
    path: Path
    subset: str = "standard"
    points: list[tuple[float, float]] = field(default_factory=list)

    @property
    def is_labeled(self) -> bool:
        """Return whether labeled for this workflow.

        فارسی: عملیات بررسی شرط «labeled» را در این گردش‌کار انجام می‌دهد.
        """
        return len(self.points) >= 3


@dataclass
class TrainingReference:
    """Record training-run provenance without duplicating source data.

    فارسی: منشأ اجرای آموزش را بدون تکثیر دادهٔ منبع ثبت می‌کند.
    """
    data_yaml: Path
    reference_dir: Path
    train_list: Path
    val_list: Path
    mapping_csv: Path
    training_script: Path
    train_count: int
    val_count: int


def ensure_dirs() -> None:
    """Handle ensure dirs for this workflow.

    فارسی: عملیات «ensure dirs» را در این گردش‌کار انجام می‌دهد.
    """
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)


def path_key(path: Path) -> str:
    """Handle path key for this workflow.

    فارسی: عملیات «path key» را در این گردش‌کار انجام می‌دهد.
    """
    return str(path.expanduser().resolve()).casefold()


def supported_images(folder: Path) -> list[Path]:
    """Handle supported images for this workflow.

    فارسی: عملیات «supported images» را در این گردش‌کار انجام می‌دهد.
    """
    if not folder.exists():
        return []
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def clamp01(value: float) -> float:
    """Handle clamp01 for this workflow.

    فارسی: عملیات «clamp01» را در این گردش‌کار انجام می‌دهد.
    """
    return max(0.0, min(1.0, value))


def normalized_point_string(points: list[tuple[float, float]], image_size: tuple[int, int]) -> str:
    """Handle normalized point string for this workflow.

    فارسی: عملیات «normalized point string» را در این گردش‌کار انجام می‌دهد.
    """
    width, height = image_size
    pairs = []
    for x_value, y_value in points:
        pairs.append(f"{clamp01(x_value / width):.6f},{clamp01(y_value / height):.6f}")
    return ";".join(pairs)


def points_from_normalized_string(text: str, image_size: tuple[int, int]) -> list[tuple[float, float]]:
    """Handle points from normalized string for this workflow.

    فارسی: عملیات «points from normalized string» را در این گردش‌کار انجام می‌دهد.
    """
    if not text.strip():
        return []
    width, height = image_size
    points: list[tuple[float, float]] = []
    for pair in text.split(";"):
        if not pair.strip():
            continue
        x_text, y_text = pair.split(",", 1)
        points.append((clamp01(float(x_text)) * width, clamp01(float(y_text)) * height))
    return points


def yolo_label_from_points(points: list[tuple[float, float]], image_size: tuple[int, int]) -> str:
    """Handle yolo label from points for this workflow.

    فارسی: عملیات «yolo label from points» را در این گردش‌کار انجام می‌دهد.
    """
    width, height = image_size
    normalized = []
    for x_value, y_value in points:
        normalized.append(clamp01(x_value / width))
        normalized.append(clamp01(y_value / height))
    values = " ".join(f"{value:.6f}" for value in normalized)
    return f"0 {values}\n"


def read_legacy_metadata() -> dict[str, str]:
    """Read legacy metadata for this workflow.

    فارسی: عملیات خواندن «legacy metadata» را در این گردش‌کار انجام می‌دهد.
    """
    if not LEGACY_METADATA_CSV.exists():
        return {}
    with LEGACY_METADATA_CSV.open("r", newline="", encoding="utf-8") as file:
        return {row["image"]: row.get("subset", "standard") for row in csv.DictReader(file)}


def read_label_rows() -> dict[str, dict[str, str]]:
    """Read label rows for this workflow.

    فارسی: عملیات خواندن «label rows» را در این گردش‌کار انجام می‌دهد.
    """
    if not LABELS_CSV.exists():
        return {}
    rows: dict[str, dict[str, str]] = {}
    with LABELS_CSV.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            image_path = row.get("image_path", "").strip()
            if image_path:
                rows[path_key(Path(image_path))] = row
    return rows


def label_csv_row(item: ImageItem) -> dict[str, str]:
    """Handle label csv row for this workflow.

    فارسی: عملیات «label csv row» را در این گردش‌کار انجام می‌دهد.
    """
    with Image.open(item.path) as image:
        points_text = normalized_point_string(item.points, image.size)
    return {
        "image_path": str(item.path),
        "image_name": item.path.name,
        "subset": item.subset,
        "class_id": "0",
        "points": points_text,
    }


def write_labels_csv(
    items: list[ImageItem],
    path: Path = LABELS_CSV,
    preserve_unloaded: bool | None = None,
) -> None:
    """Persist polygon labels to the canonical labels CSV.

    فارسی: برچسب‌های چندضلعی را در CSV مرجع ذخیره می‌کند.
    """
    ensure_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    keep_existing = path == LABELS_CSV if preserve_unloaded is None else preserve_unloaded

    rows_by_path: dict[str, dict[str, str]] = {}
    if keep_existing and path.exists():
        with path.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                image_path = row.get("image_path", "").strip()
                if image_path:
                    rows_by_path[path_key(Path(image_path))] = {
                        field: row.get(field, "") for field in CSV_FIELDS
                    }

    for item in items:
        key = path_key(item.path)
        if item.is_labeled:
            rows_by_path[key] = label_csv_row(item)
        else:
            rows_by_path.pop(key, None)

    rows = sorted(rows_by_path.values(), key=lambda row: row.get("image_path", "").casefold())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_legacy_yolo_points(image_path: Path, image_size: tuple[int, int]) -> list[tuple[float, float]]:
    """Load legacy yolo points for this workflow.

    فارسی: عملیات بارگذاری «legacy yolo points» را در این گردش‌کار انجام می‌دهد.
    """
    label_path = LEGACY_LABELS_ALL / f"{image_path.stem}.txt"
    if not label_path.exists():
        return []
    parts = label_path.read_text(encoding="utf-8").strip().split()
    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
        return []
    width, height = image_size
    values = [float(value) for value in parts[1:]]
    return [(clamp01(values[i]) * width, clamp01(values[i + 1]) * height) for i in range(0, len(values), 2)]


def load_items(source_dir: Path) -> list[ImageItem]:
    """Load items for this workflow.

    فارسی: عملیات بارگذاری «items» را در این گردش‌کار انجام می‌دهد.
    """
    ensure_dirs()
    label_rows = read_label_rows()
    legacy_metadata = read_legacy_metadata()
    items: list[ImageItem] = []

    for path in supported_images(source_dir):
        subset = legacy_metadata.get(path.name, "standard")
        points: list[tuple[float, float]] = []
        row = label_rows.get(path_key(path))
        with Image.open(path) as image:
            image_size = image.size
        if row:
            subset = row.get("subset") or subset
            points = points_from_normalized_string(row.get("points", ""), image_size)
        elif LEGACY_LABELS_ALL.exists():
            points = load_legacy_yolo_points(path, image_size)
        items.append(ImageItem(path=path, subset=subset, points=points))

    write_labels_csv(items)
    return items


def split_labeled_items(
    items: list[ImageItem],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[ImageItem], list[ImageItem]]:
    """Handle split labeled items for this workflow.

    فارسی: عملیات «split labeled items» را در این گردش‌کار انجام می‌دهد.
    """
    labeled = [item for item in items if item.is_labeled]
    if not labeled:
        raise RuntimeError("No CSV-labeled images found.")

    rng = random.Random(seed)
    train_items: list[ImageItem] = []
    val_items: list[ImageItem] = []

    for subset in SUBSET_NAMES:
        group = [item for item in labeled if item.subset == subset]
        rng.shuffle(group)
        val_count = max(1, round(len(group) * val_ratio)) if len(group) >= 5 else max(0, round(len(group) * val_ratio))
        val_items.extend(group[:val_count])
        train_items.extend(group[val_count:])

    remaining = [item for item in labeled if item.subset not in SUBSET_NAMES]
    rng.shuffle(remaining)
    split_at = round(len(remaining) * val_ratio)
    val_items.extend(remaining[:split_at])
    train_items.extend(remaining[split_at:])

    if not val_items and len(train_items) > 1:
        val_items.append(train_items.pop())
    if not train_items and len(val_items) > 1:
        train_items.append(val_items.pop())
    return train_items, val_items


def write_current_split(train_items: list[ImageItem], val_items: list[ImageItem]) -> None:
    """Write current split for this workflow.

    فارسی: عملیات نوشتن «current split» را در این گردش‌کار انجام می‌دهد.
    """
    with CURRENT_SPLIT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "image_path", "subset"])
        writer.writeheader()
        for split_name, split_items in [("train", train_items), ("val", val_items)]:
            for item in split_items:
                writer.writerow({"split": split_name, "image_path": str(item.path), "subset": item.subset})


def unique_run_dir() -> Path:
    """Handle unique run dir for this workflow.

    فارسی: عملیات «unique run dir» را در این گردش‌کار انجام می‌دهد.
    """
    ensure_dirs()
    base_name = datetime.now().strftime("invoice_segmentation_%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / base_name
    suffix = 2
    while run_dir.exists():
        run_dir = RUNS_DIR / f"{base_name}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_path_list(path: Path, items: list[ImageItem]) -> None:
    """Write path list for this workflow.

    فارسی: عملیات نوشتن «path list» را در این گردش‌کار انجام می‌دهد.
    """
    path.write_text("\n".join(str(item.path) for item in items) + "\n", encoding="utf-8")


def yaml_path(path: Path) -> str:
    """Handle yaml path for this workflow.

    فارسی: عملیات «yaml path» را در این گردش‌کار انجام می‌دهد.
    """
    return str(path).replace("\\", "/")


def write_data_yaml(data_yaml: Path, train_list: Path, val_list: Path) -> None:
    """Write data yaml for this workflow.

    فارسی: عملیات نوشتن «data yaml» را در این گردش‌کار انجام می‌دهد.
    """
    text = "\n".join(
        [
            f"path: {yaml_path(data_yaml.parent)}",
            f"train: {yaml_path(train_list)}",
            f"val: {yaml_path(val_list)}",
            "nc: 1",
            "names:",
            "  0: invoice",
            "",
        ]
    )
    data_yaml.write_text(text, encoding="utf-8")


def py_string(value: str | Path) -> str:
    """Handle py string for this workflow.

    فارسی: عملیات «py string» را در این گردش‌کار انجام می‌دهد.
    """
    return repr(str(value))


def write_training_script(
    script_path: Path,
    mapping_csv: Path,
    data_yaml: Path,
    model_name: str,
    epochs: int,
    run_name: str,
) -> None:
    """Write training script for this workflow.

    فارسی: عملیات نوشتن «training script» را در این گردش‌کار انجام می‌دهد.
    """
    script_text = f'''from __future__ import annotations

import csv
from pathlib import Path

from ultralytics import YOLO
import ultralytics.data.dataset as yolo_dataset
import ultralytics.data.utils as data_utils


MAPPING_CSV = Path({py_string(mapping_csv)})


def normalized_path(value: str) -> str:
    return str(Path(value).expanduser().resolve()).casefold()


def install_csv_label_mapping() -> None:
    mapping = dict()
    with MAPPING_CSV.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            mapping[normalized_path(row["source_image_path"])] = row["yolo_label_path"]

    original_img2label_paths = data_utils.img2label_paths

    def csv_img2label_paths(img_paths, label_dir="labels", suffix=".txt"):
        label_paths = []
        missing = []
        for image_path in img_paths:
            label_path = mapping.get(normalized_path(image_path))
            if label_path is None:
                missing.append(str(image_path))
                label_path = original_img2label_paths([image_path], label_dir=label_dir, suffix=suffix)[0]
            label_paths.append(label_path)
        if missing:
            MAPPING_CSV.with_name("missing_label_mapping.txt").write_text(
                "\\n".join(missing) + "\\n",
                encoding="utf-8",
            )
        return label_paths

    data_utils.img2label_paths = csv_img2label_paths
    yolo_dataset.img2label_paths = csv_img2label_paths


def main() -> None:
    install_csv_label_mapping()
    YOLO({py_string(model_name)}).train(
        data={py_string(data_yaml)},
        task="segment",
        imgsz=640,
        epochs={epochs},
        project={py_string(RUNS_DIR)},
        name={py_string(run_name)},
        exist_ok=True,
        workers=0,
        degrees=12,
        translate=0.08,
        scale=0.25,
        shear=2.0,
        perspective=0.0012,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.30,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.12,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=10,
        patience=25,
    )


if __name__ == "__main__":
    main()
'''
    script_path.write_text(script_text, encoding="utf-8")


def prepare_training_run(
    items: list[ImageItem],
    run_dir: Path,
    model_name: str,
    epochs: int,
) -> TrainingReference:
    """Create a run-local, provenance-aware training package.

    فارسی: بستهٔ آموزش مستقل هر اجرا را همراه اطلاعات منشأ داده آماده می‌کند.
    """
    train_items, val_items = split_labeled_items(items)
    reference_dir = run_dir / "dataset_reference"
    labels_dir = reference_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = reference_dir / "data.yaml"
    train_list = reference_dir / "train_image_paths.txt"
    val_list = reference_dir / "val_image_paths.txt"
    mapping_csv = reference_dir / "training_files_manifest.csv"
    training_script = run_dir / "train_with_csv_labels.py"

    write_labels_csv(items, reference_dir / "labels.csv")
    write_path_list(train_list, train_items)
    write_path_list(val_list, val_items)
    if SOURCE_PATH_TXT.exists():
        (reference_dir / "source_image_folder.txt").write_text(SOURCE_PATH_TXT.read_text(encoding="utf-8"), encoding="utf-8")

    with mapping_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["split", "source_image_path", "yolo_label_path", "subset", "csv_label_source"],
        )
        writer.writeheader()
        index = 1
        for split_name, split_items in [("train", train_items), ("val", val_items)]:
            for item in split_items:
                yolo_label = labels_dir / f"{index:05d}_{item.path.stem}.txt"
                with Image.open(item.path) as image:
                    yolo_label.write_text(yolo_label_from_points(item.points, image.size), encoding="utf-8")
                writer.writerow(
                    {
                        "split": split_name,
                        "source_image_path": str(item.path),
                        "yolo_label_path": str(yolo_label),
                        "subset": item.subset,
                        "csv_label_source": str(reference_dir / "labels.csv"),
                    }
                )
                index += 1

    write_data_yaml(data_yaml, train_list, val_list)
    write_training_script(training_script, mapping_csv, data_yaml, model_name, epochs, run_dir.name)
    return TrainingReference(data_yaml, reference_dir, train_list, val_list, mapping_csv, training_script, len(train_items), len(val_items))


class InvoiceSegmentationUI:
    """Provide polygon labeling, split creation, and training controls.

    فارسی: برچسب‌گذاری چندضلعی، ساخت تقسیم داده و کنترل آموزش را فراهم می‌کند.
    """
    def __init__(self) -> None:
        """Initialize the instance and its workflow state.

        فارسی: نمونه و وضعیت موردنیاز گردش‌کار را مقداردهی اولیه می‌کند.
        """
        ensure_dirs()
        self.root = Tk()
        self.root.title("Invoice Segmentation Starter")
        self.root.geometry("1200x820")
        self.root.minsize(980, 620)

        self.items: list[ImageItem] = []
        self.current_index = 0
        self.current_image: Image.Image | None = None
        self.tk_image: ImageTk.PhotoImage | None = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.points: list[tuple[float, float]] = []
        self.subset_var = StringVar(value="standard")
        self.epochs_var = StringVar(value="50")
        self.model_var = StringVar(value="yolov8n-seg.pt")
        self.source_dir: Path | None = None

        self._build_layout()
        self.choose_image_folder(initial=True)

    def _build_layout(self) -> None:
        """Handle build layout for this workflow.

        فارسی: عملیات «build layout» را در این گردش‌کار انجام می‌دهد.
        """
        main = Frame(self.root)
        main.pack(fill=BOTH, expand=True)

        left = Frame(main, width=280)
        left.pack(side=LEFT, fill="y", padx=8, pady=8)

        right = Frame(main)
        right.pack(side=RIGHT, fill=BOTH, expand=True, padx=8, pady=8)

        Button(left, text="Choose image folder", command=self.choose_image_folder).pack(fill="x", pady=3)
        Button(left, text="Save CSV label", command=self.save_label).pack(fill="x", pady=3)
        Button(left, text="Clear polygon", command=self.clear_polygon).pack(fill="x", pady=3)
        Button(left, text="Delete saved label", command=self.delete_saved_label).pack(fill="x", pady=3)
        Button(left, text="Undo point", command=self.undo_point).pack(fill="x", pady=3)

        Label(left, text="Sample type").pack(anchor="w", pady=(12, 2))
        subset_box = ttk.Combobox(left, textvariable=self.subset_var, values=SUBSET_NAMES, state="readonly")
        subset_box.pack(fill="x")
        subset_box.bind("<<ComboboxSelected>>", lambda _event: self.update_subset())

        Button(left, text="Previous", command=self.previous_image).pack(fill="x", pady=(12, 3))
        Button(left, text="Next", command=self.next_image).pack(fill="x", pady=3)

        Label(left, text="Training").pack(anchor="w", pady=(12, 2))
        Label(left, text="Base model").pack(anchor="w")
        Entry(left, textvariable=self.model_var).pack(fill="x")
        Label(left, text="Epochs").pack(anchor="w")
        Entry(left, textvariable=self.epochs_var).pack(fill="x")
        Button(left, text="Create train/val path lists", command=self.create_split).pack(fill="x", pady=(8, 3))
        Button(left, text="Train model", command=self.train_model, bg="#1f8f4d", fg="white").pack(fill="x", pady=3)

        self.status = Label(left, text="", wraplength=250, justify="left")
        self.status.pack(fill="x", pady=(10, 0))

        Label(left, text="Images").pack(anchor="w", pady=(12, 2))
        self.listbox = Listbox(left, height=10)
        self.listbox.pack(fill=BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)

        self.canvas = Canvas(right, bg="#222222", cursor="crosshair")
        self.canvas.pack(fill=BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.add_point)
        self.canvas.bind("<Button-3>", lambda _event: self.undo_point())
        self.canvas.bind("<Configure>", lambda _event: self.redraw())
        self.root.bind("<Control-s>", lambda _event: self.save_label())
        self.root.bind("<Control-Delete>", lambda _event: self.delete_saved_label())

    def run(self) -> None:
        """Handle run for this workflow.

        فارسی: عملیات «run» را در این گردش‌کار انجام می‌دهد.
        """
        self.root.mainloop()

    def set_status(self, text: str) -> None:
        """Set status for this workflow.

        فارسی: عملیات تنظیم «status» را در این گردش‌کار انجام می‌دهد.
        """
        self.status.config(text=text)

    def choose_image_folder(self, initial: bool = False) -> None:
        """Let the user choose image folder for this workflow.

        فارسی: عملیات انتخاب کاربر «image folder» را در این گردش‌کار انجام می‌دهد.
        """
        initial_dir = str(ROOT)
        if SOURCE_PATH_TXT.exists():
            previous = SOURCE_PATH_TXT.read_text(encoding="utf-8").strip()
            if previous:
                initial_dir = previous
        selected = filedialog.askdirectory(title="Select invoice image folder", initialdir=initial_dir)
        if not selected:
            if initial and SOURCE_PATH_TXT.exists():
                previous = SOURCE_PATH_TXT.read_text(encoding="utf-8").strip()
                if previous:
                    self.load_image_folder(Path(previous))
                    return
            self.set_status("Choose an image folder to start.")
            return
        self.load_image_folder(Path(selected))

    def load_image_folder(self, folder: Path) -> None:
        """Load image folder for this workflow.

        فارسی: عملیات بارگذاری «image folder» را در این گردش‌کار انجام می‌دهد.
        """
        self.source_dir = folder.expanduser().resolve()
        SOURCE_PATH_TXT.write_text(str(self.source_dir), encoding="utf-8")
        self.items = load_items(self.source_dir)
        self.current_index = 0
        self.refresh_list()
        self.show_current()
        self.set_status(f"Loaded {len(self.items)} images.\nLabels CSV: {LABELS_CSV}")

    def refresh_list(self) -> None:
        """Refresh list for this workflow.

        فارسی: عملیات نوسازی «list» را در این گردش‌کار انجام می‌دهد.
        """
        self.listbox.delete(0, END)
        for item in self.items:
            label_mark = "L" if item.is_labeled else "-"
            self.listbox.insert(END, f"[{label_mark}] {item.subset} | {item.path.name}")

    def current_item(self) -> ImageItem | None:
        """Handle current item for this workflow.

        فارسی: عملیات «current item» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.items:
            return None
        self.current_index = max(0, min(self.current_index, len(self.items) - 1))
        return self.items[self.current_index]

    def show_current(self) -> None:
        """Show current for this workflow.

        فارسی: عملیات نمایش «current» را در این گردش‌کار انجام می‌دهد.
        """
        item = self.current_item()
        if item is None:
            self.canvas.delete("all")
            self.current_image = None
            self.points = []
            self.set_status("Choose an image folder to start.")
            return

        self.subset_var.set(item.subset)
        self.points = list(item.points)
        self.current_image = Image.open(item.path).convert("RGB")
        self.redraw()
        self.set_status(f"{item.path.name}\nLeft click: add polygon point\nRight click: undo point")
        self.listbox.selection_clear(0, END)
        self.listbox.selection_set(self.current_index)

    def redraw(self) -> None:
        """Handle redraw for this workflow.

        فارسی: عملیات «redraw» را در این گردش‌کار انجام می‌دهد.
        """
        self.canvas.delete("all")
        if self.current_image is None:
            return

        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        img_w, img_h = self.current_image.size
        self.scale = min(canvas_w / img_w, canvas_h / img_h, 1.0)
        display_w = max(1, int(img_w * self.scale))
        display_h = max(1, int(img_h * self.scale))
        self.offset_x = (canvas_w - display_w) // 2
        self.offset_y = (canvas_h - display_h) // 2

        resized = self.current_image.resize((display_w, display_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(resized)
        self.canvas.create_image(self.offset_x, self.offset_y, anchor="nw", image=self.tk_image)

        if self.points:
            scaled = [(self.offset_x + x * self.scale, self.offset_y + y * self.scale) for x, y in self.points]
            if len(scaled) >= 2:
                self.canvas.create_line(*[coord for point in scaled for coord in point], fill="#00ff88", width=3)
            if len(scaled) >= 3:
                self.canvas.create_polygon(*[coord for point in scaled for coord in point], outline="#00ff88", fill="", width=3)
            for x_value, y_value in scaled:
                self.canvas.create_oval(x_value - 4, y_value - 4, x_value + 4, y_value + 4, fill="#ffdd33", outline="")

    def add_point(self, event) -> None:
        """Handle add point for this workflow.

        فارسی: عملیات «add point» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return
        x_value = (event.x - self.offset_x) / max(self.scale, 1e-6)
        y_value = (event.y - self.offset_y) / max(self.scale, 1e-6)
        width, height = self.current_image.size
        if 0 <= x_value <= width and 0 <= y_value <= height:
            self.points.append((x_value, y_value))
            self.redraw()

    def undo_point(self) -> None:
        """Handle undo point for this workflow.

        فارسی: عملیات «undo point» را در این گردش‌کار انجام می‌دهد.
        """
        if self.points:
            self.points.pop()
            self.redraw()

    def clear_polygon(self) -> None:
        """Clear polygon for this workflow.

        فارسی: عملیات پاک‌کردن «polygon» را در این گردش‌کار انجام می‌دهد.
        """
        self.points = []
        self.redraw()

    def delete_saved_label(self) -> None:
        """Delete the selected record for saved label for this workflow.

        فارسی: عملیات حذف رکورد انتخاب‌شده «saved label» را در این گردش‌کار انجام می‌دهد.
        """
        item = self.current_item()
        if item is None:
            return
        if not item.is_labeled and not self.points:
            self.set_status("No saved CSV label to delete for this image.")
            return

        confirmed = messagebox.askyesno(
            "Delete saved label",
            (
                "Delete the saved invoice polygon label for this image?\n\n"
                "This will immediately remove it from labels.csv."
            ),
        )
        if not confirmed:
            return

        item.points = []
        self.points = []
        write_labels_csv(self.items)
        self.refresh_list()
        self.redraw()
        self.set_status(f"Deleted CSV label for {item.path.name}.\n{LABELS_CSV}")

    def save_label(self) -> None:
        """Persist label for this workflow.

        فارسی: عملیات ذخیره «label» را در این گردش‌کار انجام می‌دهد.
        """
        item = self.current_item()
        if item is None or self.current_image is None:
            return
        if len(self.points) < 3:
            messagebox.showwarning("Polygon needed", "Draw at least 3 points around the invoice.")
            return
        item.points = list(self.points)
        item.subset = self.subset_var.get()
        write_labels_csv(self.items)
        self.refresh_list()
        self.set_status(f"Saved CSV label.\n{LABELS_CSV}")

    def update_subset(self) -> None:
        """Update subset for this workflow.

        فارسی: عملیات به‌روزرسانی «subset» را در این گردش‌کار انجام می‌دهد.
        """
        item = self.current_item()
        if item is None:
            return
        item.subset = self.subset_var.get()
        write_labels_csv(self.items)
        self.refresh_list()

    def previous_image(self) -> None:
        """Handle previous image for this workflow.

        فارسی: عملیات «previous image» را در این گردش‌کار انجام می‌دهد.
        """
        if self.items:
            self.current_index = max(0, self.current_index - 1)
            self.show_current()

    def next_image(self) -> None:
        """Handle next image for this workflow.

        فارسی: عملیات «next image» را در این گردش‌کار انجام می‌دهد.
        """
        if self.items:
            self.current_index = min(len(self.items) - 1, self.current_index + 1)
            self.show_current()

    def on_list_select(self, _event) -> None:
        """Handle the event for list select for this workflow.

        فارسی: عملیات مدیریت رویداد «list select» را در این گردش‌کار انجام می‌دهد.
        """
        selection = self.listbox.curselection()
        if selection:
            self.current_index = int(selection[0])
            self.show_current()

    def create_split(self) -> None:
        """Create split for this workflow.

        فارسی: عملیات ساخت «split» را در این گردش‌کار انجام می‌دهد.
        """
        try:
            train_items, val_items = split_labeled_items(self.items)
            write_current_split(train_items, val_items)
            self.set_status(f"Path split created.\ntrain: {len(train_items)}\nval: {len(val_items)}\n{CURRENT_SPLIT_CSV}")
            messagebox.showinfo("Path split created", f"train: {len(train_items)}\nval: {len(val_items)}")
        except Exception as exc:
            messagebox.showerror("Split failed", str(exc))

    def train_model(self) -> None:
        """Handle train model for this workflow.

        فارسی: عملیات «train model» را در این گردش‌کار انجام می‌دهد.
        """
        try:
            epochs = int(self.epochs_var.get())
            if epochs <= 0:
                raise ValueError("Epochs must be greater than zero.")
            model_name = self.model_var.get().strip() or "yolov8n-seg.pt"
            run_dir = unique_run_dir()
            training_reference = prepare_training_run(self.items, run_dir, model_name, epochs)
            command = [sys.executable, str(training_reference.training_script)]
            log_path = run_dir / "train_console.log"
            with log_path.open("w", encoding="utf-8") as log_file:
                subprocess.Popen(command, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT)
            self.set_status(
                "Training started.\n"
                f"run: {run_dir}\n"
                f"train: {training_reference.train_count} | val: {training_reference.val_count}\n"
                f"log: {log_path}"
            )
        except Exception as exc:
            messagebox.showerror("Training failed", str(exc))


if __name__ == "__main__":
    InvoiceSegmentationUI().run()
