from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import Tk, filedialog, messagebox

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PHASE_DIR = ROOT.parent
TEXT_LABELER_SCRIPT = PHASE_DIR / "light_text_annotator_gui.py"

MODEL_PATH = ROOT / "runs" / "invoice_segmentation_20260701_125405" / "weights" / "best.pt"
OUTPUT_ROOT = ROOT / "pipeline_outputs"
TEMP_RECTIFIED_DIR_NAME = "_temp_rectified_images"
KEEP_TEMP_RECTIFIED_IMAGES = False
SAVE_DEBUG_IMAGES = False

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

LABELER_INITIAL_ZOOM = "actual"
LABELER_DISPLAY_MAX_WIDTH = 1400
LABELER_DISPLAY_MAX_HEIGHT = 900

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PHASE_DIR))

from document_perspective_rectifier_v2 import (  # noqa: E402
    read_image_unicode,
    rectify_perspective,
    write_image_unicode,
)
from invoice_mask_postprocess import (  # noqa: E402
    clean_invoice_mask,
    draw_quad,
    invoice_quad_from_mask,
)


@dataclass
class PipelineResult:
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


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def normalize_for_json(path: Path) -> str:
    return str(path).replace("\\", "/")


def collect_image_paths(inputs: list[Path]) -> list[Path]:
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


def pick_images_with_dialog() -> list[Path]:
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
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", path.stem).strip(" ._")
    if not stem:
        stem = "image"
    return f"{index:05d}_{stem}"


def create_run_dirs() -> dict[str, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"invoice_pipeline_{timestamp}"
    dirs = {
        "run": run_dir,
        "rectified": run_dir / TEMP_RECTIFIED_DIR_NAME,
        "labeler_output": run_dir / "text_box_annotations",
    }
    if SAVE_DEBUG_IMAGES:
        dirs["debug_masks"] = run_dir / "debug_masks"
        dirs["debug_quads"] = run_dir / "debug_quads"

    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def predict_best_mask(model: YOLO, image: np.ndarray) -> tuple[np.ndarray | None, float | None]:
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
    image = read_image_unicode(image_path)
    if image is None:
        return PipelineResult(image_path, False, "could_not_read_image")

    height, width = image.shape[:2]
    result = PipelineResult(image_path, False, "not_processed", image_width=width, image_height=height)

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
        return result
    except Exception as exc:
        result.reason = f"error: {exc}"
        return result


def write_manifest(results: list[PipelineResult], run_dir: Path) -> Path:
    manifest_path = run_dir / "pipeline_manifest.csv"
    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "source_path",
                "success",
                "reason",
                "confidence",
                "image_width",
                "image_height",
                "rectified_width",
                "rectified_height",
                "temporary_rectified_path",
                "mask_path",
                "quad_preview_path",
                "quad_json",
            ]
        )
        for item in results:
            writer.writerow(
                [
                    str(item.source_path),
                    int(item.success),
                    item.reason,
                    "" if item.confidence is None else f"{item.confidence:.6f}",
                    item.image_width or "",
                    item.image_height or "",
                    item.rectified_width or "",
                    item.rectified_height or "",
                    str(item.rectified_path) if item.rectified_path else "",
                    str(item.mask_path) if item.mask_path else "",
                    str(item.quad_preview_path) if item.quad_preview_path else "",
                    json.dumps(item.quad, ensure_ascii=False) if item.quad else "",
                ]
            )
    return manifest_path


def write_summary(results: list[PipelineResult], run_dir: Path) -> Path:
    summary_path = run_dir / "pipeline_summary.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": str(MODEL_PATH),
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
        "temporary_rectified_images": {
            "folder_name": TEMP_RECTIFIED_DIR_NAME,
            "kept_after_labeling": KEEP_TEMP_RECTIFIED_IMAGES,
            "note": "Rectified images are temporary preprocessing files for the text-box labeler.",
        },
        "debug_images_saved": SAVE_DEBUG_IMAGES,
        "total_images": len(results),
        "successful_images": sum(1 for item in results if item.success),
        "failed_images": sum(1 for item in results if not item.success),
    }
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=4)
    return summary_path


def write_labeler_selection(rectified_paths: list[Path], rectified_dir: Path, run_dir: Path) -> Path:
    selection_path = run_dir / "text_labeler_selection.json"
    items = []
    for image_path in rectified_paths:
        relative_path = image_path.relative_to(rectified_dir)
        items.append({"relative_path": normalize_for_json(relative_path)})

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


def launch_text_labeler(rectified_dir: Path, output_dir: Path, selection_json: Path) -> int:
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
    ]
    creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    process = subprocess.Popen(command, cwd=str(PHASE_DIR), creationflags=creation_flags)
    return int(process.wait())


def cleanup_temporary_image_outputs(dirs: dict[str, Path]) -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect invoice, rectify perspective, then open text-box labeling GUI."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Image files or image folders. If empty, a Windows picker is shown.",
    )
    parser.add_argument(
        "--no-labeler",
        action="store_true",
        help="Run preprocessing without opening the text-box GUI. Temporary rectified images are still cleaned up.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not MODEL_PATH.exists():
        message = f"Model file was not found:\n{MODEL_PATH}"
        print(message)
        show_message("error", "Model not found", message)
        return 1

    if not TEXT_LABELER_SCRIPT.exists():
        message = f"Text labeler GUI was not found:\n{TEXT_LABELER_SCRIPT}"
        print(message)
        show_message("error", "Labeler not found", message)
        return 1

    if args.inputs:
        image_paths = collect_image_paths([Path(path) for path in args.inputs])
    else:
        image_paths = pick_images_with_dialog()

    if not image_paths:
        print("No supported images selected.")
        return 0

    dirs = create_run_dirs()
    print(f"Model: {MODEL_PATH}")
    print(f"Run: {dirs['run']}")
    print(f"Images: {len(image_paths)}")

    model = YOLO(str(MODEL_PATH))
    results: list[PipelineResult] = []

    for index, image_path in enumerate(image_paths, start=1):
        print(f"[{index}/{len(image_paths)}] {image_path}")
        result = process_one_image(model, image_path, index, dirs)
        results.append(result)
        print(f"    {result.reason}")

    manifest_path = write_manifest(results, dirs["run"])
    summary_path = write_summary(results, dirs["run"])
    rectified_paths = [item.rectified_path for item in results if item.success and item.rectified_path]

    print(f"Manifest: {manifest_path}")
    print(f"Summary: {summary_path}")
    print(f"Temporary rectified images prepared: {len(rectified_paths)}")

    if not rectified_paths:
        message = (
            "The model did not create any temporary rectified images.\n"
            f"Check manifest in:\n{dirs['run']}"
        )
        print(message)
        show_message("error", "No rectified images", message)
        cleanup_temporary_image_outputs(dirs)
        return 2

    selection_json = write_labeler_selection(rectified_paths, dirs["rectified"], dirs["run"])
    print(f"Text labeler selection: {selection_json}")

    if not args.no_labeler:
        print("Text-box labeler is opening. Close the labeler window when annotation is finished.")
        print(f"Annotation output: {dirs['labeler_output']}")
        print("Temporary rectified images will be deleted after the labeler closes.")
        labeler_exit_code = launch_text_labeler(dirs["rectified"], dirs["labeler_output"], selection_json)
        print(f"Text-box labeler closed with exit code {labeler_exit_code}.")
    else:
        print("Text-box labeler was not opened because --no-labeler was used.")

    cleanup_temporary_image_outputs(dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())