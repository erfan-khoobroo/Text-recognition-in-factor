from __future__ import annotations

import csv
from pathlib import Path

from ultralytics import YOLO
import ultralytics.data.dataset as yolo_dataset
import ultralytics.data.utils as data_utils


MAPPING_CSV = Path('D:\\py_projects\\Text-recognition-in-factor\\Phase 1 of the project - Dataset\\prespective-model\\runs\\invoice_segmentation_20260709_141701\\dataset_reference\\training_files_manifest.csv')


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
                "\n".join(missing) + "\n",
                encoding="utf-8",
            )
        return label_paths

    data_utils.img2label_paths = csv_img2label_paths
    yolo_dataset.img2label_paths = csv_img2label_paths


def main() -> None:
    install_csv_label_mapping()
    YOLO('yolov8n-seg.pt').train(
        data='D:\\py_projects\\Text-recognition-in-factor\\Phase 1 of the project - Dataset\\prespective-model\\runs\\invoice_segmentation_20260709_141701\\dataset_reference\\data.yaml',
        task="segment",
        imgsz=640,
        epochs=50,
        project='D:\\py_projects\\Text-recognition-in-factor\\Phase 1 of the project - Dataset\\prespective-model\\runs',
        name='invoice_segmentation_20260709_141701',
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
