from pathlib import Path
import importlib.util
import json
import time


MODULE_PATH = Path(__file__).with_name("document_perspective_rectifier.py")
spec = importlib.util.spec_from_file_location("dpr", MODULE_PATH)
dpr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dpr)


def compact_candidate(item):
    if item is None:
        return None
    return {
        "method": f'{item.get("mask")}:{item.get("method")}',
        "confidence": round(float(item.get("confidence", 0)), 4),
        "area": item.get("area_ratio"),
        "bbox": [
            item.get("bbox_width_ratio"),
            item.get("bbox_height_ratio"),
        ],
        "inner": item.get("inner_slice_candidate"),
        "frame": item.get("image_frame_candidate"),
        "edge": item.get("edge_touch_count"),
        "outside": item.get("source_outside_count"),
        "recover": item.get("recoverable_edge_touch"),
        "content": item.get("content_score"),
        "evidence": item.get("invoice_evidence_score"),
        "table": item.get("table_score"),
        "text": item.get("text_component_count"),
        "stamp": item.get("stamp_dominance_score"),
        "color": item.get("colored_form_score"),
        "extent": item.get("content_extent_score"),
        "dark_border": item.get("dark_border_ratio"),
    }


def inspect_path(path):
    config = dpr.RectifierConfig()
    image = dpr.read_image_unicode(path)
    if image is None:
        return {"path": str(path), "error": "read_failed"}

    processing, _ = dpr.resize_for_processing(image, config.processing_max_dim)
    fast_masks = dpr.build_detection_masks(processing, config, include_slow=False)
    fast_candidates = dpr.collect_candidates_from_masks(
        fast_masks,
        processing,
        config,
        include_hough=False,
        include_standard_hough=False,
    )
    fast_candidates.sort(key=lambda item: item["confidence"], reverse=True)

    start = time.perf_counter()
    result = dpr.detect_document_quad(image, config)
    elapsed = time.perf_counter() - start

    return {
        "path": str(path),
        "elapsed": round(elapsed, 3),
        "success": result.success,
        "reason": result.reason,
        "method": result.method,
        "confidence": round(float(result.confidence), 4),
        "stages": result.metadata.get("stages_used"),
        "top_fast": [compact_candidate(item) for item in fast_candidates[:5]],
        "top_final": result.metadata.get("top_candidates"),
    }


def main():
    root = Path(__file__).parent
    patterns = [
        root / "raw-picture" / "Mobile" / "Typed",
        root / "raw-picture" / "Mobile" / "Handwritten",
        root / "raw-picture" / "Scanned" / "Typed",
        root / "raw-picture" / "Scanned" / "Handwritten",
    ]
    paths = []
    for folder in patterns:
        if folder.exists():
            paths.extend(sorted(folder.glob("*.jpg"))[:2])
            paths.extend(sorted(folder.glob("*.png"))[:2])

    for item in paths[:8]:
        print(json.dumps(inspect_path(item), ensure_ascii=True))


if __name__ == "__main__":
    main()
