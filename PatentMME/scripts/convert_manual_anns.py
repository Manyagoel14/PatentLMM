"""Convert Label Studio / COCO / native JSON into the FRCNN detection JSON.

Output format (same as the original `modify_frcnn_anns.py` input):

{
  "US....png": [
    {"bbox": [[x0, y0, x1, y1]], "category_id": 0},
    ...
  ]
}

bbox is in original image pixels. category_id: 0=node, 1=node_label,
2=figure_label, 3=text, 4=arrow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PatentMME.visual_det.frcnn.frcnn_common import (  # noqa: E402
    CLASS_NAMES,
    dump_json,
    flatten_bbox,
    iter_image_annotations,
    load_json,
    nest_bbox,
    normalize_detection_list,
)


def _image_stem_from_path(path: str) -> str:
    return Path(str(path).split("?")[0].replace("\\", "/")).name


def from_native(raw: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for image_id, anns in iter_image_annotations(raw):
        normalized = normalize_detection_list(anns)
        out[image_id] = [
            {"bbox": nest_bbox(ann["bbox"]), "category_id": ann["category_id"]}
            for ann in normalized
        ]
    return out


def from_coco(raw: dict) -> dict[str, list[dict]]:
    images = {img["id"]: img for img in raw["images"]}
    cat_map = {}
    for cat in raw.get("categories", []):
        name = str(cat["name"]).strip().lower().replace(" ", "_")
        aliases = {
            "nodelabel": "node_label",
            "node_label": "node_label",
            "figurelabel": "figure_label",
            "figure_label": "figure_label",
            "fig_label": "figure_label",
            "arrow": "arrow",
            "arrows": "arrow",
            "text": "text",
            "node": "node",
            "nodes": "node",
        }
        mapped = aliases.get(name)
        if mapped is None:
            # fall back to sequential 0..4 if names already match CLASS_NAMES
            mapped = name
        if mapped in CLASS_NAMES:
            cat_map[cat["id"]] = CLASS_NAMES.index(mapped)
        else:
            # assume already 1-based COCO ids matching our order
            cat_map[cat["id"]] = int(cat["id"]) - 1

    out: dict[str, list[dict]] = { _image_stem_from_path(img["file_name"]): [] for img in raw["images"] }
    for ann in raw.get("annotations", []):
        img = images[ann["image_id"]]
        image_id = _image_stem_from_path(img["file_name"])
        x, y, w, h = ann["bbox"]
        xyxy = [float(x), float(y), float(x + w), float(y + h)]
        cid = cat_map.get(ann["category_id"], int(ann["category_id"]) - 1)
        if cid < 0 or cid >= len(CLASS_NAMES):
            raise ValueError(f"COCO category_id {ann['category_id']} does not map to the five PATENTLMM classes")
        out.setdefault(image_id, []).append({"bbox": nest_bbox(xyxy), "category_id": cid})
    return out


def from_label_studio(raw: list | dict) -> dict[str, list[dict]]:
    tasks = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
    if not isinstance(tasks, list):
        raise ValueError("Label Studio export should be a list of tasks")

    out: dict[str, list[dict]] = {}
    for task in tasks:
        data = task.get("data") or {}
        image_field = data.get("image") or data.get("img") or data.get("ocr") or ""
        image_id = _image_stem_from_path(image_field)
        annotations = task.get("annotations") or []
        if not annotations and "result" in task:
            annotations = [{"result": task["result"]}]
        detections = []
        for annotation in annotations:
            for item in annotation.get("result", []):
                if item.get("type") not in {"rectanglelabels", "labels", "rectangle"}:
                    continue
                value = item.get("value") or {}
                labels = value.get("rectanglelabels") or value.get("labels") or []
                if not labels:
                    continue
                # Label Studio stores percentages of the original image
                orig_w = float(item.get("original_width") or 0) or 1.0
                orig_h = float(item.get("original_height") or 0) or 1.0
                x0 = float(value["x"]) / 100.0 * orig_w
                y0 = float(value["y"]) / 100.0 * orig_h
                x1 = x0 + float(value["width"]) / 100.0 * orig_w
                y1 = y0 + float(value["height"]) / 100.0 * orig_h
                detections.append(
                    {
                        "bbox": nest_bbox([x0, y0, x1, y1]),
                        "category": labels[0],
                    }
                )
        if image_id:
            normalized = normalize_detection_list(
                [{"bbox": flatten_bbox(d["bbox"]), "category": d["category"]} for d in detections]
            )
            out[image_id] = [
                {"bbox": nest_bbox(ann["bbox"]), "category_id": ann["category_id"]}
                for ann in normalized
            ]
    return out


def detect_format(raw) -> str:
    if isinstance(raw, list):
        return "labelstudio"
    if isinstance(raw, dict) and "images" in raw and "annotations" in raw:
        return "coco"
    if isinstance(raw, dict):
        return "native"
    raise ValueError("unrecognized annotation file format")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Label Studio JSON, COCO JSON, or native detection JSON")
    parser.add_argument("--output", required=True, help="Path to write native FRCNN detections JSON")
    parser.add_argument("--format", choices=["auto", "native", "coco", "labelstudio"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_json(args.input)
    fmt = args.format if args.format != "auto" else detect_format(raw)
    if fmt == "native":
        converted = from_native(raw)
    elif fmt == "coco":
        converted = from_coco(raw)
    else:
        converted = from_label_studio(raw)
    dump_json(converted, args.output, indent=2)
    n_boxes = sum(len(v) for v in converted.values())
    print(f"Wrote {len(converted)} images / {n_boxes} boxes ({fmt}) -> {args.output}")


if __name__ == "__main__":
    main()
