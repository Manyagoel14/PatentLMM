"""Shared constants and geometry for the Faster R-CNN → PATENTMME pipeline.

Class IDs match the existing scripts (`get_num_nodes.py` treats node as 0)
and the five PATENTLMM visual-element categories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

CLASS_NAMES = ("node", "node_label", "figure_label", "text", "arrow")
NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_NAME = {idx: name for idx, name in enumerate(CLASS_NAMES)}
NUM_FG_CLASSES = len(CLASS_NAMES)
# torchvision Faster R-CNN: 0 = background, 1..5 = the classes above
TORCHVISION_NUM_CLASSES = NUM_FG_CLASSES + 1

DEFAULT_INPUT_SIZE = 384
DEFAULT_PATCH_SIZE = 16
DEFAULT_N_NODES = 25
NO_NODE_ID = -100


def n_patches_per_side(input_size: int = DEFAULT_INPUT_SIZE, patch_size: int = DEFAULT_PATCH_SIZE) -> int:
    return input_size // patch_size


def n_patches_total(input_size: int = DEFAULT_INPUT_SIZE, patch_size: int = DEFAULT_PATCH_SIZE) -> int:
    side = n_patches_per_side(input_size, patch_size)
    return side * side


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(obj: Any, path: str | Path, indent: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent)


def flatten_bbox(bbox: list) -> list[float]:
    """Accept `[x0,y0,x1,y1]` or `[[x0,y0,x1,y1]]` from the original FRCNN JSON."""
    if not bbox:
        raise ValueError("empty bbox")
    if isinstance(bbox[0], (list, tuple)):
        bbox = list(bbox[0])
    if len(bbox) != 4:
        raise ValueError(f"bbox must have 4 values, got {bbox}")
    return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]


def nest_bbox(bbox: Iterable[float]) -> list[list[float]]:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    return [[x0, y0, x1, y1]]


def clamp_xyxy(bbox: list[float], width: float, height: float) -> list[float]:
    x0, y0, x1, y1 = bbox
    x0 = min(max(x0, 0.0), width)
    y0 = min(max(y0, 0.0), height)
    x1 = min(max(x1, 0.0), width)
    y1 = min(max(y1, 0.0), height)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def scale_xyxy_to_input(bbox: list[float], orig_w: float, orig_h: float, input_size: int) -> list[float]:
    x0, y0, x1, y1 = bbox
    sx = input_size / float(orig_w)
    sy = input_size / float(orig_h)
    scaled = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
    return clamp_xyxy(scaled, input_size, input_size)


def category_id_from_ann(ann: dict) -> int:
    if "category_id" in ann and ann["category_id"] is not None:
        cid = int(ann["category_id"])
        if cid in ID_TO_NAME:
            return cid
        # COCO-style 1-based ids
        if cid - 1 in ID_TO_NAME:
            return cid - 1
        raise ValueError(f"unknown category_id {ann['category_id']}")
    if "category" in ann:
        name = str(ann["category"]).strip().lower().replace(" ", "_").replace("-", "_")
        aliases = {
            "nodelabel": "node_label",
            "node_labels": "node_label",
            "figurelabel": "figure_label",
            "figure_labels": "figure_label",
            "fig_label": "figure_label",
            "arrows": "arrow",
            "nodes": "node",
        }
        name = aliases.get(name, name)
        if name not in NAME_TO_ID:
            raise ValueError(f"unknown category name {ann['category']!r}")
        return NAME_TO_ID[name]
    raise ValueError(f"annotation missing category: {ann}")


def iter_image_annotations(raw: dict) -> Iterable[tuple[str, list[dict]]]:
    for key, value in raw.items():
        if key.startswith("_"):
            continue
        if isinstance(value, dict) and "detections" in value:
            yield key, value["detections"]
        elif isinstance(value, list):
            yield key, value


def normalize_detection_list(anns: list[dict]) -> list[dict]:
    out = []
    for ann in anns:
        bbox = flatten_bbox(ann["bbox"])
        out.append(
            {
                "bbox": bbox,
                "category_id": category_id_from_ann(ann),
                **({"score": float(ann["score"])} if "score" in ann else {}),
            }
        )
    return out


def bbox_to_patches(
    bbox: list[float],
    input_size: int = DEFAULT_INPUT_SIZE,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> list[int]:
    """Map an xyxy box in processed-image pixels to 1-based patch ids.

    Matches `patch_cls_gt.py` / `text_block_align_gt.py` (row-major, origin top-left).
    """
    n_x = input_size / patch_size
    x_min = max(bbox[0], 0.0)
    y_min = max(bbox[1], 0.0)
    x_max = min(bbox[2], float(input_size - 1))
    y_max = min(bbox[3], float(input_size - 1))
    if x_max <= x_min or y_max <= y_min:
        return []

    start_id = int((y_min // patch_size) * n_x + (x_min // patch_size) + 1)
    end_id = int((y_max // patch_size) * n_x + (x_max // patch_size) + 1)
    width_patches = int((x_max - x_min) // patch_size) + 1
    max_patch = n_patches_total(input_size, patch_size)

    patches: list[int] = []
    row = -1
    while True:
        row += 1
        new_row = int(start_id + n_x * row)
        if new_row > end_id:
            break
        patches.extend(range(new_row, new_row + width_patches))

    return sorted({p for p in patches if 1 <= p <= max_patch})
