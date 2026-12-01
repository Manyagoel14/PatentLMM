"""Build the PATENTMME Faster R-CNN-derived annotation files used by train.py.

Reads:
  - raw FRCNN detections (original image pixels, nested bbox)
  - patent figure images (for width/height when scaling)
  - LayoutLM-style OCR JSON (`input_ids` / `attention_mask` / `bbox` in 0-1000)

Writes the four files `train.py` loads (names match the original defaults):
  scaled_annotations.json
  pch_annotations.json
  new_combined_tna_annotations.json
  new_combined_nodeid_patches_map.json

OCR is not rewritten; pass the existing PaddleOCR JSON to `--ocr-file` /
`--ocr_file` in train.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PatentMME.visual_det.frcnn.frcnn_common import (  # noqa: E402
    DEFAULT_INPUT_SIZE,
    DEFAULT_N_NODES,
    DEFAULT_PATCH_SIZE,
    NO_NODE_ID,
    bbox_to_patches,
    dump_json,
    flatten_bbox,
    iter_image_annotations,
    load_json,
    normalize_detection_list,
    scale_xyxy_to_input,
)


def resolve_image_path(images_dir: Path, image_id: str) -> Path | None:
    path = images_dir / image_id
    if path.exists():
        return path
    stem = Path(image_id).stem
    for candidate in images_dir.glob(stem + ".*"):
        return candidate
    return None


def scaled_annotations_for_image(
    anns: list[dict],
    orig_w: int,
    orig_h: int,
    input_size: int,
) -> list[dict]:
    scaled = []
    for ann in normalize_detection_list(anns):
        box = scale_xyxy_to_input(ann["bbox"], orig_w, orig_h, input_size)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        # original modify_frcnn_anns.py subtracts a tiny value if 384.0 appears
        if input_size in box:
            box = [x - 0.001 if x == float(input_size) else x for x in box]
        scaled.append({"bbox": box, "category_id": ann["category_id"]})
    return scaled


def pch_from_scaled(scaled_anns: list[dict], input_size: int, patch_size: int) -> dict[str, list[int]]:
    cls_patches: dict[int, list[int]] = {}
    for ann in scaled_anns:
        patches = bbox_to_patches(ann["bbox"], input_size, patch_size)
        cid = int(ann["category_id"])
        cls_patches.setdefault(cid, []).extend(patches)
    return {str(cid): sorted(set(pids)) for cid, pids in cls_patches.items()}


def sort_nodes(scaled_anns: list[dict]) -> list[dict]:
    nodes = [ann for ann in scaled_anns if int(ann["category_id"]) == 0]
    nodes.sort(key=lambda a: (a["bbox"][1], a["bbox"][0], a["bbox"][3], a["bbox"][2]))
    return nodes[:DEFAULT_N_NODES]


def nodeid_patch_map(nodes: list[dict], input_size: int, patch_size: int) -> list[list[int]]:
    return [bbox_to_patches(node["bbox"], input_size, patch_size) for node in nodes]


def tna_for_image(
    ocr_entry: dict,
    node_patches: list[list[int]],
    input_size: int,
    patch_size: int,
) -> list[int]:
    bboxes = ocr_entry.get("bbox") or []
    if bboxes and isinstance(bboxes[0], list) and bboxes and isinstance(bboxes[0][0], list):
        token_boxes = bboxes[0]
    else:
        token_boxes = bboxes

    labels = []
    for token_box in token_boxes:
        box = flatten_bbox(token_box)
        if box == [0, 0, 0, 0] or box == [0.0, 0.0, 0.0, 0.0]:
            labels.append(NO_NODE_ID)
            continue
        pixel_box = ((np.array(box, dtype=np.float32) / 1000.0) * input_size).tolist()
        word_patches = set(bbox_to_patches(pixel_box, input_size, patch_size))
        assigned = NO_NODE_ID
        assigned_len = None
        for node_id, patches in enumerate(node_patches):
            if not patches or not (word_patches & set(patches)):
                continue
            if assigned_len is None or len(patches) < assigned_len:
                assigned = node_id
                assigned_len = len(patches)
        labels.append(assigned)
    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", default="./DATASET/edited_final_images_full")
    parser.add_argument("--frcnn-anns", help="Raw detections JSON from infer_frcnn.py or convert_manual_anns.py", default="PatentMME/visual_det/yolo/final_full_yolo_infer.json") #actually it's yolo anns
    parser.add_argument("--ocr-file",help="LayoutLM OCR JSON (e.g. ocr_paddle_straight_6.json)",default="./DATASET/ocr.json")
    parser.add_argument("--output-dir", help="Directory for the four PATENTMME annotation files",default="PatentMME/annotations")
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--already-scaled", action="store_true", help="Input boxes are already in input_size pixels and flat")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_frcnn = load_json(args.frcnn_anns)
    ocr = load_json(args.ocr_file)

    scaled_all: dict[str, list[dict]] = {}
    pch_all: dict[str, dict[str, list[int]]] = {}
    tna_all: dict[str, list[int]] = {}
    nodeid_all: dict[str, list[list[int]]] = {}

    skipped_images = 0
    for image_id, anns in tqdm(list(iter_image_annotations(raw_frcnn)), desc="patentmme anns"):
        if args.already_scaled:
            scaled = []
            for ann in normalize_detection_list(anns):
                box = list(ann["bbox"])
                if args.input_size in box:
                    box = [x - 0.001 if x == float(args.input_size) else x for x in box]
                scaled.append({"bbox": box, "category_id": ann["category_id"]})
        else:
            img_path = resolve_image_path(images_dir, image_id)
            if img_path is None:
                skipped_images += 1
                continue
            with Image.open(img_path) as img:
                orig_w, orig_h = img.size
            scaled = scaled_annotations_for_image(anns, orig_w, orig_h, args.input_size)

        scaled_all[image_id] = scaled
        pch_all[image_id] = pch_from_scaled(scaled, args.input_size, args.patch_size)
        nodes = sort_nodes(scaled)
        node_patches = nodeid_patch_map(nodes, args.input_size, args.patch_size)
        nodeid_all[image_id] = node_patches
        if image_id in ocr:
            tna_all[image_id] = tna_for_image(ocr[image_id], node_patches, args.input_size, args.patch_size)

    dump_json(scaled_all, output_dir / "scaled_annotations.json")
    dump_json(pch_all, output_dir / "pch_annotations.json")
    dump_json(tna_all, output_dir / "new_combined_tna_annotations.json")
    dump_json(nodeid_all, output_dir / "new_combined_nodeid_patches_map.json")

    print(
        f"Wrote {len(scaled_all)} scaled images, {len(pch_all)} pch, "
        f"{len(tna_all)} tna, {len(nodeid_all)} nodeid maps -> {output_dir}"
    )
    if skipped_images:
        print(f"skipped {skipped_images} detections whose images were not found in {images_dir}")
    missing_ocr = set(scaled_all) - set(tna_all)
    if missing_ocr:
        print(f"{len(missing_ocr)} images had detections but no OCR entry (TNA omitted for those)")


if __name__ == "__main__":
    main()
