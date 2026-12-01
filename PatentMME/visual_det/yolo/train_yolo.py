"""Train YOLO on manually annotated patent figures.

The original Faster R-CNN pipeline used five classes:
node, node_label, figure_label, text, arrow.

This version keeps the same source annotation JSON, image-level split,
seed, validation ratio, batch size, worker count, device argument, and
output-directory concept, but trains Ultralytics YOLO26 medium instead
of matching Faster R-CNN's learning rate and 640px nano YOLO settings.

YOLO requires labels in normalized:
<class_id> <x_center> <y_center> <width> <height>
format. The conversion is performed automatically in a temporary dataset
inside the output directory, so the original annotation JSON is untouched.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PatentMME.visual_det.yolo.frcnn_common import (  # noqa: E402
    flatten_bbox,
    iter_image_annotations,
    load_json,
    normalize_detection_list,
)


CLASS_NAMES = [
    "node",
    "node_label",
    "figure_label",
    "text",
    "arrow",
]


def split_indices(n: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    idxs = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    n_val = max(1, int(round(n * val_ratio))) if n > 1 else 0
    return idxs[n_val:], idxs[:n_val]


def build_items(images_dir: Path, anns: dict[str, list[dict]]):
    """Build the same image/annotation list used by the old FRCNN dataset."""
    items = []

    for image_id, raw_anns in iter_image_annotations(anns):
        path = images_dir / image_id
        if not path.exists():
            print(f"warning: missing image {path}, skipping")
            continue

        detections = normalize_detection_list(raw_anns)
        if not detections:
            print(f"warning: no boxes for {image_id}, skipping")
            continue

        items.append((image_id, path, detections))

    if not items:
        raise FileNotFoundError(
            f"no annotated images found under {images_dir}"
        )

    return items


def write_yolo_label(
    label_path: Path,
    image_width: int,
    image_height: int,
    detections: list[dict],
) -> None:
    """Convert the existing absolute xyxy annotations to YOLO xywh format."""
    lines = []

    for det in detections:
        x0, y0, x1, y1 = flatten_bbox(det["bbox"])

        # Keep the same clipping behavior as the original dataset.
        x0 = min(max(float(x0), 0.0), image_width - 1)
        y0 = min(max(float(y0), 0.0), image_height - 1)
        x1 = min(max(float(x1), x0 + 1.0), image_width)
        y1 = min(max(float(y1), y0 + 1.0), image_height)

        category_id = int(det["category_id"])
        if not 0 <= category_id < len(CLASS_NAMES):
            raise ValueError(
                f"category_id={category_id} is outside the expected "
                f"five-class range 0..{len(CLASS_NAMES) - 1}"
            )

        x_center = ((x0 + x1) / 2.0) / image_width
        y_center = ((y0 + y1) / 2.0) / image_height
        width = (x1 - x0) / image_width
        height = (y1 - y0) / image_height

        # Numerical safety for YOLO's normalized format.
        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)
        width = min(max(width, 0.0), 1.0)
        height = min(max(height, 0.0), 1.0)

        lines.append(
            f"{category_id} {x_center:.8f} {y_center:.8f} "
            f"{width:.8f} {height:.8f}"
        )

    label_path.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )


def prepare_yolo_dataset(
    items,
    train_idx: list[int],
    val_idx: list[int],
    dataset_dir: Path,
) -> Path:
    """Create a temporary YOLO-format dataset from the existing annotations."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split, indices in (("train", train_idx), ("val", val_idx)):
        for idx in indices:
            image_id, source_path, detections = items[idx]

            # Use a unique filename based on the existing image filename.
            # Keeping the extension makes Ultralytics handle the source type
            # normally.
            destination = dataset_dir / "images" / split / source_path.name
            shutil.copy2(source_path, destination)

            with Image.open(source_path) as image:
                width, height = image.size

            label_path = (
                dataset_dir
                / "labels"
                / split
                / f"{source_path.stem}.txt"
            )
            write_yolo_label(
                label_path,
                width,
                height,
                detections,
            )

    data_yaml = dataset_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {dataset_dir.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                f"nc: {len(CLASS_NAMES)}",
                "names:",
                *[
                    f"  {i}: {name}"
                    for i, name in enumerate(CLASS_NAMES)
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument(
        "--anns-json",
        required=True,
        help="Native annotation JSON from convert_manual_anns.py",
    )
    parser.add_argument("--output-dir", default="checkpoints/yolo")
    parser.add_argument(
        "--backbone",
        choices=["resnet50", "resnet101"],
        default="resnet50",
        help=(
            "Kept for command-line compatibility with the old script. "
            "YOLO does not use ResNet backbones; it selects the YOLO "
            "architecture through --model."
        ),
    )
    parser.add_argument(
        "--model",
        default="yolo26m.pt",
        help=(
            "Ultralytics pretrained checkpoint. Default is YOLO26 medium "
            "(much stronger than yolov8n). Other options: yolo26s.pt, "
            "yolo26l.pt, yolo26x.pt, or yolo11m.pt if YOLO26 is unavailable."
        ),
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help=(
            "Training/validation image size. Patent figures have small "
            "text, labels, and arrows, so 1024 beats the YOLO default 640."
        ),
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help=(
            "YOLO initial LR (Ultralytics default). Do not reuse the "
            "Faster R-CNN 1e-4 value; it under-trains YOLO."
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.125,
        help="Paper used 50/400 = 0.125",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    anns = load_json(args.anns_json)
    items = build_items(Path(args.images_dir), anns)

    train_idx, val_idx = split_indices(
        len(items),
        args.val_ratio,
        args.seed,
    )

    print(
        f"train images={len(train_idx)} "
        f"val images={len(val_idx)}"
    )

    dataset_dir = output_dir / "_yolo_dataset"
    data_yaml = prepare_yolo_dataset(
        items,
        train_idx,
        val_idx,
        dataset_dir,
    )

    print(f"YOLO dataset written under {dataset_dir}")
    print(f"classes={CLASS_NAMES}")
    print(f"model={args.model} imgsz={args.imgsz} lr0={args.lr}")

    model = YOLO(args.model)

    # Ultralytics expects the device as either "cpu", "0", "1", etc.
    # torch.device("cuda") is converted to "0" for the usual single-GPU case.
    if device.type == "cuda":
        device_arg = "0"
    else:
        device_arg = "cpu"

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        lr0=args.lr,
        lrf=0.01,
        weight_decay=args.weight_decay,
        workers=args.num_workers,
        device=device_arg,
        seed=args.seed,
        project=str(output_dir),
        name="train",
        exist_ok=True,
        pretrained=True,
        verbose=True,
        cos_lr=True,
        close_mosaic=10,
        patience=25,
        copy_paste=0.1,
        optimizer="auto",
    )

    run_dir = Path(model.trainer.save_dir)
    weights_dir = run_dir / "weights"
    best_src = weights_dir / "best.pt"
    last_src = weights_dir / "last.pt"

    if best_src.exists():
        shutil.copy2(best_src, output_dir / "yolo_best.pt")
    if last_src.exists():
        shutil.copy2(last_src, output_dir / "yolo_last.pt")

    # Keep a small metadata file so the five-class mapping is explicit.
    metadata = output_dir / "classes.txt"
    metadata.write_text(
        "\n".join(f"{i}: {name}" for i, name in enumerate(CLASS_NAMES))
        + "\n",
        encoding="utf-8",
    )

    print(f"checkpoints written under {output_dir}")
    print(f"best checkpoint: {output_dir / 'yolo_best.pt'}")
    print(f"last checkpoint: {output_dir / 'yolo_last.pt'}")


if __name__ == "__main__":
    main()
