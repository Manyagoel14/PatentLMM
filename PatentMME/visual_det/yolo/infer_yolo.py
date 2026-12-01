"""Run a trained YOLO model over patent figures (training split first).

Writes the same raw detection JSON format used by the downstream patent pipeline:

{
  "US....png": [
    {"bbox": [[x0, y0, x1, y1]], "category_id": 0, "score": 0.93},
    ...
  ]
}
"""

from __future__ import adnotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PatentMME.visual_det.yolo.frcnn_common import dump_json, nest_bbox  # noqa: E402
from PatentMME.visual_det.yolo.yolo_model import build_model  # noqa: E402


def read_image_list(path: Path) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        names.append(Path(line.replace("\\", "/")).name)
    return names


def list_images(images_dir: Path, image_list: Path | None) -> list[Path]:
    if image_list is not None:
        wanted = read_image_list(image_list)
        paths = []
        for name in wanted:
            path = images_dir / f"{name}.png"
            if path.exists():
                paths.append(path)
            else:
                print(f"warning: missing {path}")
        return paths

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", required=True, default="PatentMME/visual_det/checkpoints/yolo_full/yolo_best.pt")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--image-list",
        default=None,
        help="Optional train.txt (one image path per line)",
    )
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help="Must match training --imgsz for best accuracy.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--max-images", type=int, default=0, help="0 = all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    model = build_model(args.checkpoint, device)

    images = list_images(
        Path(args.images_dir),
        Path(args.image_list) if args.image_list else None,
    )
    if args.max_images:
        images = images[: args.max_images]

    predictions: dict[str, list[dict]] = {}

    for path in tqdm(images, desc="infer"):
        # Ultralytics accepts the original image path directly, so image
        # dimensions remain the original patent-image dimensions.
        results = model.predict(
            source=str(path),
            conf=args.score_threshold,
            imgsz=args.imgsz,
            device=str(device),
            verbose=False,
        )

        result = results[0]
        dets = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.detach().cpu().tolist()
            labels = result.boxes.cls.detach().cpu().tolist()
            scores = result.boxes.conf.detach().cpu().tolist()

            for box, label, score in zip(boxes, labels, scores):
                cid = int(label)
                if cid < 0:
                    continue

                dets.append(
                    {
                        "bbox": nest_bbox(box),
                        "category_id": cid,
                        "score": float(score),
                    }
                )

        predictions[path.name] = dets

    dump_json(predictions, args.output_json)
    n_boxes = sum(len(v) for v in predictions.values())
    print(
        f"Wrote detections for {len(predictions)} images / "
        f"{n_boxes} boxes -> {args.output_json}"
    )


if __name__ == "__main__":
    main()
