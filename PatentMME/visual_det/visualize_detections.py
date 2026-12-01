"""Draw Faster R-CNN boxes on patent figures for annotation / inference QA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PatentMME.visual_det.frcnn.frcnn_common import (  # noqa: E402
    ID_TO_NAME,
    flatten_bbox,
    iter_image_annotations,
    load_json,
    normalize_detection_list,
)

COLORS = {
    0: (220, 20, 60),
    1: (30, 144, 255),
    2: (50, 205, 50),
    3: (255, 140, 0),
    4: (148, 0, 211),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--anns-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-images", type=int, default=150)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_json(args.anns_json)
    count = 0
    for image_id, anns in iter_image_annotations(raw):
        if count >= args.max_images:
            break
        path = images_dir / image_id
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.load_default()
        except OSError:
            font = None
        for det in normalize_detection_list(anns):
            x0, y0, x1, y1 = flatten_bbox(det["bbox"])
            cid = det["category_id"]
            color = COLORS.get(cid, (255, 255, 0))
            draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
            label = ID_TO_NAME.get(cid, str(cid))
            if "score" in det:
                label = f"{label} {det['score']:.2f}"
            draw.text((x0, max(0, y0 - 10)), label, fill=color, font=font)
        image.save(output_dir / image_id)
        count += 1
    print(f"wrote {count} visualizations -> {output_dir}")


if __name__ == "__main__":
    main()
