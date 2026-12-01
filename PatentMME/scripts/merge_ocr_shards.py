"""Merge multiple sharded ocr_*.json files (from easyocr_to_layoutlm.py
--num-shards runs) into a single ocr.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge sharded OCR JSON files.")
    parser.add_argument("shards", type=Path, nargs="+", help="Shard JSON files to merge.")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_json.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output_json} already exists. Use --overwrite to replace it.")

    merged: dict[str, dict] = {}
    for shard_path in args.shards:
        with shard_path.open("r", encoding="utf-8") as file:
            shard = json.load(file)
        overlap = merged.keys() & shard.keys()
        if overlap:
            raise ValueError(f"Duplicate image keys found across shards: {sorted(overlap)[:5]}...")
        merged.update(shard)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as file:
        json.dump(merged, file)

    print(f"Merged {len(args.shards)} shards into {len(merged)} images -> {args.output_json}")


if __name__ == "__main__":
    main()
    
# to run: python PatentMME/scripts/merge_ocr_shards.py DATASET/ocr_easy_0.json DATASET/ocr_easy_1.json --output-json DATASET/ocr_easy.json