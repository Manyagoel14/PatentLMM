# """Create a LayoutLMv3-compatible ``ocr.json`` using EasyOCR.

# The output has the same per-image structure consumed by ``PatentMME/dataset.py``:

#     {"image.png": {"input_ids": [[...]],
#                    "attention_mask": [[...]],
#                    "bbox": [[[x0, y0, x1, y1], ...]]}}

# Boxes are normalized to LayoutLMv3's 0--1000 coordinate system.  Each
# subword token inherits the box of the EasyOCR text region from which it came.
# """

# from __future__ import annotations

# import argparse
# import json
# from pathlib import Path
# from typing import Iterable

# import easyocr
# import numpy as np
# import torch
# from PIL import Image
# from tqdm import tqdm
# from transformers import AutoTokenizer


# IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
# SPECIAL_TOKEN_BOX = [0, 0, 0, 0]


# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(
#         description="Run EasyOCR over images and export LayoutLMv3 OCR inputs."
#     )
#     parser.add_argument("--images-dir", type=Path, default=Path("DATASET/edit_images_4"))
#     parser.add_argument("--output-json", type=Path, default=Path("DATASET/ocr_easy_6.json"))
#     parser.add_argument(
#         "--languages",
#         nargs="+",
#         default=["en"],
#         help="EasyOCR language codes, e.g. --languages en.",
#     )
#     parser.add_argument(
#         "--tokenizer",
#         default="microsoft/layoutlmv3-large",
#         help="Hugging Face tokenizer used later by PatentMME.",
#     )
#     parser.add_argument("--min-confidence", type=float, default=0.25)
#     parser.add_argument("--max-length", type=int, default=512)
#     parser.add_argument(
#         "--gpu",
#         choices=("auto", "cpu", "cuda"),
#         default="auto",
#         help="Whether EasyOCR should use CUDA.",
#     )
#     parser.add_argument(
#         "--limit",
#         type=int,
#         default=None,
#         help="Process only this many images (useful for a quick test).",
#     )
#     parser.add_argument(
#         "--save-every",
#         type=int,
#         default=250,
#         help="Write a checkpoint after this many newly processed images.",
#     )
#     parser.add_argument(
#         "--overwrite",
#         action="store_true",
#         help="Discard an existing output instead of resuming.",
#     )
#     return parser.parse_args()


# def normalize_box(polygon: Iterable[Iterable[float]], width: int, height: int) -> list[int]:
#     """Turn an EasyOCR quadrilateral into a clipped LayoutLMv3 box."""
#     xs = [point[0] for point in polygon]
#     ys = [point[1] for point in polygon]
#     x0 = max(0, min(1000, round(min(xs) * 1000 / width)))
#     y0 = max(0, min(1000, round(min(ys) * 1000 / height)))
#     x1 = max(0, min(1000, round(max(xs) * 1000 / width)))
#     y1 = max(0, min(1000, round(max(ys) * 1000 / height)))
#     return [x0, y0, x1, y1]


# def collect_words(reader: easyocr.Reader, image_path: Path, min_confidence: float) -> tuple[list[str], list[list[int]]]:
#     """Return OCR words and one normalized box per word."""
#     with Image.open(image_path) as image:
#         # Patent drawings can be stored as 1-bit/palette images.  Passing such
#         # a path directly makes EasyOCR/OpenCV load a boolean array, which
#         # OpenCV cannot convert.  PIL's RGB conversion guarantees uint8 HWC.
#         # rgb_image = image.convert("RGB")
#         width, height = image.size
#         image_array = np.asarray(image, dtype=np.uint8)

#     words: list[str] = []
#     boxes: list[list[int]] = []
#     # detail=1 returns (quadrilateral, text, confidence) for each text region.
#     for polygon, text, confidence in reader.readtext(image_array, detail=1):
#         text = text.strip()
#         if not text or confidence < min_confidence:
#             continue

#         box = normalize_box(polygon, width, height)
#         # EasyOCR can return several whitespace-separated words in one region.
#         # Keep their individual tokens, but give them the same detected region.
#         for word in text.split():
#             words.append(word)
#             boxes.append(box)

#     return words, boxes


# def encode_words(tokenizer, words: list[str], boxes: list[list[int]], max_length: int) -> dict[str, list[list[int]]]:
#     """Tokenize OCR words and copy each source word's box to its subwords."""
#     if words:
#         encoding = tokenizer(
#             words,
#             boxes=boxes,
#             add_special_tokens=True,
#             truncation=True,
#             max_length=max_length,
#             return_attention_mask=True,
#         )
#     else:
#         # LayoutLMv3's tokenizer requires word boxes, so construct the two
#         # special tokens directly for an image where OCR finds no text.
#         return {
#             "input_ids": [[tokenizer.bos_token_id, tokenizer.eos_token_id]],
#             "attention_mask": [[1, 1]],
#             "bbox": [[SPECIAL_TOKEN_BOX, SPECIAL_TOKEN_BOX]],
#         }
#     word_ids = encoding.word_ids(batch_index=0)
#     token_boxes = [SPECIAL_TOKEN_BOX if word_id is None else boxes[word_id] for word_id in word_ids]

#     return {
#         "input_ids": [encoding["input_ids"]],
#         "attention_mask": [encoding["attention_mask"]],
#         "bbox": [token_boxes],
#     }


# def save_json(output: dict, output_path: Path) -> None:
#     """Atomically save readable JSON, so an interrupted job keeps its last checkpoint."""
#     temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
#     with temporary_path.open("w", encoding="utf-8") as file:
#         # indent=2 makes each image record easy to inspect in a text editor.
#         json.dump(output, file, ensure_ascii=False, indent=2)
#     temporary_path.replace(output_path)


# def main() -> None:
#     args = parse_args()
#     if not args.images_dir.is_dir():
#         raise FileNotFoundError(f"Image directory does not exist: {args.images_dir}")
#     if args.save_every < 1:
#         raise ValueError("--save-every must be at least 1.")

#     image_paths = sorted(
#         path for path in args.images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
#     )
#     if args.limit is not None:
#         image_paths = image_paths[: args.limit]
#     if not image_paths:
#         raise FileNotFoundError(f"No supported image files found in {args.images_dir}")

#     use_gpu = torch.cuda.is_available() if args.gpu == "auto" else args.gpu == "cuda"
#     if args.gpu == "cuda" and not use_gpu:
#         raise RuntimeError("--gpu cuda was requested but PyTorch cannot see a CUDA device.")

#     reader = easyocr.Reader(args.languages, gpu=use_gpu)
#     # Fast tokenization is required for word_ids(), which preserves OCR-box alignment.
#     tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, add_prefix_space=True)
#     if not tokenizer.is_fast:
#         raise RuntimeError("A fast tokenizer is required to align OCR words to bounding boxes.")

#     output_path = args.output_json
#     output_path.parent.mkdir(parents=True, exist_ok=True)
#     if output_path.exists() and not args.overwrite:
#         with output_path.open("r", encoding="utf-8") as file:
#             output: dict[str, dict[str, list[list[int]]]] = json.load(file)
#         print(f"Resuming {output_path}: {len(output)} images already processed.")
#     else:
#         output = {}

#     newly_processed = 0
#     failures: list[tuple[str, str]] = []
#     for image_path in tqdm(image_paths, desc="EasyOCR"):
#         if image_path.name in output:
#             continue

#         try:
#             words, boxes = collect_words(reader, image_path, args.min_confidence)
#             output[image_path.name] = encode_words(tokenizer, words, boxes, args.max_length)
#             newly_processed += 1
#         except Exception as error:
#             failures.append((image_path.name, str(error)))
#             print(f"\nSkipping {image_path.name}: {error}")
#             continue

#         # Saving the entire JSON after every image is O(n^2) work and becomes
#         # prohibitively slow for 355k images.  Periodic atomic checkpoints are
#         # recoverable without repeatedly rewriting the whole file.
#         if newly_processed % args.save_every == 0:
#             save_json(output, output_path)

#     save_json(output, output_path)
#     print(f"Wrote OCR data for {len(output)} images to {output_path}")
#     if failures:
#         print(f"Skipped {len(failures)} unreadable images; rerun after inspecting the printed errors.")


# if __name__ == "__main__":
#     main()

"""
Create a LayoutLMv3-compatible ``ocr.json`` using EasyOCR.

The output has the same per-image structure consumed by ``PatentMME/dataset.py``:

    {"image.png": {"input_ids": [[...]],
                   "attention_mask": [[...]],
                   "bbox": [[[x0, y0, x1, y1], ...]]}}

Boxes are normalized to LayoutLMv3's 0--1000 coordinate system.
Each subword token inherits the box of the EasyOCR text region from which it came.

The EasyOCR detection/recognition parameters are exposed through the
command line so they can be tuned for small patent labels and high recall.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import easyocr
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoTokenizer


IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

SPECIAL_TOKEN_BOX = [0, 0, 0, 0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run recall-oriented EasyOCR over patent images."
    )

    # ==============================================================
    # INPUT / OUTPUT
    # ==============================================================

    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("DATASET/edit_rotated_images_tess"),
    )

    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("DATASET/ocr_easy_params_3.json"),
    )

    parser.add_argument(
        "--languages",
        nargs="+",
        default=["en"],
        help="EasyOCR language codes, e.g. --languages en.",
    )

    parser.add_argument(
        "--tokenizer",
        default="microsoft/layoutlmv3-large",
        help="Hugging Face tokenizer used later by PatentMME.",
    )

    # ==============================================================
    # EASY OCR DETECTION PARAMETERS
    # ==============================================================

    parser.add_argument(
        "--text-threshold",
        type=float,
        default=0.65,
        help=(
            "Text-region confidence threshold used by EasyOCR's "
            "CRAFT detector. Lower values improve recall but may "
            "introduce more false detections."
        ),
    )

    parser.add_argument(
        "--low-text",
        type=float,
        default=0.4,
        help=(
            "Low text score threshold used by EasyOCR's detector. "
            "Lower values can recover faint/small text but may "
            "increase noise."
        ),
    )

    parser.add_argument(
        "--link-threshold",
        type=float,
        default=0.4,
        help=(
            "Threshold for linking nearby text components. "
            "Lower values can join fragmented characters."
        ),
    )

    parser.add_argument(
        "--canvas-size",
        type=int,
        default=2560,
        help=(
            "Maximum image size used internally by EasyOCR. "
            "Increasing this can improve detection of tiny text "
            "but costs memory and time."
        ),
    )

    parser.add_argument(
        "--mag-ratio",
        type=float,
        default=1.5,
        help=(
            "Image magnification ratio used before detection. "
            "Higher values can help small text but increase "
            "memory usage and processing time."
        ),
    )

    # ==============================================================
    # EASY OCR TEXT GROUPING PARAMETERS
    # ==============================================================

    parser.add_argument(
        "--slope-ths",
        type=float,
        default=0.1,
        help=(
            "Maximum slope difference when grouping text boxes."
        ),
    )

    parser.add_argument(
        "--ycenter-ths",
        type=float,
        default=0.5,
        help=(
            "Maximum normalized y-center difference when grouping "
            "text boxes."
        ),
    )

    parser.add_argument(
        "--height-ths",
        type=float,
        default=0.5,
        help=(
            "Maximum normalized height difference when grouping "
            "text boxes."
        ),
    )

    parser.add_argument(
        "--width-ths",
        type=float,
        default=0.5,
        help=(
            "Maximum horizontal distance for grouping text boxes."
        ),
    )

    parser.add_argument(
        "--add-margin",
        type=float,
        default=0.1,
        help=(
            "Margin added around grouped text boxes."
        ),
    )

    # ==============================================================
    # TEXT SIZE / RECOGNITION
    # ==============================================================

    parser.add_argument(
        "--min-size",
        type=int,
        default=10,
        help=(
            "Minimum text-box size considered by EasyOCR. "
            "Lower values help recover small patent labels."
        ),
    )

    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.7,
        help=(
            "Final recognition confidence filter. "
            "Set to 0 while diagnosing missed text."
        ),
    )

    # ==============================================================
    # DEBUGGING
    # ==============================================================

    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("DATASET/easyocr/debug_3"),
        help=(
            "Save per-page overlays showing every raw EasyOCR "
            "detection, recognized text, and confidence."
        ),
    )

    parser.add_argument(
        "--save-crops-dir",
        type=Path,
        default=Path("DATASET/easyocr/debug_3/crops"),
        help=(
            "Save individual crops corresponding to EasyOCR "
            "detected text regions."
        ),
    )

    # ==============================================================
    # LAYOUTLM
    # ==============================================================

    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
    )

    # ==============================================================
    # GPU / PROCESSING
    # ==============================================================

    parser.add_argument(
        "--gpu",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Whether EasyOCR should use CUDA.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process only this many images "
            "(useful for a quick test)."
        ),
    )

    parser.add_argument(
        "--save-every",
        type=int,
        default=250,
        help=(
            "Write a checkpoint after this many "
            "newly processed images."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Discard an existing output instead of resuming."
        ),
    )

    return parser.parse_args()


def normalize_box(
    polygon: Iterable[Iterable[float]],
    width: int,
    height: int,
) -> list[int]:
    """Turn an EasyOCR quadrilateral into a clipped LayoutLMv3 box."""

    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]

    x0 = max(
        0,
        min(
            1000,
            round(min(xs) * 1000 / width),
        ),
    )

    y0 = max(
        0,
        min(
            1000,
            round(min(ys) * 1000 / height),
        ),
    )

    x1 = max(
        0,
        min(
            1000,
            round(max(xs) * 1000 / width),
        ),
    )

    y1 = max(
        0,
        min(
            1000,
            round(max(ys) * 1000 / height),
        ),
    )

    return [x0, y0, x1, y1]


def save_debug_overlay(
    image: Image.Image,
    regions: list,
    output_path: Path,
) -> None:
    """
    Save an image showing all raw EasyOCR detections.

    Each detection gets:
        - bounding polygon
        - confidence
        - recognized text

    Importantly, this is saved BEFORE the final
    --min-confidence filtering.
    """

    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)

    for polygon, text, confidence in regions:

        points = [
            tuple(map(float, point))
            for point in polygon
        ]

        # Bounding polygon
        draw.line(
            points + [points[0]],
            fill="red",
            width=2,
        )

        # ASCII-safe diagnostic label
        label = (
            f"{confidence:.2f} {text}"
            .encode("ascii", "replace")
            .decode("ascii")
        )

        draw.text(
            points[0],
            label,
            fill="red",
            stroke_width=1,
            stroke_fill="white",
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    overlay.save(output_path)


def save_detection_crops(
    image: Image.Image,
    regions: list,
    image_path: Path,
    crop_dir: Path,
) -> None:
    """
    Save one rectangular crop for every EasyOCR detection.

    The EasyOCR detection is a quadrilateral, so this function
    saves its axis-aligned bounding rectangle.
    """

    crop_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_width, image_height = image.size

    image_stem = image_path.stem

    for index, (polygon, text, confidence) in enumerate(
        regions
    ):

        xs = [
            float(point[0])
            for point in polygon
        ]

        ys = [
            float(point[1])
            for point in polygon
        ]

        x0 = max(
            0,
            int(np.floor(min(xs))),
        )

        y0 = max(
            0,
            int(np.floor(min(ys))),
        )

        x1 = min(
            image_width,
            int(np.ceil(max(xs))),
        )

        y1 = min(
            image_height,
            int(np.ceil(max(ys))),
        )

        if x1 <= x0 or y1 <= y0:
            continue

        crop = image.crop(
            (
                x0,
                y0,
                x1,
                y1,
            )
        )

        # Make the filename safe enough for normal filesystems.
        safe_text = (
            text.strip()
            .replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
            .replace(":", "_")
        )

        if not safe_text:
            safe_text = "text"

        if len(safe_text) > 40:
            safe_text = safe_text[:40]

        crop_name = (
            f"{image_stem}_"
            f"{index:04d}_"
            f"{confidence:.3f}_"
            f"{safe_text}.png"
        )

        crop.save(
            crop_dir / crop_name
        )


def collect_words(
    reader: easyocr.Reader,
    image_path: Path,
    args: argparse.Namespace,
) -> tuple[list[str], list[list[int]]]:
    """
    Run EasyOCR and return recognized words and normalized boxes.
    """

    with Image.open(image_path) as image:

        # Patent drawings can be stored as 1-bit/palette images.
        # Convert to RGB so EasyOCR/OpenCV receives a normal uint8 HWC array.
        rgb_image = image.convert("RGB")

        width, height = rgb_image.size

        image_array = np.asarray(
            rgb_image,
            dtype=np.uint8,
        )

    # --------------------------------------------------------------
    # EASY OCR
    # --------------------------------------------------------------

    regions = reader.readtext(
        image_array,

        # Detection thresholds
        text_threshold=args.text_threshold,
        low_text=args.low_text,
        link_threshold=args.link_threshold,

        # Image scaling
        canvas_size=args.canvas_size,
        mag_ratio=args.mag_ratio,

        # Text grouping
        slope_ths=args.slope_ths,
        ycenter_ths=args.ycenter_ths,
        height_ths=args.height_ths,
        width_ths=args.width_ths,
        add_margin=args.add_margin,

        # Minimum text size
        min_size=args.min_size,

        # Return raw detection information
        detail=1,
    )

    # --------------------------------------------------------------
    # DEBUG OVERLAY
    # --------------------------------------------------------------

    if args.debug_dir is not None:

        save_debug_overlay(
            rgb_image,
            regions,
            args.debug_dir / image_path.name,
        )

    # --------------------------------------------------------------
    # SAVE CROPS
    # --------------------------------------------------------------

    if args.save_crops_dir is not None:

        save_detection_crops(
            rgb_image,
            regions,
            image_path,
            args.save_crops_dir,
        )

    # --------------------------------------------------------------
    # FINAL CONFIDENCE FILTER
    # --------------------------------------------------------------

    words: list[str] = []
    boxes: list[list[int]] = []

    for polygon, text, confidence in regions:

        text = text.strip()

        if (
            not text
            or confidence < args.min_confidence
        ):
            continue

        box = normalize_box(
            polygon,
            width,
            height,
        )

        # EasyOCR can return multiple whitespace-separated words
        # in one detection region.
        #
        # Keep individual words but assign the same source
        # bounding box to each word.

        for word in text.split():

            words.append(word)
            boxes.append(box)

    return words, boxes


def encode_words(
    tokenizer,
    words: list[str],
    boxes: list[list[int]],
    max_length: int,
) -> dict[str, list[list[int]]]:
    """
    Tokenize OCR words and copy each source word's box
    to its corresponding subword tokens.
    """

    if words:

        encoding = tokenizer(
            words,
            boxes=boxes,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
        )

    else:

        # No OCR text found.
        return {
            "input_ids": [
                [
                    tokenizer.bos_token_id,
                    tokenizer.eos_token_id,
                ]
            ],
            "attention_mask": [
                [1, 1]
            ],
            "bbox": [
                [
                    SPECIAL_TOKEN_BOX,
                    SPECIAL_TOKEN_BOX,
                ]
            ],
        }

    word_ids = encoding.word_ids(
        batch_index=0
    )

    token_boxes = [
        SPECIAL_TOKEN_BOX
        if word_id is None
        else boxes[word_id]
        for word_id in word_ids
    ]

    return {
        "input_ids": [
            encoding["input_ids"]
        ],
        "attention_mask": [
            encoding["attention_mask"]
        ],
        "bbox": [
            token_boxes
        ],
    }


def save_json(
    output: dict,
    output_path: Path,
) -> None:
    """Atomically save readable JSON."""

    temporary_path = output_path.with_suffix(
        f"{output_path.suffix}.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_path.replace(
        output_path
    )


def main() -> None:

    args = parse_args()

    # --------------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------------

    if not args.images_dir.is_dir():

        raise FileNotFoundError(
            f"Image directory does not exist: "
            f"{args.images_dir}"
        )

    if args.save_every < 1:

        raise ValueError(
            "--save-every must be at least 1."
        )

    # --------------------------------------------------------------
    # IMAGE LIST
    # --------------------------------------------------------------

    image_paths = sorted(
        path
        for path in args.images_dir.iterdir()
        if (
            path.is_file()
            and path.suffix.lower()
            in IMAGE_SUFFIXES
        )
    )

    if args.limit is not None:

        image_paths = image_paths[
            :args.limit
        ]

    if not image_paths:

        raise FileNotFoundError(
            f"No supported image files found in "
            f"{args.images_dir}"
        )

    print(
        f"Images to process: "
        f"{len(image_paths)}"
    )

    # --------------------------------------------------------------
    # GPU
    # --------------------------------------------------------------

    use_gpu = (
        torch.cuda.is_available()
        if args.gpu == "auto"
        else args.gpu == "cuda"
    )

    if (
        args.gpu == "cuda"
        and not use_gpu
    ):

        raise RuntimeError(
            "--gpu cuda was requested but "
            "PyTorch cannot see a CUDA device."
        )

    print(
        f"EasyOCR GPU: "
        f"{use_gpu}"
    )

    # --------------------------------------------------------------
    # EASY OCR READER
    # --------------------------------------------------------------

    reader = easyocr.Reader(
        args.languages,
        gpu=use_gpu,
    )

    # --------------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        use_fast=True,
        add_prefix_space=True,
    )

    if not tokenizer.is_fast:

        raise RuntimeError(
            "A fast tokenizer is required to align "
            "OCR words to bounding boxes."
        )

    # --------------------------------------------------------------
    # OUTPUT / RESUME
    # --------------------------------------------------------------

    output_path = args.output_json

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        output_path.exists()
        and not args.overwrite
    ):

        with output_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            output: dict = json.load(file)

        print(
            f"Resuming {output_path}: "
            f"{len(output)} images already processed."
        )

    else:

        output = {}

    newly_processed = 0

    failures: list[tuple[str, str]] = []

    # --------------------------------------------------------------
    # OCR LOOP
    # --------------------------------------------------------------

    for image_path in tqdm(
        image_paths,
        desc="EasyOCR",
    ):

        if image_path.name in output:
            continue

        try:

            words, boxes = collect_words(
                reader,
                image_path,
                args,
            )

            output[image_path.name] = (
                encode_words(
                    tokenizer,
                    words,
                    boxes,
                    args.max_length,
                )
            )

            newly_processed += 1

        except Exception as error:

            failures.append(
                (
                    image_path.name,
                    str(error),
                )
            )

            print(
                f"\nSkipping "
                f"{image_path.name}: "
                f"{error}"
            )

            continue

        # ----------------------------------------------------------
        # CHECKPOINT
        # ----------------------------------------------------------

        if (
            newly_processed > 0
            and newly_processed
            % args.save_every == 0
        ):

            save_json(
                output,
                output_path,
            )

            print(
                f"\nCheckpoint saved: "
                f"{len(output)} images"
            )

    # --------------------------------------------------------------
    # FINAL SAVE
    # --------------------------------------------------------------

    save_json(
        output,
        output_path,
    )

    print(
        f"Wrote OCR data for "
        f"{len(output)} images to "
        f"{output_path}"
    )

    print(
        f"Device used: "
        f"{'GPU' if use_gpu else 'CPU'}"
    )

    # --------------------------------------------------------------
    # FAILURES
    # --------------------------------------------------------------

    if failures:

        print(
            f"Skipped {len(failures)} unreadable images."
        )

        print(
            "First few failures:"
        )

        for name, error in failures[:5]:

            print(
                f"  {name}: {error}"
            )


if __name__ == "__main__":
    main()