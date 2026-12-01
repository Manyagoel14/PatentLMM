"""
Build LayoutLMv3 OCR inputs from straight patent-page images with PaddleOCR 2.10.

The defaults are a balanced compromise for small patent labels: more sensitive
than stock PaddleOCR, but less likely to treat drawing lines as text. Use the
command-line options to move toward recall only for pages that need it.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import paddle
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoTokenizer


IMAGE_SUFFIXES = {".png"}
SPECIAL_TOKEN_BOX = [0, 0, 0, 0]


def is_punctuation_only(text: str) -> bool:
    """Return True if the OCR text contains no letters or numbers."""
    return not bool(re.search(r"[A-Za-z0-9]", text))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run recall-oriented PaddleOCR over straight patent images."
    )

    # ------------------------------------------------------------------
    # INPUT / OUTPUT
    # ------------------------------------------------------------------

    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("DATASET/aditi/final_images"),
    )

    parser.add_argument(
        "--image-list",
        type=Path,
        default=Path("DATASET/aditi/image_ids.txt"),
    )

    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("DATASET/paddle_ocr_new.json"),
    )

    parser.add_argument(
        "--language",
        default="en",
        help="PaddleOCR language code. Use ch_doc only with its paired v4 model.",
    )

    parser.add_argument(
        "--tokenizer",
        default="microsoft/layoutlmv3-large",
    )

    # ------------------------------------------------------------------
    # PADDLEOCR DETECTION PARAMETERS
    # ------------------------------------------------------------------

    parser.add_argument(
        "--det-limit-side-len",
        type=int,
        default=2560,
        help=(
            "Maximum detection-image side. Larger improves tiny text "
            "but costs memory/time."
        ),
    )

    parser.add_argument(
        "--det-db-thresh",
        type=float,
        default=0.85,
        help=(
            "DB pixel threshold; lower improves recall but can "
            "include drawing lines."
        ),
    )

    parser.add_argument(
        "--det-db-box-thresh",
        type=float,
        default=0.55,
        help=(
            "DB region-score threshold; lower improves recall "
            "but increases false boxes."
        ),
    )

    parser.add_argument(
        "--det-db-unclip-ratio",
        type=float,
        default=1.5,
        help=(
            "Box expansion. A smaller value reduces neighbouring-label "
            "and leader-line merges."
        ),
    )

    parser.add_argument(
        "--use-dilation",
        action="store_true",
        help=(
            "Join fragmented glyphs; test only if faint text is split "
            "into separate boxes."
        ),
    )

    # ------------------------------------------------------------------
    # SLICE DETECTION
    # ------------------------------------------------------------------

    parser.add_argument(
        "--slice-detection",
        action="store_true",
        help=(
            "Detect overlapping 960px tiles instead of only the full page; "
            "useful for very large pages."
        ),
    )

    parser.add_argument(
        "--slice-size",
        type=int,
        default=960,
    )

    parser.add_argument(
        "--slice-overlap",
        type=int,
        default=64,
    )

    # ------------------------------------------------------------------
    # RECOGNITION
    # ------------------------------------------------------------------

    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help=(
            "Final recognition-score filter. Set to 0 only while "
            "diagnosing missed text."
        ),
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
    )

    # ------------------------------------------------------------------
    # DEBUGGING / CROPS
    # ------------------------------------------------------------------

    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("DATASET/paddle_debug_5"),
        help=(
            "Write per-page box/text/confidence overlays here "
            "for inspection."
        ),
    )

    parser.add_argument(
        "--save-crops-dir",
        type=Path,
        default=Path("DATASET/paddle_debug_5/crops"),
        help=(
            "Save every exact recognizer crop here; "
            "can create many files."
        ),
    )

    # ------------------------------------------------------------------
    # DEVICE / PROCESSING
    # ------------------------------------------------------------------

    parser.add_argument(
        "--gpu",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--save-every",
        type=int,
        default=250,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def normalize_box(
    polygon: Iterable[Iterable[float]],
    width: int,
    height: int,
) -> list[int]:
    """
    Convert a PaddleOCR quadrilateral to a clipped
    LayoutLMv3 bounding box in 0-1000 coordinates.
    """

    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]

    return [
        max(0, min(1000, round(min(xs) * 1000 / width))),
        max(0, min(1000, round(min(ys) * 1000 / height))),
        max(0, min(1000, round(max(xs) * 1000 / width))),
        max(0, min(1000, round(max(ys) * 1000 / height))),
    ]


def get_image_paths(
    images_dir: Path,
    image_list: Path | None,
) -> list[Path]:

    if image_list is None:
        return sorted(
            path
            for path in images_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
        )

    if not image_list.is_file():
        raise FileNotFoundError(
            f"Image-list file does not exist: {image_list}"
        )

    paths: list[Path] = []
    missing: list[str] = []
    seen: set[Path] = set()

    for raw_line in image_list.read_text(
        encoding="utf-8"
    ).splitlines():

        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        listed_path = Path(line)

        # If the .txt entry has no extension, assume it is a .png
        if listed_path.suffix == "":
            listed_path = listed_path.with_suffix(".png")

        image_path = next(
            (
                candidate
                for candidate in (
                    listed_path,
                    images_dir / listed_path,
                    images_dir / listed_path.name,
                )
                if candidate.is_file()
            ),
            None,
        )

        if image_path is None:
            missing.append(line)
            continue

        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(
                f"Unsupported image type in {image_list}: {line}"
            )

        image_path = image_path.resolve()

        if image_path not in seen:
            seen.add(image_path)
            paths.append(image_path)

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image-list entries could not be found. "
            f"Examples: {', '.join(missing[:3])}"
        )

    return paths


def save_debug_overlay(
    image: Image.Image,
    regions: list,
    output_path: Path,
) -> None:
    """
    Save all raw PaddleOCR regions.

    Each region gets:
      - a bounding box
      - recognition confidence
      - recognized text

    This includes regions that may later be removed by
    the --min-confidence filter.
    """

    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)

    for box_points, (text, confidence) in regions:

        points = [
            tuple(map(float, point))
            for point in box_points
        ]

        # Draw bounding box
        draw.line(
            points + [points[0]],
            fill="red",
            width=2,
        )

        # PIL's bundled fallback font is not Unicode-complete.
        # Use ASCII-safe text so diagnostic rendering cannot fail.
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


def collect_words(
    ocr: PaddleOCR,
    image_path: Path,
    min_confidence: float,
    slice_config: dict | None,
    debug_dir: Path | None,
) -> tuple[list[str], list[list[int]]]:

    with Image.open(image_path) as image:

        rgb_image = image.convert("RGB")

        width, height = rgb_image.size

        image_array = np.asarray(
            rgb_image,
            dtype=np.uint8,
        )

    # Images are known to be straight, so do not run
    # the legacy 0/180 degree classifier.

    # drop_score=0.0 in create_ocr() keeps candidates
    # available for this diagnostic filter.

    results = ocr.ocr(
    image_array,
    cls=False,
)

    regions = (
        []
        if not results or results[0] is None
        else results[0]
    )

    # --------------------------------------------------------------
    # DEBUG OVERLAY
    # --------------------------------------------------------------

    if debug_dir is not None:
        save_debug_overlay(
            rgb_image,
            regions,
            debug_dir / image_path.name,
        )

    words: list[str] = []
    boxes: list[list[int]] = []

    # --------------------------------------------------------------
    # PROCESS DETECTIONS
    # --------------------------------------------------------------

    for box_points, (text, confidence) in regions:

        text = text.strip()

        # Final recognition-confidence filtering
        if not text or confidence < min_confidence:
            continue

        box = normalize_box(
            box_points,
            width,
            height,
        )

        # PaddleOCR returns a detected text region.
        # Split it into whitespace-separated words so
        # LayoutLMv3's tokenizer can align individual words.
        # Remove punctuation/symbol-only words such as "-", "/", "!", "*", ",".

        for word in text.split():

            if is_punctuation_only(word):
                continue

            words.append(word)
            boxes.append(box)

    return words, boxes


def encode_words(
    tokenizer,
    words: list[str],
    boxes: list[list[int]],
    max_length: int,
) -> dict:

    if not words:
        words = [""]
        boxes = [SPECIAL_TOKEN_BOX]

    encoding = tokenizer(
        text=words,
        boxes=boxes,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )

    return {
        "input_ids": [
            encoding["input_ids"]
        ],
        "attention_mask": [
            encoding["attention_mask"]
        ],
        "bbox": [
            encoding["bbox"]
        ],
        "ocr_words": words,
        "ocr_boxes": boxes,
    }


def save_json(
    output: dict,
    output_path: Path,
) -> None:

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

    temporary_path.replace(output_path)


def determine_device(
    requested_gpu: str,
) -> bool:

    cuda_compiled = paddle.is_compiled_with_cuda()

    print(
        f"Paddle compiled with CUDA: "
        f"{cuda_compiled}"
    )

    if requested_gpu == "cpu":
        print("Using CPU.")
        return False

    if (
        requested_gpu == "cuda"
        and not cuda_compiled
    ):
        raise RuntimeError(
            "CUDA was requested, but PaddlePaddle "
            "was not compiled with CUDA support."
        )

    return cuda_compiled


def create_ocr(
    args: argparse.Namespace,
    use_gpu: bool,
) -> PaddleOCR:

    # --------------------------------------------------------------
    # CROP OUTPUT DIRECTORY
    # --------------------------------------------------------------

    crop_dir = args.save_crops_dir

    if crop_dir is not None:
        crop_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # --------------------------------------------------------------
    # PADDLEOCR
    # --------------------------------------------------------------

    ocr = PaddleOCR(

        lang=args.language,

        use_gpu=use_gpu,

        use_angle_cls=False,

        show_log=False,

        # Detection parameters
        det_limit_side_len=args.det_limit_side_len,

        det_limit_type="max",

        det_db_thresh=args.det_db_thresh,

        det_db_box_thresh=args.det_db_box_thresh,

        det_db_unclip_ratio=args.det_db_unclip_ratio,

        use_dilation=args.use_dilation,

        # Keep all recognition candidates available.
        # We perform the final filtering ourselves.
        drop_score=0.0,

        # ----------------------------------------------------------
        # SAVE RECOGNIZER CROPS
        # ----------------------------------------------------------

        save_crop_res=(
            crop_dir is not None
        ),

        crop_res_save_dir=(
            str(crop_dir)
            if crop_dir is not None
            else "./output"
        ),
    )

    return ocr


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
            "--save-every must be at least 1"
        )

    if (
        args.slice_overlap < 0
        or args.slice_overlap >= args.slice_size
    ):
        raise ValueError(
            "--slice-overlap must be non-negative "
            "and smaller than --slice-size"
        )

    # --------------------------------------------------------------
    # IMAGE LIST
    # --------------------------------------------------------------

    image_paths = get_image_paths(
        args.images_dir,
        args.image_list,
    )

    if args.limit is not None:
        image_paths = image_paths[:args.limit]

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
    # DEVICE
    # --------------------------------------------------------------

    use_gpu = determine_device(
        args.gpu
    )

    try:

        ocr = create_ocr(
            args,
            use_gpu,
        )

        # Force a small inference call so GPU/cuDNN
        # problems are discovered before processing
        # hundreds or thousands of images.

        if use_gpu:

            print(
                "Testing GPU/cuDNN initialization..."
            )

            dummy = np.zeros(
                (32, 32, 3),
                dtype=np.uint8,
            )

            ocr.ocr(
                dummy,
                cls=False,
            )

            print(
                "GPU/cuDNN initialization successful."
            )

    except Exception as error:

        if (
            args.gpu == "auto"
            and "cudnn" in str(error).lower()
        ):

            print(
                "GPU/cuDNN initialization failed; "
                "falling back to CPU."
            )

            use_gpu = False

            ocr = create_ocr(
                args,
                use_gpu,
            )

        else:
            raise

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

    args.output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        args.output_json.exists()
        and not args.overwrite
    ):

        output = json.loads(
            args.output_json.read_text(
                encoding="utf-8"
            )
        )

        print(
            f"Resuming {args.output_json}: "
            f"{len(output)} images already processed."
        )

    else:
        output = {}

    # --------------------------------------------------------------
    # SLICE CONFIG
    # --------------------------------------------------------------

    slice_config = None

    if args.slice_detection:

        stride = (
            args.slice_size
            - args.slice_overlap
        )

        slice_config = {
            "horizontal_stride": stride,
            "vertical_stride": stride,
            "merge_x_thres": 10,
            "merge_y_thres": 10,
        }

    # --------------------------------------------------------------
    # PROCESSING
    # --------------------------------------------------------------

    failures: list[tuple[str, str]] = []

    newly_processed = 0

    for image_path in tqdm(
        image_paths,
        desc="PaddleOCR",
    ):

        if image_path.name in output:
            continue

        try:

            words, boxes = collect_words(
                ocr,
                image_path,
                args.min_confidence,
                slice_config,
                args.debug_dir,
            )

            output[image_path.name] = encode_words(
                tokenizer,
                words,
                boxes,
                args.max_length,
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
            and newly_processed % args.save_every == 0
        ):

            save_json(
                output,
                args.output_json,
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
        args.output_json,
    )

    print(
        f"Wrote OCR data for "
        f"{len(output)} images to "
        f"{args.output_json}"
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
            f"Skipped {len(failures)} images."
        )

        print(
            f"First few failures: "
            f"{failures[:5]}"
        )


if __name__ == "__main__":
    main()