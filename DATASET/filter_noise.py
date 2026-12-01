import json
import re
from pathlib import Path

from transformers import AutoTokenizer


# ------------------------------------------------------------
# INPUT / OUTPUT
# ------------------------------------------------------------

INPUT_JSON = Path("DATASET/paddle_ocr_no_edit.json")
OUTPUT_JSON = Path("DATASET/paddle_ocr_no_edit_filt.json")

TOKENIZER_NAME = "microsoft/layoutlmv3-large"


# ------------------------------------------------------------
# FILTER
# ------------------------------------------------------------

def is_punctuation_only(text: str) -> bool:
    """
    Return True if the OCR word contains no letters or numbers.

    Examples removed:
        "-"
        "/"
        "!"
        "*"
        ","
        ":"
        "."
        ".-"
        "--"
        "___"

    Examples kept:
        "1018"
        "208A"
        "I/O"
        "FIG."
        "module."
        "24-2"
    """
    return not bool(re.search(r"[A-Za-z0-9]", text))


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_NAME,
        use_fast=True,
        add_prefix_space=True,
    )

    data = json.loads(
        INPUT_JSON.read_text(encoding="utf-8")
    )

    filtered_data = {}

    total_removed = 0

    for image_name, item in data.items():

        words = item["ocr_words"]
        boxes = item["ocr_boxes"]

        if len(words) != len(boxes):
            raise ValueError(
                f"{image_name}: "
                f"ocr_words ({len(words)}) != "
                f"ocr_boxes ({len(boxes)})"
            )

        # ----------------------------------------------------
        # FILTER WORDS + THEIR CORRESPONDING BOXES
        # ----------------------------------------------------

        filtered_words = []
        filtered_boxes = []

        for word, box in zip(words, boxes):

            if is_punctuation_only(word):
                total_removed += 1
                continue

            filtered_words.append(word)
            filtered_boxes.append(box)

        # ----------------------------------------------------
        # REBUILD LAYOUTLMV3 ENCODING
        # ----------------------------------------------------

        if not filtered_words:
            filtered_words = [""]
            filtered_boxes = [[0, 0, 0, 0]]

        encoding = tokenizer(
            text=filtered_words,
            boxes=filtered_boxes,
            add_special_tokens=True,
            truncation=True,
            max_length=512,
        )

        # ----------------------------------------------------
        # KEEP SAME JSON STRUCTURE
        # ----------------------------------------------------

        filtered_data[image_name] = {
            "input_ids": [
                encoding["input_ids"]
            ],
            "attention_mask": [
                encoding["attention_mask"]
            ],
            "bbox": [
                encoding["bbox"]
            ],
            "ocr_words": filtered_words,
            "ocr_boxes": filtered_boxes,
        }

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.write_text(
        json.dumps(
            filtered_data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Input:  {INPUT_JSON}")
    print(f"Output: {OUTPUT_JSON}")
    print(f"Removed punctuation-only OCR entries: {total_removed}")


if __name__ == "__main__":
    main()