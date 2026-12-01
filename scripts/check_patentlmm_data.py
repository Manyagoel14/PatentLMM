#!/usr/bin/env python3
"""Verify PatentLMM Stage 1/2 data, OCR, splits, checkpoints, and leftover Nakul paths."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

OCR_FILE = Path("DATASET/ocr.json")
IMAGE_DIR = Path("DATASET/edited_final_images_full")
TRAIN_SPLIT = Path("DATASET/splits/train_length_filtered.txt")
VAL_SPLIT = Path("DATASET/splits/val_length_filtered.txt")
TRAIN_JSON = Path("DATASET/llava_json/detailed_train")
VAL_JSON = Path("DATASET/llava_json/detailed_val")
PATENTMME = Path("PatentMME/checkpoints/step2_training/last.ckpt")
PATENTLLAMA = Path("checkpoints/PatentLLaMA/adapter_model.safetensors")


def aliases(path_or_name: str) -> set[str]:
    raw = str(path_or_name).replace("\\", "/").rstrip("/")
    name = os.path.basename(raw)
    stem, ext = os.path.splitext(name)
    out = {raw, name, stem}
    if ext:
        out.update({stem + ext, stem + ext.lower(), stem + ext.upper()})
    else:
        out.update({stem + ".png", stem + ".PNG"})
    return out


def load_split(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_json_list(path: Path):
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ocr_has(ocr: dict, image_id: str) -> bool:
    return any(a in ocr for a in aliases(image_id))


def image_exists(image_id: str) -> bool:
    name = os.path.basename(str(image_id).replace("\\", "/"))
    stem, _ = os.path.splitext(name)
    for cand in (IMAGE_DIR / name, IMAGE_DIR / f"{stem}.png", IMAGE_DIR / stem):
        if cand.is_file():
            return True
    return False


def is_valid_resume_checkpoint(ckpt_dir: Path) -> bool:
    if not ckpt_dir.is_dir():
        return False
    names = set(os.listdir(ckpt_dir))
    has_trainer_state = "trainer_state.json" in names
    has_deepspeed = "latest" in names or any(
        n.startswith("global_step") and (ckpt_dir / n).is_dir() for n in names
    )
    has_optimizer = bool(names & {"optimizer.pt", "optimizer.bin", "scheduler.pt", "rng_state.pth"})
    adapter_only = "mm_projector.bin" in names and not has_trainer_state and not has_deepspeed
    if adapter_only:
        return False
    return has_trainer_state and (has_deepspeed or has_optimizer)


def check_split(label: str, split_path: Path, ocr: dict) -> None:
    print(f"\n=== {label} split: {split_path} ===")
    if not split_path.is_file():
        print("MISSING FILE")
        return
    ids = load_split(split_path)
    print(f"lines: {len(ids)}")
    missing_img, missing_ocr = [], []
    for item in ids:
        if not image_exists(item):
            missing_img.append(item)
        if ocr is not None and not ocr_has(ocr, item):
            missing_ocr.append(item)
    print(f"missing images: {len(missing_img)}")
    print(f"missing OCR: {len(missing_ocr)}")
    for item in missing_img[:15]:
        print(f"  missing image: {item}")
    for item in missing_ocr[:15]:
        print(f"  missing OCR: {item}")


def check_llava_json(label: str, path: Path, ocr: dict) -> None:
    print(f"\n=== {label} LLaVA JSON: {path} ===")
    data = load_json_list(path)
    if data is None:
        print("MISSING FILE (required for --data_path; this is JSON, not mini_train.txt)")
        return
    if not isinstance(data, list):
        print(f"UNEXPECTED TYPE {type(data).__name__} (expected list)")
        return
    print(f"samples: {len(data)}")
    missing_img, missing_ocr, no_image = [], [], 0
    for sample in data:
        if "image" not in sample:
            no_image += 1
            continue
        image_file = sample["image"]
        if not image_exists(image_file):
            missing_img.append(image_file)
        if ocr is not None and not ocr_has(ocr, image_file):
            missing_ocr.append(image_file)
    print(f"samples without image field: {no_image}")
    print(f"missing images: {len(missing_img)}")
    print(f"missing OCR: {len(missing_ocr)}")
    for item in missing_img[:15]:
        print(f"  missing image: {item}")
    for item in missing_ocr[:15]:
        print(f"  missing OCR: {item}")


def main() -> int:
    print(f"repo root: {ROOT}")
    print(f"image dir exists: {IMAGE_DIR.is_dir()} ({IMAGE_DIR})")
    print(f"OCR exists: {OCR_FILE.is_file()} ({OCR_FILE})")
    print(f"PatentMME ckpt exists: {PATENTMME.is_file()} ({PATENTMME})")
    print(f"PatentLLaMA exists: {PATENTLLAMA.is_file()} ({PATENTLLAMA})")

    ocr = None
    if OCR_FILE.is_file():
        with OCR_FILE.open("r", encoding="utf-8") as f:
            ocr = json.load(f)
        print(f"OCR keys: {len(ocr)}")

    check_split("train", TRAIN_SPLIT, ocr)
    check_split("validation", VAL_SPLIT, ocr)
    check_llava_json("train", TRAIN_JSON, ocr)
    check_llava_json("validation", VAL_JSON, ocr)

    print("\n=== Stage-1 output checkpoints ===")
    for pattern in (
        "checkpoints/mlm_mim_pch_hupd_llama/pretrain_brief",
        "checkpoints/mlm_mim_pch_hupd_llama/pretrain_detailed",
        "checkpoints/mlm_mim_pch_hupd_llama/brief",
        "checkpoints/mlm_mim_pch_hupd_llama/detailed",
    ):
        d = Path(pattern)
        if not d.is_dir():
            print(f"{d}: not present")
            continue
        for ckpt in sorted(d.glob("checkpoint-*")):
            projector = ckpt / "mm_projector.bin"
            valid = is_valid_resume_checkpoint(ckpt)
            size = projector.stat().st_size if projector.is_file() else 0
            print(
                f"{ckpt}: resumable={valid} mm_projector.bin="
                f"{'yes '+str(size)+'B' if projector.is_file() else 'no'}"
            )

    print("\n=== NAKUL / hard-coded path grep (Stage 1/2 relevant) ===")
    needles = ("NAKUL", "nakul", "/data1/", "/DATA/nakul", "/data/nakul")
    for rel in (
        "llava/train/train.py",
        "llava/model/multimodal_encoder/patentmme_enocder.py",
        "scripts/v1_5/train_patentlmm_stage1.sh",
        "scripts/v1_5/train_patentlmm_stage2.sh",
        "finetuned_inference.py",
    ):
        p = Path(rel)
        if not p.is_file():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if any(n in line for n in needles):
                print(f"{rel}:{i}: {line.strip()[:200]}")

    print("\nDone. Stage 1/2 still require DATASET/llava_json/brief_train and brief_val JSON.")
    return 0


if __name__ == "__main__":
    sys.exit(main())