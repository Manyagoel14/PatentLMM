#!/usr/bin/env python3
"""Inspect PatentMME Lightning checkpoints without modifying them."""
import argparse
from pathlib import Path
import torch


def human_size(num_bytes):
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def inspect_checkpoint(path: Path):
    print("\n" + "=" * 90)
    print(f"Checkpoint: {path}")
    try:
        size_bytes = path.stat().st_size
        print(f"File size: {human_size(size_bytes)} ({size_bytes:,} bytes)")
    except OSError as exc:
        print(f"Could not read file size: {exc}")
        return

    try:
        # Use only on trusted checkpoint files.
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
    except Exception as exc:
        print(f"Could not load checkpoint: {type(exc).__name__}: {exc}")
        return

    if not isinstance(checkpoint, dict):
        print(f"Top-level object type: {type(checkpoint).__name__}")
        return

    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        print("No state_dict mapping found.")
        return

    tensors = [(str(k), v) for k, v in state_dict.items() if torch.is_tensor(v)]
    print(f"State-dict tensors: {len(tensors):,}")
    print(f"Total tensor elements: {sum(v.numel() for _, v in tensors):,}")

    matches = [
        (name, tensor) for name, tensor in tensors
        if "pos_embed" in name.lower() or "position_embeddings" in name.lower()
    ]
    if not matches:
        print("\nNo tensor named with 'pos_embed' or 'position_embeddings' found.")
        print("Other position-related keys:")
        candidates = [
            (str(k), v) for k, v in state_dict.items()
            if "position" in str(k).lower() or "pos_" in str(k).lower()
        ]
        for name, value in candidates[:30]:
            shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
            print(f"  {name}: {shape}")
        if not candidates:
            print("  (none)")
    else:
        print("\nPositional embedding tensors:")
        for name, tensor in matches:
            print(f"  Key: {name}")
            print(f"    Shape: {tuple(tensor.shape)}")
            print(f"    Elements: {tensor.numel():,}")
            print(f"    Dtype: {tensor.dtype}")
            if tensor.ndim == 3 and tensor.shape[0] == 1:
                token_count = tensor.shape[1]
                patch_count = token_count - 1
                grid = int(patch_count ** 0.5)
                if grid * grid == patch_count:
                    print(f"    Tokens: {token_count} = {grid}x{grid} patches + 1 CLS token")
                else:
                    print(f"    Token count: {token_count} (not a square patch grid plus CLS)")
            print()

    print("Checkpoint metadata:")
    for key in ("epoch", "global_step", "pytorch-lightning_version"):
        if key in checkpoint:
            print(f"  {key}: {checkpoint[key]}")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect PatentMME checkpoint sizes and positional embedding shapes."
    )
    parser.add_argument("--dir", default="step2_training",
                        help="Directory containing .ckpt files (default: try_ckpt)")
    parser.add_argument("--recursive", action="store_true",
                        help="Search subdirectories recursively")
    parser.add_argument("--file", default="",
                        help="Inspect one specific checkpoint file")
    args = parser.parse_args()

    if args.file:
        path = Path(args.file).expanduser()
        if not path.is_file():
            raise SystemExit(f"Checkpoint file not found: {path}")
        inspect_checkpoint(path)
        return

    directory = Path(args.dir).expanduser()
    if not directory.is_dir():
        raise SystemExit(
            f"Checkpoint directory not found: {directory.resolve()}\n"
            "Run from the PatentMME repository or provide the correct --dir."
        )

    pattern = "**/*.ckpt" if args.recursive else "*.ckpt"
    checkpoints = sorted(p for p in directory.glob(pattern) if p.is_file())
    if not checkpoints:
        print(f"No .ckpt files found in {directory.resolve()}")
        return

    print(f"Found {len(checkpoints)} checkpoint(s) in {directory.resolve()}")
    for checkpoint_path in checkpoints:
        inspect_checkpoint(checkpoint_path)


if __name__ == "__main__":
    main()