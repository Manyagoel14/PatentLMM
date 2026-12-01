"""Append-only JSONL (and optional CSV) loss logs for PatentMME Lightning training."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytorch_lightning as pl


def _scalar(value: Any) -> float | int | None:
    if value is None:
        return None
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def _current_lr(trainer: pl.Trainer) -> float | None:
    optimizers = trainer.optimizers
    if not optimizers:
        return None
    opt = optimizers[0] if isinstance(optimizers, (list, tuple)) else optimizers
    groups = getattr(opt, "param_groups", None)
    if not groups:
        return None
    return _scalar(groups[0].get("lr"))


def _pick_metrics(metrics: dict[str, Any], prefix: str) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for key, value in metrics.items():
        if not str(key).startswith(prefix):
            continue
        number = _scalar(value)
        if number is not None:
            out[str(key)] = number
    return out


def _metric(metrics: dict[str, float | int], name: str) -> float | int | None:
    """Lightning may store `name`, `name_step`, or `name_epoch`. Prefer the bare name."""
    for key in (name, f"{name}_step", f"{name}_epoch"):
        if key in metrics:
            return metrics[key]
    return None


def _numbers_from_mapping(mapping: Any) -> dict[str, float | int]:
    """Read a loss dict from the step. `loss` is the same value as `total_loss`."""
    if not isinstance(mapping, dict):
        return {}
    out: dict[str, float | int] = {}
    total = _scalar(mapping.get("total_loss"))
    if total is None:
        total = _scalar(mapping.get("loss"))
    if total is not None:
        out["total_loss"] = total
    for key, value in mapping.items():
        if key in ("loss", "total_loss"):
            continue
        number = _scalar(value)
        if number is not None:
            out[str(key)] = number
    return out


_LOSS_KEYS = ("total_loss", "mlm_loss", "mim_loss", "pch_loss", "tna_loss")


def _mean_across_ranks(batches: list[dict[str, float | int]]) -> dict[str, float]:
    """Mean of this rank's batches, summed with the other GPUs when distributed."""
    import torch
    import torch.distributed as dist

    sums: list[float] = []
    counts: list[float] = []
    for key in _LOSS_KEYS:
        values = [batch[key] for batch in batches if key in batch]
        sums.append(float(sum(values)) if values else 0.0)
        counts.append(float(len(values)))
    packed = torch.tensor(sums + counts, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        if torch.cuda.is_available():
            packed = packed.to(torch.device("cuda", torch.cuda.current_device()))
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed = packed.detach().cpu()
    means: dict[str, float] = {}
    width = len(_LOSS_KEYS)
    for index, key in enumerate(_LOSS_KEYS):
        count = float(packed[width + index])
        if count > 0:
            means[key] = float(packed[index] / count)
    return means


class PatentMMELossLogger(pl.Callback):
    """Write train/val loss rows to JSONL without replacing WandB or checkpoints."""

    FIELDNAMES = [
        "timestamp",
        "phase",
        "global_step",
        "epoch",
        "learning_rate",
        "train_total_loss",
        "train_mlm_loss",
        "train_mim_loss",
        "train_pch_loss",
        "train_tna_loss",
        "val_total_loss",
        "val_mlm_loss",
        "val_mim_loss",
        "val_pch_loss",
        "val_tna_loss",
    ]

    def __init__(self, log_dir: str | Path, csv: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "loss_metrics.jsonl"
        self.csv_path = self.log_dir / "loss_metrics.csv" if csv else None
        self._csv_initialized = False
        self._train_batches: list[dict[str, float | int]] = []
        self._val_batches: list[dict[str, float | int]] = []
        self._announced = False
        self._warned = False
        print(f"PatentMME loss log: {self.jsonl_path}")

    def _append(self, row: dict[str, Any]) -> None:
        row = {k: row.get(k) for k in self.FIELDNAMES}
        if not self._announced:
            print(f"PatentMME loss log: writing {self.jsonl_path}")
            self._announced = True
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
        if self.csv_path is None:
            return
        write_header = not self._csv_initialized and not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._csv_initialized = True

    
    def _base_row(self, trainer: pl.Trainer, phase: str) -> dict[str, Any]:
        metrics = dict(trainer.callback_metrics)
        metrics.update(trainer.logged_metrics)

        train = _pick_metrics(metrics, "train_")
        val = _pick_metrics(metrics, "val_")

        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "global_step": _scalar(trainer.global_step),
            "epoch": _scalar(trainer.current_epoch),
            "learning_rate": _current_lr(trainer),
            "train_total_loss": None,
            "train_mlm_loss": None,
            "train_mim_loss": None,
            "train_pch_loss": None,
            "train_tna_loss": None,
            "val_total_loss": None,
            "val_mlm_loss": None,
            "val_mim_loss": None,
            "val_pch_loss": None,
            "val_tna_loss": None,
        }

        if phase == "train":
            for key in (
                "total_loss", "mlm_loss", "mim_loss",
                "pch_loss", "tna_loss",
            ):
                row[f"train_{key}"] = _metric(train, f"train_{key}")

        elif phase == "validation":
            for key in (
                "total_loss", "mlm_loss", "mim_loss",
                "pch_loss", "tna_loss",
            ):
                row[f"val_{key}"] = _metric(val, f"val_{key}")

        return row



    def _step_losses(self, pl_module, outputs) -> dict[str, float | int]:
        # Prefer the explicit output returned by the step.
        losses = _numbers_from_mapping(outputs)

        # Training returns only the scalar total loss.
        # Recover component losses from phase-specific logged metrics
        # only when they are available.
        if not losses:
            number = _scalar(outputs)
            if number is not None:
                losses["total_loss"] = number

        return losses


    def _apply_split_losses(self, row: dict[str, Any], losses: dict[str, float | int], prefix: str) -> None:
        for key, column in (
            ("total_loss", f"{prefix}_total_loss"),
            ("mlm_loss", f"{prefix}_mlm_loss"),
            ("mim_loss", f"{prefix}_mim_loss"),
            ("pch_loss", f"{prefix}_pch_loss"),
            ("tna_loss", f"{prefix}_tna_loss"),
        ):
            if key in losses:
                row[column] = losses[key]

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._train_batches = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        losses = self._step_losses(pl_module, outputs)
        if losses:
            self._train_batches.append(losses)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        means = _mean_across_ranks(self._train_batches)
        self._train_batches = []
        if not trainer.is_global_zero:
            return
        row = self._base_row(trainer, "train")
        self._apply_split_losses(row, means, "train")
        if row["train_total_loss"] is None:
            if not self._warned:
                print(
                    "PatentMMELossLogger: epoch ended with no train loss, "
                    f"so nothing was written to {self.jsonl_path}"
                )
                self._warned = True
            return
        self._append(row)

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        self._val_batches = []

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        losses = self._step_losses(pl_module, outputs)
        if losses:
            self._val_batches.append(losses)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if getattr(trainer, "sanity_checking", False):
            self._val_batches = []
            return
        means = _mean_across_ranks(self._val_batches)
        self._val_batches = []
        if not trainer.is_global_zero:
            return
        row = self._base_row(trainer, "validation")
        for key, column in (
            ("total_loss", "val_total_loss"),
            ("mlm_loss", "val_mlm_loss"),
            ("mim_loss", "val_mim_loss"),
            ("pch_loss", "val_pch_loss"),
            ("tna_loss", "val_tna_loss"),
        ):
            if key in means:
                row[column] = means[key]
        if row["val_total_loss"] is None:
            return
        self._append(row)
