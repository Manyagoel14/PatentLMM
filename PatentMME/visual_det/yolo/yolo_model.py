"""YOLO model constructor shared by train and infer.

Default training checkpoint is YOLO26 medium (`yolo26m.pt`). Nano YOLOv8
was too small to compete with Faster R-CNN on patent figures.
"""

from __future__ import annotations

from pathlib import Path
import torch
from ultralytics import YOLO


def build_model(checkpoint: str | Path, device: torch.device) -> YOLO:
    """Load a YOLO checkpoint/model and move inference to the requested device."""
    model = YOLO(str(checkpoint))
    return model
