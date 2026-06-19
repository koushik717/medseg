"""
utils.py — MedSeg Utilities

Helpers for:
- Structured logging setup
- CSV metric logging (training loss + Dice curves)
- Checkpoint saving / loading
- Slice extraction and PNG encoding for API responses
"""

from __future__ import annotations

import base64
import csv
import io
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure structured console (and optional file) logging.

    Args:
        log_level: One of DEBUG, INFO, WARNING, ERROR.
        log_file:  Optional path to write logs to disk.
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handlers: List[logging.Handler] = [logging.StreamHandler()]

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=fmt,
        handlers=handlers,
    )
    # Suppress noisy third-party loggers
    logging.getLogger("monai").setLevel(logging.WARNING)
    logging.getLogger("nibabel").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# CSV Metric Logger
# ---------------------------------------------------------------------------

class MetricLogger:
    """Logs training/validation metrics to a CSV file for later plotting.

    Example::

        log = MetricLogger("outputs/training_log.csv")
        log.log(epoch=1, train_loss=0.42, val_loss=0.38, val_dice=0.61)
    """

    FIELDS = ["epoch", "timestamp", "train_loss", "val_loss", "val_dice", "lr"]

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False

    def _init_file(self) -> None:
        if not self._initialized:
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDS)
                writer.writeheader()
            self._initialized = True

    def log(self, epoch: int, train_loss: float, val_loss: float, val_dice: float, lr: float) -> None:
        """Append one row to the CSV log."""
        self._init_file()
        row = {
            "epoch": epoch,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_dice": f"{val_dice:.6f}",
            "lr": f"{lr:.2e}",
        }
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writerow(row)

        logger.info(
            "Epoch %03d | train_loss=%.4f | val_loss=%.4f | val_dice=%.4f | lr=%.2e",
            epoch, train_loss, val_loss, val_dice, lr,
        )


# ---------------------------------------------------------------------------
# Checkpoint Management
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_dice: float,
    path: str | Path,
    is_best: bool = False,
) -> None:
    """Save a training checkpoint.

    Args:
        model:     The U-Net model.
        optimizer: Optimizer state.
        epoch:     Current epoch number.
        val_dice:  Validation Dice score at this checkpoint.
        path:      Directory to save checkpoints.
        is_best:   If True, also saves a copy as model_best.pth.
    """
    ckpt_dir = Path(path)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "val_dice": val_dice,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    latest_path = ckpt_dir / "model_latest.pth"
    torch.save(state, latest_path)

    if is_best:
        best_path = ckpt_dir / "model_best.pth"
        torch.save(state, best_path)
        logger.info("✓ New best model saved  (epoch=%d, val_dice=%.4f)", epoch, val_dice)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict:
    """Load a checkpoint and restore model (and optionally optimizer) state.

    Args:
        path:      Path to the .pth checkpoint file.
        model:     Model to load weights into.
        optimizer: Optional optimizer to restore state.
        device:    Target device for loading ('cpu' or 'cuda').

    Returns:
        The full checkpoint dict (contains epoch, val_dice, etc.)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(str(path), map_location=device)
    model.load_state_dict(state["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    logger.info(
        "Loaded checkpoint from %s (epoch=%d, val_dice=%.4f)",
        path.name,
        state.get("epoch", -1),
        state.get("val_dice", float("nan")),
    )
    return state


# ---------------------------------------------------------------------------
# Slice Extraction & Visualization
# ---------------------------------------------------------------------------

# Tumor class color map (RGBA) — matches frontend canvas overlay colors
LABEL_COLORS = {
    0: (0, 0, 0, 0),            # background: transparent
    1: (220, 50, 50, 180),      # necrotic core: red
    2: (240, 200, 40, 180),     # edema: yellow
    3: (50, 205, 80, 180),      # enhancing tumor: green
}


def extract_middle_slice(
    volume: np.ndarray,
    axis: int = 2,
    channel: int = 0,
) -> np.ndarray:
    """Extract the middle 2D slice from a 3D (or 4D) volume.

    Args:
        volume: Array of shape [C, H, W, D] or [H, W, D].
        axis:   Spatial axis to slice along (0=H, 1=W, 2=D).
        channel: Channel index to extract (ignored for 3D input).

    Returns:
        2D float32 array normalised to [0, 1].
    """
    if volume.ndim == 4:
        vol = volume[channel]  # [H, W, D]
    elif volume.ndim == 3:
        vol = volume
    else:
        raise ValueError(f"Expected 3D or 4D volume, got shape {volume.shape}")

    slices = [slice(None)] * 3
    mid = vol.shape[axis] // 2
    slices[axis] = mid
    sl = vol[tuple(slices)]  # [H, W] or [W, D] or [H, D]

    # Normalise to [0, 1] for display
    mn, mx = sl.min(), sl.max()
    if mx - mn > 1e-8:
        sl = (sl - mn) / (mx - mn)
    return sl.astype(np.float32)


def extract_slice_at(
    volume: np.ndarray,
    z: int,
    axis: int = 2,
    channel: int = 0,
) -> np.ndarray:
    """Extract an arbitrary 2D slice at position z along the given axis."""
    if volume.ndim == 4:
        vol = volume[channel]
    else:
        vol = volume

    slices = [slice(None)] * 3
    slices[axis] = z
    sl = vol[tuple(slices)]

    mn, mx = sl.min(), sl.max()
    if mx - mn > 1e-8:
        sl = (sl - mn) / (mx - mn)
    return sl.astype(np.float32)


def slice_to_png_bytes(
    mri_slice: np.ndarray,
    label_slice: Optional[np.ndarray] = None,
    alpha: float = 0.45,
) -> bytes:
    """Convert a 2D MRI slice (+ optional segmentation overlay) to PNG bytes.

    Args:
        mri_slice:   2D float array in [0, 1], shape [H, W].
        label_slice: 2D integer array, shape [H, W], values 0–3 (tumor classes).
        alpha:       Overlay opacity for segmentation mask.

    Returns:
        PNG-encoded bytes.
    """
    # Convert grayscale MRI to RGB
    gray = (mri_slice * 255).clip(0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)  # [H, W, 3]

    if label_slice is not None:
        overlay = np.zeros((*label_slice.shape, 4), dtype=np.uint8)
        for class_id, color in LABEL_COLORS.items():
            if class_id == 0:
                continue
            mask = label_slice == class_id
            overlay[mask] = color

        # Alpha blend
        a = overlay[..., 3:4].astype(np.float32) / 255.0 * alpha
        rgb = (rgb * (1 - a) + overlay[..., :3] * a).clip(0, 255).astype(np.uint8)

    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def png_bytes_to_base64(png_bytes: bytes) -> str:
    """Encode PNG bytes as a base64 data URL."""
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    return f"data:image/png;base64,{b64}"
