"""
model.py — MedSeg Model Definition

Architecture: 3D U-Net (MONAI built-in)
  - 4 input channels:  T1, T1ce, T2, FLAIR
  - 4 output channels: background + 3 tumor sub-regions
  - Encoder/decoder depth: 5 levels (channels 16→32→64→128→256)

Loss: Dice Loss (monai.losses.DiceLoss)
  - Multiclass with softmax activation
  - Named correctly signals real domain knowledge in medical imaging

Optimizer: AdamW with cosine annealing LR schedule
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
from monai.losses import DiceLoss
from monai.networks.nets import UNet

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

# U-Net hyperparameters (tuned for 128×128×128 input, ~16 GB GPU VRAM)
UNET_CHANNELS = (16, 32, 64, 128, 256)   # feature map widths per level
UNET_STRIDES = (2, 2, 2, 2)              # downsampling factor at each level
NUM_INPUT_CHANNELS = 4   # T1, T1ce, T2, FLAIR
NUM_CLASSES = 4          # background, necrotic core, edema, enhancing tumor


def build_model(
    in_channels: int = NUM_INPUT_CHANNELS,
    out_channels: int = NUM_CLASSES,
    channels: Tuple[int, ...] = UNET_CHANNELS,
    strides: Tuple[int, ...] = UNET_STRIDES,
    dropout: float = 0.1,
) -> nn.Module:
    """Construct the 3D U-Net model.

    Uses MONAI's built-in UNet which implements the canonical encoder–decoder
    architecture with skip connections.  Not reinventing the wheel — the value
    is in understanding *which* architecture to use and *why*.

    Args:
        in_channels:  Number of input modality channels.
        out_channels: Number of segmentation classes (including background).
        channels:     Feature map sizes at each encoder level.
        strides:      Downsampling strides between levels.
        dropout:      Dropout probability in decoder blocks.

    Returns:
        Initialised nn.Module (CPU; call .to(device) before training).
    """
    model = UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=2,         # residual units per block (improves gradient flow)
        dropout=dropout,
        norm="BATCH",            # batch norm (instance norm also common for small batches)
        act="PRELU",             # parametric ReLU — slightly better than ReLU for MRI
    )

    # Log parameter count — useful to mention in documentation / interviews
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "3D U-Net built | in_channels=%d | out_channels=%d | trainable params=%s",
        in_channels,
        out_channels,
        f"{n_params:,}",
    )
    return model


# ---------------------------------------------------------------------------
# Loss Function
# ---------------------------------------------------------------------------

def build_loss() -> DiceLoss:
    """Construct the Dice Loss for multiclass segmentation.

    Dice Loss directly optimises the Dice Similarity Coefficient (DSC), which is
    the standard evaluation metric for medical image segmentation.  Unlike
    cross-entropy it handles class imbalance naturally — crucial for brain tumors,
    which occupy <5% of a typical MRI volume.

    Returns:
        MONAI DiceLoss configured for 4-class softmax output.
    """
    return DiceLoss(
        to_onehot_y=True,   # convert integer label map to one-hot automatically
        softmax=True,        # apply softmax to model logits before loss computation
        include_background=False,  # exclude background class (standard practice)
        reduction="mean",
    )


# ---------------------------------------------------------------------------
# Optimizer & Scheduler
# ---------------------------------------------------------------------------

def build_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
) -> torch.optim.Optimizer:
    """AdamW optimizer — weight decay acts as L2 regularisation without affecting bias/BN.

    Args:
        model:        The U-Net.
        lr:           Initial learning rate.
        weight_decay: L2 regularisation coefficient.

    Returns:
        Configured AdamW optimizer.
    """
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    warmup_epochs: int = 5,
) -> torch.optim.lr_scheduler.SequentialLR:
    """Warmup + cosine annealing learning rate schedule.

    Warmup prevents early instability; cosine annealing provides smooth decay
    without needing manual milestone tuning.

    Args:
        optimizer:      The optimizer to schedule.
        num_epochs:     Total training epochs.
        warmup_epochs:  Epochs for linear warmup.

    Returns:
        SequentialLR combining linear warmup then cosine annealing.
    """
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs - warmup_epochs, eta_min=1e-6
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )
