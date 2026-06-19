"""
train.py — MedSeg Training Script

Usage:
    python train.py --epochs 100 --batch-size 2 --lr 1e-4 --device cuda
    python train.py --dummy-data --epochs 5 --device cpu   # quick smoke test

Features:
    - Mixed precision training (torch.cuda.amp) for GPU memory efficiency
    - Per-epoch Dice score tracking on validation set
    - Best model checkpoint saving (model_best.pth)
    - CSV metric logging for loss curves
    - CLI args compatible with SLURM job submission
    - DataParallel / DistributedDataParallel ready (see DEPLOYMENT.md)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Compose
from monai.utils import set_determinism
from torch.cuda.amp import GradScaler, autocast

from data_loader import NUM_CLASSES, get_dataloaders
from model import build_loss, build_model, build_optimizer, build_scheduler
from utils import MetricLogger, save_checkpoint, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    scaler: GradScaler,
    device: torch.device,
) -> float:
    """Run one training epoch with mixed precision.

    Args:
        model:     The U-Net.
        loader:    Training DataLoader.
        optimizer: Optimizer.
        loss_fn:   DiceLoss instance.
        scaler:    GradScaler for mixed precision (no-op on CPU).
        device:    Compute device.

    Returns:
        Mean training loss for this epoch.
    """
    model.train()
    total_loss = 0.0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        # labels from DummyDataset are already [B, H, W, D]; add channel dim for loss
        if labels.ndim == 4:
            labels = labels.unsqueeze(1)  # [B, 1, H, W, D]

        optimizer.zero_grad(set_to_none=True)

        # Mixed precision forward pass
        with autocast(enabled=(device.type == "cuda")):
            logits = model(images)          # [B, C, H, W, D]
            loss = loss_fn(logits, labels)

        scaler.scale(loss).backward()
        # Gradient clipping — prevents exploding gradients in deep 3D nets
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader,
    loss_fn,
    dice_metric: DiceMetric,
    post_pred,
    post_label,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model on validation set.

    Returns:
        (mean_val_loss, mean_val_dice)
    """
    model.eval()
    total_loss = 0.0
    dice_metric.reset()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        if labels.ndim == 4:
            labels = labels.unsqueeze(1)

        with autocast(enabled=(device.type == "cuda")):
            logits = model(images)
            loss = loss_fn(logits, labels)

        total_loss += loss.item()

        # Convert to one-hot predictions/labels for Dice metric
        pred_onehot = post_pred(logits)
        label_onehot = post_label(labels)
        dice_metric(y_pred=pred_onehot, y=label_onehot)

    mean_loss = total_loss / max(len(loader), 1)
    mean_dice = dice_metric.aggregate().item()
    dice_metric.reset()

    return mean_loss, mean_dice


# ---------------------------------------------------------------------------
# Main Training Entry Point
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    setup_logging(log_level=args.log_level, log_file=args.log_file)
    set_determinism(seed=args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available — falling back to CPU")
    logger.info("Training on device: %s", device)

    # ------- Data -------
    train_loader, val_loader, _ = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_rate=args.cache_rate,
        dummy_data=args.dummy_data,
        dummy_samples=args.dummy_samples,
    )
    logger.info("Loaded data — %d train batches, %d val batches", len(train_loader), len(val_loader))

    # ------- Model -------
    model = build_model().to(device)

    # Optional: Multi-GPU via DataParallel (simple, same-node only)
    # For cross-node distributed training see DEPLOYMENT.md (DistributedDataParallel)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        logger.info("Using DataParallel across %d GPUs", torch.cuda.device_count())
        model = torch.nn.DataParallel(model)

    # ------- Loss / Optimiser / Scheduler -------
    loss_fn = build_loss()
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, num_epochs=args.epochs, warmup_epochs=args.warmup_epochs)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # ------- Metrics (post-processing) -------
    # Convert model logits → discrete one-hot predictions for Dice computation
    post_pred = Compose([AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)])
    post_label = Compose([AsDiscrete(to_onehot=NUM_CLASSES)])
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    # ------- Logging & Checkpointing -------
    ckpt_dir = Path(args.checkpoint_dir)
    metric_log = MetricLogger(ckpt_dir / "training_log.csv")

    best_val_dice = -1.0
    start_epoch = 0

    # Resume from checkpoint if provided
    if args.resume and Path(args.resume).exists():
        from utils import load_checkpoint
        state = load_checkpoint(args.resume, model, optimizer, device=str(device))
        start_epoch = state.get("epoch", 0) + 1
        best_val_dice = state.get("val_dice", -1.0)
        logger.info("Resuming from epoch %d (best val_dice=%.4f)", start_epoch, best_val_dice)

    # ------- Training Loop -------
    logger.info("Starting training for %d epochs...", args.epochs)

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, scaler, device)
        val_loss, val_dice = validate(model, val_loader, loss_fn, dice_metric, post_pred, post_label, device)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        is_best = val_dice > best_val_dice
        if is_best:
            best_val_dice = val_dice

        save_checkpoint(model, optimizer, epoch, val_dice, ckpt_dir, is_best=is_best)
        metric_log.log(epoch, train_loss, val_loss, val_dice, current_lr)

    logger.info("Training complete. Best val Dice: %.4f", best_val_dice)
    logger.info("Checkpoints saved to: %s", ckpt_dir.resolve())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MedSeg — 3D UNet brain tumor segmentation training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    data = p.add_argument_group("Data")
    data.add_argument("--data-dir", default="./data", help="Root directory for MSD dataset")
    data.add_argument("--dummy-data", action="store_true", help="Use synthetic data (no download)")
    data.add_argument("--dummy-samples", type=int, default=40, help="# synthetic samples")
    data.add_argument("--cache-rate", type=float, default=0.1,
                      help="Fraction of dataset to cache in RAM (0.0–1.0)")

    # Training
    train = p.add_argument_group("Training")
    train.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    train.add_argument("--batch-size", type=int, default=2, help="Samples per batch")
    train.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    train.add_argument("--weight-decay", type=float, default=1e-5, help="AdamW weight decay")
    train.add_argument("--warmup-epochs", type=int, default=5, help="LR warmup epochs")
    train.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    train.add_argument("--seed", type=int, default=42, help="Random seed")

    # Device
    device = p.add_argument_group("Device")
    device.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Compute device")

    # Checkpoints & Logging
    ckpt = p.add_argument_group("Checkpoints & Logging")
    ckpt.add_argument("--checkpoint-dir", default="./checkpoints",
                      help="Directory for checkpoint files")
    ckpt.add_argument("--resume", default=None,
                      help="Path to checkpoint to resume training from")
    ckpt.add_argument("--log-level", default="INFO",
                      choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    ckpt.add_argument("--log-file", default=None,
                      help="Optional log file path")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
