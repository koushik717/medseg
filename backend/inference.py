"""
inference.py — MedSeg Inference Utilities

Handles:
- Loading a trained checkpoint and preparing the model for inference
- Running SlidingWindowInferer for memory-efficient prediction on full volumes
- Extracting all slices from a volume as base64 PNG strings (for the API)
- Writing the full segmentation mask back to a NIfTI file
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from monai.inferers import SlidingWindowInferer
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    Spacingd,
    SpatialPadd,
)

from data_loader import SPATIAL_SIZE, VOXEL_SPACING
from model import NUM_CLASSES, build_model
from utils import (
    LABEL_COLORS,
    extract_slice_at,
    load_checkpoint,
    png_bytes_to_base64,
    slice_to_png_bytes,
)

logger = logging.getLogger(__name__)

# Sliding window inference params — balances accuracy vs. VRAM usage
SW_ROI_SIZE = (128, 128, 128)   # tile size (must fit in VRAM for batch_size=1)
SW_BATCH_SIZE = 1               # how many tiles to process simultaneously
SW_OVERLAP = 0.25               # 25% overlap between adjacent tiles (Gaussian blending)


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_model(
    checkpoint_path: str | Path,
    device: str = "cpu",
) -> Tuple[nn.Module, Dict]:
    """Load the trained 3D U-Net from a checkpoint.

    Args:
        checkpoint_path: Path to model_best.pth or model_latest.pth.
        device:          'cpu' or 'cuda'.

    Returns:
        (model in eval mode, checkpoint metadata dict)
    """
    model = build_model()
    state = load_checkpoint(checkpoint_path, model, device=device)
    model = model.to(device)
    model.eval()
    logger.info("Model loaded for inference on device=%s", device)
    return model, state


# ---------------------------------------------------------------------------
# Preprocessing (inference-time, no label key)
# ---------------------------------------------------------------------------

def preprocess_nifti(nifti_path: str | Path) -> Tuple[torch.Tensor, nib.Nifti1Image]:
    """Load and preprocess a NIfTI file for model inference.

    Applies the same preprocessing as training (orientation, spacing, padding,
    intensity normalisation) but without label transforms or augmentation.

    Args:
        nifti_path: Path to a .nii.gz file.

    Returns:
        (preprocessed tensor [1, C, H, W, D], original nib.Nifti1Image for affine)
    """
    nifti_path = str(nifti_path)
    original_img = nib.load(nifti_path)

    transforms = Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            EnsureTyped(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=VOXEL_SPACING, mode="bilinear"),
            SpatialPadd(keys=["image"], spatial_size=SPATIAL_SIZE),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            EnsureTyped(keys=["image"]),
        ]
    )

    data = transforms({"image": nifti_path})
    tensor = data["image"].unsqueeze(0)  # add batch dim → [1, C, H, W, D]
    return tensor, original_img


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: str = "cpu",
) -> np.ndarray:
    """Run SlidingWindowInferer on the preprocessed image tensor.

    SlidingWindowInferer tiles the volume into overlapping patches,
    runs the model on each, and blends results with Gaussian weighting.
    This avoids OOM errors on large volumes that don't fit in VRAM at once.

    Args:
        model:        Trained U-Net in eval mode.
        image_tensor: Float tensor [1, C, H, W, D].
        device:       Compute device string.

    Returns:
        Integer segmentation mask [H, W, D], values 0–3.
    """
    inferer = SlidingWindowInferer(
        roi_size=SW_ROI_SIZE,
        sw_batch_size=SW_BATCH_SIZE,
        overlap=SW_OVERLAP,
        mode="gaussian",   # Gaussian blending — smoother boundary artefacts than 'constant'
    )

    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        logits = inferer(image_tensor, model)   # [1, C, H, W, D]

    # Convert logits → discrete class predictions
    pred = torch.argmax(logits, dim=1).squeeze(0)  # [H, W, D]
    mask = pred.cpu().numpy().astype(np.uint8)

    unique, counts = np.unique(mask, return_counts=True)
    logger.info(
        "Inference complete | label distribution: %s",
        {int(u): int(c) for u, c in zip(unique, counts)},
    )
    return mask


# ---------------------------------------------------------------------------
# Mask → NIfTI
# ---------------------------------------------------------------------------

def mask_to_nifti(
    mask: np.ndarray,
    reference_img: nib.Nifti1Image,
    out_path: str | Path,
) -> Path:
    """Save a segmentation mask array as a NIfTI file.

    Preserves the spatial affine from the original image so the mask
    is correctly registered in any viewer (e.g., 3D Slicer, ITK-SNAP).

    Args:
        mask:          Integer array [H, W, D], values 0–3.
        reference_img: Original NIfTI for affine + header.
        out_path:      Destination .nii.gz path.

    Returns:
        Resolved Path of the saved file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nifti_mask = nib.Nifti1Image(mask.astype(np.uint8), affine=reference_img.affine, header=reference_img.header)
    nifti_mask.header.set_data_dtype(np.uint8)
    nib.save(nifti_mask, str(out_path))

    logger.info("Segmentation mask saved to %s", out_path)
    return out_path.resolve()


# ---------------------------------------------------------------------------
# Slice Rendering for API
# ---------------------------------------------------------------------------

def render_all_slices(
    image_volume: np.ndarray,
    mask_volume: np.ndarray,
    axis: int = 2,
    channel: int = 0,
) -> List[str]:
    """Render all slices along an axis as base64 PNG data URLs.

    Used by the API to send slice-by-slice render data to the frontend
    without requiring the client to process NIfTI files.

    Args:
        image_volume: Float array [C, H, W, D] or [H, W, D].
        mask_volume:  Integer array [H, W, D], values 0–3.
        axis:         Spatial axis to iterate (0, 1, or 2).
        channel:      Modality channel to display.

    Returns:
        List of base64 PNG data URL strings, one per slice.
    """
    if image_volume.ndim == 4:
        depth = image_volume.shape[axis + 1]  # account for channel dim
    else:
        depth = image_volume.shape[axis]

    slices_b64: List[str] = []
    for z in range(depth):
        mri_sl = extract_slice_at(image_volume, z, axis=axis, channel=channel)
        lbl_sl = None

        if mask_volume is not None:
            # Extract corresponding label slice
            idx = [slice(None)] * 3
            idx[axis] = z
            lbl_sl = mask_volume[tuple(idx)]

        png = slice_to_png_bytes(mri_sl, lbl_sl)
        slices_b64.append(png_bytes_to_base64(png))

    return slices_b64


def render_middle_slice_b64(
    image_volume: np.ndarray,
    mask_volume: Optional[np.ndarray],
    axis: int = 2,
    channel: int = 0,
) -> str:
    """Render just the middle slice as a base64 PNG data URL (fast preview)."""
    if image_volume.ndim == 4:
        depth = image_volume.shape[axis + 1]
    else:
        depth = image_volume.shape[axis]

    mid = depth // 2
    mri_sl = extract_slice_at(image_volume, mid, axis=axis, channel=channel)

    lbl_sl = None
    if mask_volume is not None:
        idx = [slice(None)] * 3
        idx[axis] = mid
        lbl_sl = mask_volume[tuple(idx)]

    png = slice_to_png_bytes(mri_sl, lbl_sl)
    return png_bytes_to_base64(png)
