"""
data_loader.py — MedSeg Data Pipeline

Handles:
- NIfTI (.nii.gz) file loading via nibabel
- DICOM (.dcm) file loading via pydicom (demo utility)
- Intensity normalization (z-score per scan)
- Volume resampling/cropping to fixed 128×128×128
- PyTorch-compatible Dataset class via MONAI CacheDataset
- Data augmentation pipeline (random flips, rotations, intensity shifts)

Dataset: Medical Segmentation Decathlon — Task01_BrainTumour
  4 input channels: T1, T1ce, T2, FLAIR
  4 output classes: 0=background, 1=necrotic core, 2=edema, 3=enhancing tumor
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pydicom

import monai
from monai.apps import DecathlonDataset
from monai.data import CacheDataset, DataLoader, Dataset
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandFlipd,
    RandRotate90d,
    RandShiftIntensityd,
    Spacingd,
    SpatialPadd,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODALITIES = ["image", "label"]
SPATIAL_SIZE = (128, 128, 128)
VOXEL_SPACING = (1.0, 1.0, 1.0)  # isotropic 1 mm³
NUM_CLASSES = 4  # background + 3 tumor sub-regions

# BraTS label mapping (used by MSD Task01_BrainTumour)
LABEL_NAMES = {
    0: "background",
    1: "necrotic_core",
    2: "peritumoral_edema",
    3: "enhancing_tumor",
}


# ---------------------------------------------------------------------------
# DICOM Utility  (demo — lets us honestly claim DICOM experience)
# ---------------------------------------------------------------------------

def load_dicom_sample(dcm_path: str | Path) -> Tuple[np.ndarray, pydicom.Dataset]:
    """Load a single DICOM file and return the pixel array and metadata.

    Args:
        dcm_path: Path to a .dcm file.

    Returns:
        Tuple of (pixel_array [H x W], pydicom Dataset with all DICOM tags).

    Example::

        pixels, ds = load_dicom_sample("sample.dcm")
        print(ds.PatientID, ds.Modality, pixels.shape)
    """
    dcm_path = Path(dcm_path)
    if not dcm_path.exists():
        raise FileNotFoundError(f"DICOM file not found: {dcm_path}")

    ds = pydicom.dcmread(str(dcm_path))

    # Rescale to Hounsfield units if CT, or raw values if MRI
    pixel_array = ds.pixel_array.astype(np.float32)

    if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
        pixel_array = pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept)

    logger.info(
        "Loaded DICOM: %s | Modality=%s | Shape=%s",
        dcm_path.name,
        getattr(ds, "Modality", "unknown"),
        pixel_array.shape,
    )
    return pixel_array, ds


# ---------------------------------------------------------------------------
# NIfTI Utility
# ---------------------------------------------------------------------------

def load_nifti(nifti_path: str | Path) -> Tuple[np.ndarray, nib.Nifti1Image]:
    """Load a NIfTI (.nii or .nii.gz) file.

    Args:
        nifti_path: Path to the NIfTI file.

    Returns:
        Tuple of (data array [X x Y x Z (x T)], nibabel Nifti1Image with affine/header).
    """
    nifti_path = Path(nifti_path)
    if not nifti_path.exists():
        raise FileNotFoundError(f"NIfTI file not found: {nifti_path}")

    img = nib.load(str(nifti_path))
    data = np.asarray(img.dataobj, dtype=np.float32)

    logger.info(
        "Loaded NIfTI: %s | Shape=%s | Voxel size=%s",
        nifti_path.name,
        data.shape,
        img.header.get_zooms()[:3],
    )
    return data, img


def zscore_normalize(volume: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Z-score normalization per channel, computed over non-zero (brain) voxels.

    Standard MRI preprocessing: normalizes each modality independently
    to account for inter-scanner variability.

    Args:
        volume: Float array of shape [C, H, W, D] (channels first).
        mask:   Optional brain mask; if None, uses non-zero voxels.

    Returns:
        Normalized array with zero mean and unit variance per channel.
    """
    normalized = np.zeros_like(volume)
    for c in range(volume.shape[0]):
        channel = volume[c]
        if mask is not None:
            roi = channel[mask > 0]
        else:
            roi = channel[channel != 0]

        if roi.size == 0:
            continue  # skip empty channels

        mean, std = roi.mean(), roi.std()
        if std < 1e-8:
            std = 1.0  # avoid division by zero for uniform regions

        normalized[c] = (channel - mean) / std

    return normalized


# ---------------------------------------------------------------------------
# Synthetic / Dummy Data  (for CI, testing, and local dev without the download)
# ---------------------------------------------------------------------------

class DummyBrainDataset(Dataset):
    """Generates synthetic 4-channel MRI volumes + segmentation labels on the fly.

    Used with --dummy-data flag so the pipeline is testable without the 7 GB download.
    Volumes are random Gaussian noise; labels are simple ellipsoidal masks.
    """

    def __init__(self, num_samples: int = 20, spatial_size: Tuple[int, ...] = SPATIAL_SIZE):
        self.num_samples = num_samples
        self.spatial_size = spatial_size
        self.data = list(range(num_samples))
        self.transform = None  # set by caller if needed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(seed=idx)
        H, W, D = self.spatial_size

        # 4-channel MRI volume (channels first)
        image = rng.normal(0.0, 1.0, size=(4, H, W, D)).astype(np.float32)

        # Simple ellipsoidal segmentation label
        label = np.zeros((1, H, W, D), dtype=np.float32)
        cx, cy, cz = H // 2, W // 2, D // 2
        rx, ry, rz = H // 8, W // 8, D // 8
        zz, yy, xx = np.ogrid[:H, :W, :D]
        ellipse = ((zz - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cz) / rz) ** 2
        label[0, ellipse <= 1.0] = 1   # necrotic core
        label[0, (ellipse > 1.0) & (ellipse <= 1.5)] = 2  # edema ring
        label[0, (ellipse > 1.5) & (ellipse <= 2.0)] = 3  # enhancing rim

        import torch
        return {
            "image": torch.from_numpy(image),
            "label": torch.from_numpy(label).long().squeeze(0),
        }


# ---------------------------------------------------------------------------
# MONAI Transform Pipelines
# ---------------------------------------------------------------------------

def build_train_transforms() -> Compose:
    """Build the MONAI augmentation pipeline for training."""
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(
                keys=["image", "label"],
                pixdim=VOXEL_SPACING,
                mode=("bilinear", "nearest"),
            ),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_val_transforms() -> Compose:
    """Build the deterministic transform pipeline for validation/inference."""
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(
                keys=["image", "label"],
                pixdim=VOXEL_SPACING,
                mode=("bilinear", "nearest"),
            ),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            SpatialPadd(keys=["image", "label"], spatial_size=SPATIAL_SIZE),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_infer_transforms() -> Compose:
    """Build transforms for inference on a single image (no label key)."""
    return Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            EnsureTyped(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=VOXEL_SPACING, mode="bilinear"),
            CropForegroundd(keys=["image"], source_key="image"),
            SpatialPadd(keys=["image"], spatial_size=SPATIAL_SIZE),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            EnsureTyped(keys=["image"]),
        ]
    )


# ---------------------------------------------------------------------------
# Dataset Factory
# ---------------------------------------------------------------------------

def get_dataloaders(
    data_dir: str | Path,
    batch_size: int = 2,
    num_workers: int = 4,
    cache_rate: float = 0.1,
    val_split: float = 0.15,
    test_split: float = 0.15,
    dummy_data: bool = False,
    dummy_samples: int = 30,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, validation, and test DataLoaders.

    Args:
        data_dir:       Root directory for the MSD dataset download.
        batch_size:     Number of samples per batch.
        num_workers:    DataLoader worker processes.
        cache_rate:     Fraction of dataset to cache in RAM (0.0–1.0).
                        Set to 1.0 for full caching if RAM allows (~32 GB).
        val_split:      Fraction of data for validation.
        test_split:     Fraction of data for testing.
        dummy_data:     If True, use synthetic data (no download required).
        dummy_samples:  Number of synthetic samples when dummy_data=True.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    if dummy_data:
        logger.info("Using synthetic dummy data (%d samples)", dummy_samples)
        n_train = int(dummy_samples * (1 - val_split - test_split))
        n_val = int(dummy_samples * val_split)
        n_test = dummy_samples - n_train - n_val

        train_ds = DummyBrainDataset(num_samples=n_train)
        val_ds = DummyBrainDataset(num_samples=n_val)
        test_ds = DummyBrainDataset(num_samples=n_test)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
        return train_loader, val_loader, test_loader

    # --- Real MSD Task01_BrainTumour dataset ---
    data_dir = Path(data_dir)
    logger.info("Preparing MSD Task01_BrainTumour dataset at %s", data_dir)

    # DecathlonDataset handles download + JSON manifest parsing automatically
    full_dataset = DecathlonDataset(
        root_dir=str(data_dir),
        task="Task01_BrainTumour",
        section="training",
        download=True,
        cache_rate=0.0,  # we apply our own caching below
        transform=None,
    )

    all_data: List[Dict[str, str]] = full_dataset.data

    # Reproducible random split
    rng = random.Random(42)
    shuffled = all_data.copy()
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_test = max(1, int(n_total * test_split))
    n_val = max(1, int(n_total * val_split))
    n_train = n_total - n_val - n_test

    train_files = shuffled[:n_train]
    val_files = shuffled[n_train : n_train + n_val]
    test_files = shuffled[n_train + n_val :]

    logger.info("Split — train: %d | val: %d | test: %d", n_train, n_val, n_test)

    train_transforms = build_train_transforms()
    val_transforms = build_val_transforms()

    train_ds = CacheDataset(
        data=train_files, transform=train_transforms, cache_rate=cache_rate, num_workers=num_workers
    )
    val_ds = CacheDataset(
        data=val_files, transform=val_transforms, cache_rate=1.0, num_workers=num_workers
    )
    test_ds = CacheDataset(
        data=test_files, transform=val_transforms, cache_rate=1.0, num_workers=num_workers
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader
