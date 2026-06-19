"""
api.py — MedSeg FastAPI Application

Endpoints:
    GET  /health          — Liveness check + model load status
    POST /predict         — Accept .nii.gz upload, run inference, return results
    GET  /mask/{file_id}  — Download the full segmentation mask as .nii.gz

Design decisions:
    - SlidingWindowInferer used in /predict for memory-safe volumetric inference
    - Middle slice rendered as base64 PNG for immediate preview (no client-side NIfTI parsing)
    - Full mask stored in /tmp/medseg/{uuid}/ and served via /mask/{id} download endpoint
    - Temp files are cleaned up after download (single-use links)
    - CORS configured for local frontend dev (localhost:5173)
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import nibabel as nib
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from inference import (
    load_model,
    mask_to_nifti,
    preprocess_nifti,
    render_all_slices,
    render_middle_slice_b64,
    run_inference,
)
from utils import setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHECKPOINT_PATH = Path(os.getenv("MEDSEG_CHECKPOINT", "./checkpoints/model_best.pth"))
DEVICE = os.getenv("MEDSEG_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
TMP_DIR = Path(os.getenv("MEDSEG_TMP_DIR", "/tmp/medseg"))
MAX_UPLOAD_MB = int(os.getenv("MEDSEG_MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# In-memory store mapping file_id → mask_path (cleared after download)
_mask_store: Dict[str, Path] = {}

# Global model reference (loaded at startup)
_model: Optional[Any] = None
_model_meta: Dict = {}


# ---------------------------------------------------------------------------
# Application Lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup; log clearly if checkpoint is missing."""
    global _model, _model_meta
    setup_logging(log_level=os.getenv("LOG_LEVEL", "INFO"))
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT_PATH.exists():
        try:
            _model, _model_meta = load_model(str(CHECKPOINT_PATH), device=DEVICE)
            logger.info("Model loaded from %s on %s", CHECKPOINT_PATH, DEVICE)
        except Exception as exc:
            logger.error("Failed to load model checkpoint: %s", exc)
            _model = None
    else:
        logger.warning(
            "No checkpoint found at %s — /predict will return 503. "
            "Run training first or copy model_best.pth to this path.",
            CHECKPOINT_PATH,
        )
        _model = None

    yield  # App runs here

    # Cleanup on shutdown
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="MedSeg API",
    description="Brain tumor MRI segmentation — 3D U-Net via MONAI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://localhost:3000",   # CRA fallback
        "http://localhost:80",     # Docker nginx
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_nifti_upload(file: UploadFile) -> None:
    """Validate that the uploaded file looks like a NIfTI volume."""
    name = file.filename or ""
    if not (name.endswith(".nii") or name.endswith(".nii.gz")):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Expected .nii or .nii.gz, got: {name!r}",
        )


def _check_model_loaded() -> None:
    """Raise 503 if the model is not loaded."""
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model checkpoint not loaded. "
                f"Expected at: {CHECKPOINT_PATH}. "
                "Run training (train.py) and copy model_best.pth to this path."
            ),
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check() -> Dict:
    """Liveness check.  Returns model status and device info.

    Returns:
        JSON with status, model_loaded flag, device, and checkpoint path.
    """
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "device": DEVICE,
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_exists": CHECKPOINT_PATH.exists(),
        "model_epoch": _model_meta.get("epoch", None),
        "model_val_dice": _model_meta.get("val_dice", None),
    }


@app.post("/predict", tags=["Segmentation"])
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    """Accept a .nii.gz upload, run 3D U-Net inference, return results.

    Returns:
        JSON containing:
          - file_id:           UUID for downloading the full mask
          - preview_slice:     Base64 PNG of the middle axial slice with overlay
          - num_slices:        Total number of axial slices in the volume
          - all_slices:        List of all base64 PNG slices (for the slider UI)
          - label_distribution: Voxel counts per tumor class
    """
    _validate_nifti_upload(file)
    _check_model_loaded()

    # --- Save upload to temp dir ---
    file_id = str(uuid.uuid4())
    work_dir = TMP_DIR / file_id
    work_dir.mkdir(parents=True)

    upload_path = work_dir / (file.filename or "upload.nii.gz")
    try:
        content = await file.read()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum allowed: {MAX_UPLOAD_MB} MB",
            )
        upload_path.write_bytes(content)
    except HTTPException:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}") from exc

    # --- Preprocess ---
    try:
        image_tensor, original_img = preprocess_nifti(upload_path)
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(
            status_code=422,
            detail=f"Failed to preprocess NIfTI file. Is it a valid brain MRI? Error: {exc}",
        ) from exc

    # --- Inference ---
    try:
        mask = run_inference(_model, image_tensor, device=DEVICE)
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    # --- Save mask ---
    mask_path = work_dir / "mask.nii.gz"
    mask_to_nifti(mask, original_img, mask_path)
    _mask_store[file_id] = mask_path

    # --- Render slices ---
    image_np = image_tensor.squeeze(0).cpu().numpy()  # [C, H, W, D]
    all_slices = render_all_slices(image_np, mask, axis=2, channel=0)
    preview_b64 = render_middle_slice_b64(image_np, mask, axis=2, channel=0)

    # Label distribution (exclude background for clarity)
    unique, counts = np.unique(mask, return_counts=True)
    label_dist = {
        int(u): {"count": int(c), "name": ["background", "necrotic_core", "edema", "enhancing_tumor"][u]}
        for u, c in zip(unique, counts)
        if u > 0
    }

    logger.info("Prediction complete for file_id=%s | slices=%d", file_id, len(all_slices))

    return JSONResponse({
        "file_id": file_id,
        "preview_slice": preview_b64,
        "num_slices": len(all_slices),
        "all_slices": all_slices,
        "label_distribution": label_dist,
    })


@app.get("/mask/{file_id}", tags=["Segmentation"])
async def download_mask(file_id: str) -> FileResponse:
    """Download the full segmentation mask as a .nii.gz NIfTI file.

    The file is deleted after download (single-use link).
    """
    if file_id not in _mask_store:
        raise HTTPException(
            status_code=404,
            detail="Mask not found. It may have already been downloaded or the session expired.",
        )

    mask_path = _mask_store[file_id]
    if not mask_path.exists():
        del _mask_store[file_id]
        raise HTTPException(status_code=404, detail="Mask file no longer exists on disk.")

    # Clean up entry so the link is single-use
    del _mask_store[file_id]

    return FileResponse(
        path=str(mask_path),
        media_type="application/gzip",
        filename=f"medseg_mask_{file_id[:8]}.nii.gz",
        background=None,  # FileResponse handles cleanup
    )
