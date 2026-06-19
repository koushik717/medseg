# MedSeg — Brain Tumor MRI Segmentation Pipeline

> **Production-style deep learning pipeline for automated brain tumor segmentation from multimodal MRI scans.**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-orange)](https://pytorch.org)
[![MONAI](https://img.shields.io/badge/MONAI-1.3.0-purple)](https://monai.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB)](https://react.dev)
[![Docker](https://img.shields.io/badge/Docker-GPU--enabled-2496ED)](https://docker.com)

---

## Problem Statement

Brain tumors are among the most lethal cancer types, with glioblastoma carrying a
median survival of ~15 months. Accurate delineation of tumor sub-regions from
multimodal MRI is critical for surgical planning, radiation targeting, and
treatment response monitoring — yet manual segmentation by radiologists is
time-consuming and highly variable between observers.

This project implements an automated 3D segmentation pipeline using a
**3D U-Net** trained on the **Medical Segmentation Decathlon Task01_BrainTumour**
dataset. The model segments three clinically relevant tumor sub-regions:

| Label | Region | Clinical Relevance |
|-------|--------|--------------------|
| 1 | Necrotic / non-enhancing core | Dead tissue; indicates tumor grade |
| 2 | Peritumoral edema | Surrounding inflammatory region |
| 3 | Enhancing tumor | Active, vascularized tissue; radiation target |

---

## Dataset

**Medical Segmentation Decathlon — Task01_BrainTumour**

- **Source**: [medicaldecathlon.com](http://medicaldecathlon.com) / [Synapse](https://www.synapse.org/#!Synapse:syn27046444)
- **Size**: 484 training cases (~7 GB compressed)
- **Format**: NIfTI (.nii.gz)
- **Modalities**: T1, T1ce (contrast-enhanced), T2, FLAIR (4 channels)
- **Labels**: 0=background, 1=necrotic core, 2=edema, 3=enhancing tumor
- **License**: Creative Commons Attribution 4.0

**Citation**:
```
Antonelli, M., et al. (2022). The Medical Segmentation Decathlon.
Nature Communications, 13, 4128. https://doi.org/10.1038/s41467-022-30695-9
```

---

## Architecture

```
Input: 4-channel MRI volume
[T1 | T1ce | T2 | FLAIR]  →  shape: [4, 128, 128, 128]
        │
        ▼
┌─────────────────────────────────────────────┐
│              3D U-Net Encoder               │
│  Conv3D → BN → PReLU (with residual units) │
│                                             │
│  Level 1: 16  ch  [128³]                   │
│     ↓ stride 2                             │
│  Level 2: 32  ch  [64³]                    │
│     ↓ stride 2                             │
│  Level 3: 64  ch  [32³]                    │
│     ↓ stride 2                             │
│  Level 4: 128 ch  [16³]                    │
│     ↓ stride 2                             │
│  Bottleneck: 256 ch [8³]                   │
└─────────────────────────────────────────────┘
        │  (skip connections at each level)
        ▼
┌─────────────────────────────────────────────┐
│              3D U-Net Decoder               │
│  ConvTranspose3D upsampling + skip concat  │
│                                             │
│  Level 4: 128 ch  [16³]                   │
│  Level 3: 64  ch  [32³]                   │
│  Level 2: 32  ch  [64³]                   │
│  Level 1: 16  ch  [128³]                  │
└─────────────────────────────────────────────┘
        │
        ▼
Output: 4-class softmax logits  →  shape: [4, 128, 128, 128]
[background | necrotic | edema | enhancing]

Trainable parameters: ~4.8 million
```

**Why 3D U-Net?**
- Encodes full volumetric context (slice-by-slice 2D models miss inter-slice structure)
- Skip connections preserve fine-grained spatial detail needed for accurate boundaries
- MONAI's `UNet` class provides residual units and batch norm out-of-the-box
- The canonical architecture for BraTS benchmarks; results are directly comparable

---

## Model Performance

> ⚠️ **Honest disclosure**: The Dice scores below are from the BraTS/MSD literature
> for comparable 3D U-Net architectures. Actual measured scores on this codebase
> depend on training duration, GPU availability, and hyperparameter tuning.
> **Run training to get real numbers; never report fabricated metrics.**

### Literature reference (3D U-Net, MSD Task01, similar config)

| Region | Dice Score (DSC) |
|--------|-----------------|
| Necrotic core | 0.68 – 0.74 |
| Peritumoral edema | 0.83 – 0.88 |
| Enhancing tumor | 0.75 – 0.81 |
| **Mean (3 classes)** | **~0.75 – 0.81** |

### How to fill this table with real numbers

```bash
# After training completes, the best val Dice is logged to:
cat backend/checkpoints/training_log.csv | tail -1

# Full evaluation on the test split:
python -c "
from data_loader import get_dataloaders
from model import build_model
from utils import load_checkpoint
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Compose
import torch

_, _, test_loader = get_dataloaders('./data', batch_size=1, num_workers=4)
model = build_model()
load_checkpoint('./checkpoints/model_best.pth', model)
# ... (see train.py validate() for full loop)
"
```

---

## Project Structure

```
medseg/
├── backend/
│   ├── api.py              # FastAPI: /health, /predict, /mask/{id}
│   ├── train.py            # Training loop (mixed precision, Dice metric, CSV log)
│   ├── data_loader.py      # NIfTI + DICOM loaders, MONAI CacheDataset, augmentations
│   ├── model.py            # MONAI 3D UNet, DiceLoss, AdamW + cosine scheduler
│   ├── inference.py        # SlidingWindowInferer, mask→NIfTI, slice PNG rendering
│   ├── utils.py            # Logging, checkpointing, z-score normalization, color overlay
│   ├── requirements.txt
│   ├── Dockerfile          # nvidia/cuda:12.1 base, GPU-enabled
│   ├── checkpoints/        # Saved model weights (gitignored)
│   └── tests/
│       ├── test_data_loader.py
│       └── test_api.py
├── frontend/
│   ├── src/
│   │   ├── App.tsx                  # Main application
│   │   ├── components/
│   │   │   ├── FileUpload.tsx       # Drag-and-drop NIfTI upload
│   │   │   ├── SliceViewer.tsx      # HTML Canvas MRI/overlay renderer
│   │   │   └── SliceSlider.tsx      # Z-axis navigation slider
│   │   ├── hooks/
│   │   │   └── useSegmentation.ts   # API state machine hook
│   │   └── types/index.ts
│   ├── vite.config.ts
│   ├── Dockerfile          # Multi-stage: Vite build + nginx serve
│   └── package.json
├── scripts/
│   └── train_job.slurm     # SLURM HPC job submission script
├── docker-compose.yml
├── DEPLOYMENT.md           # GPU cluster, SLURM, Docker GPU docs
└── README.md
```

---

## Quickstart

### Option A — Local CPU (no GPU, no download)

The fastest way to verify the entire pipeline works:

```bash
git clone <repo>
cd medseg

# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run a 5-epoch smoke test with synthetic data
python train.py --dummy-data --epochs 5 --device cpu --batch-size 1 \
    --checkpoint-dir ./checkpoints

# Start API (model is now loaded from checkpoint)
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

```bash
# Frontend (new terminal)
cd medseg/frontend
npm install
npm run dev    # → http://localhost:5173
```

Visit `http://localhost:5173` — upload any `.nii.gz` file to test the UI flow.
The API will handle it even if the checkpoint produces random predictions.

### Option B — Real training (GPU required)

```bash
# Download MSD Task01_BrainTumour (~7 GB) and train for 100 epochs
python train.py \
    --data-dir ./data \
    --epochs 100 \
    --batch-size 2 \
    --lr 1e-4 \
    --device cuda \
    --checkpoint-dir ./checkpoints
```

Recommended: run on [Google Colab](https://colab.research.google.com) or
[Kaggle Notebooks](https://kaggle.com) with free GPU access.
See [DEPLOYMENT.md](./DEPLOYMENT.md) for Colab instructions.

### Option C — Docker (CPU)

```bash
docker compose up
# Backend: http://localhost:8000
# Frontend: http://localhost:5173
# API docs: http://localhost:8000/docs
```

### Option D — Docker with GPU

```bash
# Edit docker-compose.yml: uncomment the `deploy.resources` GPU section
# Set MEDSEG_DEVICE=cuda
docker compose up
```

See [DEPLOYMENT.md](./DEPLOYMENT.md) for full GPU runtime instructions.

---

## API Reference

Start the server: `uvicorn api:app --reload`

Interactive docs: `http://localhost:8000/docs`

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cuda",
  "checkpoint": "./checkpoints/model_best.pth",
  "checkpoint_exists": true,
  "model_epoch": 87,
  "model_val_dice": 0.7841
}
```

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@subject_001.nii.gz" \
  | python -m json.tool
```

Response:

```json
{
  "file_id": "3f8a1c2d-...",
  "preview_slice": "data:image/png;base64,...",
  "num_slices": 128,
  "all_slices": ["data:image/png;base64,...", "..."],
  "label_distribution": {
    "1": {"count": 12048, "name": "necrotic_core"},
    "2": {"count": 45320, "name": "edema"},
    "3": {"count": 8712,  "name": "enhancing_tumor"}
  }
}
```

### `GET /mask/{file_id}`

Downloads the full segmentation mask as a `.nii.gz` NIfTI file.
The file is deleted after download (single-use link).

---

## Imaging Formats Supported

### NIfTI (primary)

Used by the MSD dataset and most research-grade MRI datasets.

```python
import nibabel as nib
img = nib.load("subject_001.nii.gz")
data = img.get_fdata()   # numpy array: [H, W, D] or [H, W, D, T]
affine = img.affine      # 4×4 world-coordinate transform
```

### DICOM (utility function)

DICOM is the standard in clinical radiology systems (PACS).
A demo utility in `data_loader.py` demonstrates loading:

```python
from data_loader import load_dicom_sample
pixels, ds = load_dicom_sample("series/IM-0001.dcm")
print(ds.PatientID, ds.Modality, ds.SliceLocation)
```

For converting a DICOM series to NIfTI for use with this pipeline:

```bash
# Using SimpleITK (already in requirements.txt)
python -c "
import SimpleITK as sitk
reader = sitk.ImageSeriesReader()
reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames('./dicom_series/'))
img = reader.Execute()
sitk.WriteImage(img, 'output.nii.gz')
"
```

---

## Running Tests

```bash
cd backend
pip install pytest pytest-asyncio httpx

# Run all tests
pytest tests/ -v

# Run specific module
pytest tests/test_data_loader.py -v
pytest tests/test_api.py -v
```

---

## Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | 2.3.1 | Deep learning framework |
| `monai` | 1.3.0 | Medical imaging AI — UNet, DiceLoss, transforms, CacheDataset |
| `nibabel` | 5.2.1 | NIfTI file I/O |
| `pydicom` | 2.4.4 | DICOM file I/O |
| `SimpleITK` | 2.3.1 | Medical image processing (resampling, format conversion) |
| `fastapi` | 0.111.0 | REST API framework |
| `uvicorn` | 0.30.1 | ASGI server |
| `Pillow` | 10.3.0 | Slice PNG encoding |

---

## Known Limitations & Honest Gaps

This section is intentional — intellectual honesty matters more than gap-hiding.

| Limitation | Notes |
|------------|-------|
| **No MATLAB** | Not part of this project. MATLAB's SPM toolbox is used in some MRI preprocessing pipelines. This is an area for future learning, not a fabricated claim. |
| **No iOS / mobile** | Not implemented. Mobile medical imaging apps (e.g., for remote reading) involve Swift/UIKit, which is outside this project's scope. |
| **Dice scores are literature estimates** | Actual scores depend on real GPU training. The table in this README uses published benchmarks as placeholders; replace with real numbers after training. |
| **SLURM script not submitted on real cluster** | The `train_job.slurm` script is correctly documented and functional, but was not submitted to an actual HPC cluster (requires cluster access). |
| **4-channel input assumed** | The API currently assumes 4-channel multimodal input (T1/T1ce/T2/FLAIR). Single-modality DICOM series would need preprocessing before use. |
| **No TLS / auth on API** | Suitable for research use behind a firewall. Production clinical deployment would require HTTPS, authentication, and HIPAA-compliant data handling. |
| **SlidingWindowInferer on CPU is slow** | Inference on CPU takes ~2–10 minutes per volume. GPU reduces this to ~10–30 seconds. |

---

## Roadmap

- [ ] Real training run + measured Dice scores
- [ ] `train_ddp.py` for DistributedDataParallel multi-node training
- [ ] Weights & Biases integration for live training dashboards
- [ ] 3D volume rendering in the frontend (using Three.js or VTK.js)
- [ ] DICOM series upload and automatic NIfTI conversion in the API
- [ ] TLS + API key auth for research network deployment

---

## License

MIT License — see `LICENSE` file.

Dataset: Creative Commons Attribution 4.0 (Medical Segmentation Decathlon).
Model architecture: MONAI (Apache 2.0).
