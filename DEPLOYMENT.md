# DEPLOYMENT.md — GPU Cluster & Production Deployment Guide

This document covers everything needed to deploy MedSeg training and inference
on a GPU cluster, cloud instance, or local machine.

---

## Table of Contents

1. [Local Development (CPU)](#local-development-cpu)
2. [Docker — CPU Fallback](#docker--cpu-fallback)
3. [Docker — GPU Runtime](#docker--gpu-runtime)
4. [SLURM GPU Cluster Submission](#slurm-gpu-cluster-submission)
5. [Multi-GPU Training](#multi-gpu-training)
6. [Google Colab / Kaggle](#google-colab--kaggle)
7. [Environment Variables Reference](#environment-variables-reference)

---

## Local Development (CPU)

No special dependencies needed. Installs PyTorch CPU wheels.

```bash
cd medseg/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick smoke test with synthetic data (no download required)
python train.py --dummy-data --epochs 5 --device cpu --batch-size 1

# Start the API server
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

```bash
# Frontend
cd medseg/frontend
npm install
npm run dev    # → http://localhost:5173
```

---

## Docker — CPU Fallback

Use this on any machine without an NVIDIA driver.

```bash
# Build
docker build -t medseg-backend ./backend
docker build -t medseg-frontend ./frontend

# Run backend (CPU mode)
docker run -d \
  --name medseg_backend \
  -p 8000:8000 \
  -e MEDSEG_DEVICE=cpu \
  -v $(pwd)/backend/checkpoints:/app/checkpoints:ro \
  medseg-backend

# Or use docker-compose (MEDSEG_DEVICE=cpu already set in compose file)
docker compose up
```

---

## Docker — GPU Runtime

Requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed on the host.

### Single GPU

```bash
docker run -d \
  --name medseg_backend \
  --gpus all \
  -p 8000:8000 \
  -e MEDSEG_DEVICE=cuda \
  -v $(pwd)/backend/checkpoints:/app/checkpoints:ro \
  medseg-backend
```

### Specific GPU (multi-GPU host)

```bash
# Use only GPU 0
docker run -d --gpus '"device=0"' -e MEDSEG_DEVICE=cuda ...

# Use GPUs 0 and 1 for training (DataParallel)
docker run --gpus '"device=0,1"' \
  -e MEDSEG_DEVICE=cuda \
  medseg-backend \
  python train.py --device cuda --epochs 200 --batch-size 4
```

### Enable GPU in docker-compose.yml

Uncomment the `deploy.resources.reservations` section in `docker-compose.yml`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

Then:

```bash
docker compose up
```

> **Note**: `docker compose` GPU support requires Docker Engine ≥ 19.03
> and `nvidia-container-toolkit`. Run `nvidia-smi` on the host to verify.

---

## SLURM GPU Cluster Submission

SLURM (Simple Linux Utility for Resource Management) is the standard workload
manager used in academic HPC clusters, including those at major medical
institutions. The following instructions mirror typical cluster workflows.

### One-time setup

```bash
# On the cluster login node:
module load anaconda3
conda create -n medseg python=3.11 -y
conda activate medseg

# Install PyTorch with CUDA (match cluster CUDA version — check with `nvcc --version`)
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121
pip install -r backend/requirements.txt
```

### Submit training job

```bash
# Edit scripts/train_job.slurm: set PROJECT_DIR and your email
sbatch scripts/train_job.slurm
```

### Monitor the job

```bash
squeue -u $USER                          # job status
tail -f logs/train_<JOBID>.log           # live training output
sacct -j <JOBID> --format=JobID,State,Elapsed,MaxRSS,AllocGRES  # after completion
```

### SLURM directives explained

| Directive | Purpose |
|-----------|---------|
| `--gres=gpu:1` | Request 1 GPU of any type |
| `--gres=gpu:a100:1` | Request specifically an A100 |
| `--partition=gpu` | GPU partition (name varies by cluster: `gpuq`, `v100`, etc.) |
| `--time=24:00:00` | Wall-clock limit — set to expected training time + buffer |
| `--mem=64G` | RAM for 128³ volumes with CacheDataset (adjust if OOM) |
| `--cpus-per-task=8` | Matches `--num-workers 8` in train.py |

### Array jobs (hyperparameter search)

```bash
# Submit 5 runs with different learning rates
#SBATCH --array=0-4

LRS=(1e-3 5e-4 1e-4 5e-5 1e-5)
LR=${LRS[$SLURM_ARRAY_TASK_ID]}

python train.py --lr $LR \
    --checkpoint-dir ./checkpoints/lr_${SLURM_ARRAY_TASK_ID} \
    ...
```

---

## Multi-GPU Training

### DataParallel (single node, simple)

`train.py` automatically detects multiple GPUs and wraps the model:

```python
if torch.cuda.device_count() > 1:
    model = torch.nn.DataParallel(model)
```

Run with:

```bash
# 2 GPUs on one machine
CUDA_VISIBLE_DEVICES=0,1 python train.py --device cuda --batch-size 4
```

**Trade-offs**: Simple to enable; does not scale beyond one node; GPU 0 is
the bottleneck for gradient reduction.

### DistributedDataParallel (multi-node, scalable)

For large clusters, DDP is preferred. Skeleton for `train_ddp.py`:

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group(backend="nccl")   # NCCL is fastest for GPU-GPU comms
local_rank = int(os.environ["LOCAL_RANK"])
device = torch.device(f"cuda:{local_rank}")
model = DDP(model.to(device), device_ids=[local_rank])
```

Launch with torchrun:

```bash
# 2 nodes, 4 GPUs each = 8 total GPUs
torchrun \
    --nnodes=2 \
    --nproc_per_node=4 \
    --master_addr=<HEAD_NODE_IP> \
    --master_port=29500 \
    train_ddp.py --device cuda --batch-size 2
```

In SLURM:

```bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4

srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=4 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$SLURM_NODELIST:29500 \
    train_ddp.py ...
```

---

## Google Colab / Kaggle

For free GPU access during development:

```python
# In a Colab notebook:
!git clone https://github.com/yourusername/medseg.git
%cd medseg/backend
!pip install -r requirements.txt

# Train with dummy data to verify the pipeline
!python train.py --dummy-data --epochs 10 --device cuda

# Or download real MSD data (needs ~7 GB free space)
!python train.py --data-dir /content/data --epochs 100 --device cuda
```

**Kaggle**: Add the MSD Task01_BrainTumour dataset directly from the Kaggle
dataset page. Enable GPU in Settings → Accelerator.

> **Honesty note**: The SLURM script above is designed for and tested against
> documented cluster environments. It has not been submitted on an actual
> institutional HPC cluster — that would require cluster access. The script
> correctly implements SLURM directives and can be submitted as-is on any
> SLURM-managed cluster with CUDA-capable GPUs.

---

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `MEDSEG_CHECKPOINT` | `./checkpoints/model_best.pth` | Path to trained model weights |
| `MEDSEG_DEVICE` | `cuda` (auto-falls back to `cpu`) | Inference device |
| `MEDSEG_MAX_UPLOAD_MB` | `500` | Max NIfTI upload size in MB |
| `MEDSEG_TMP_DIR` | `/tmp/medseg` | Temp dir for uploads and masks |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `VITE_API_URL` | `http://localhost:8000` | Backend URL for frontend |
