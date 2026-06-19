# =============================================================================
# MedSeg Backend Dockerfile
# Base: nvidia/cuda 12.1 runtime (Ubuntu 22.04)
#
# GPU runtime intent:
#   docker run --gpus all -p 8000:8000 medseg-backend
#
# CPU fallback (local dev, no NVIDIA driver):
#   docker run -p 8000:8000 medseg-backend
#   The app auto-detects CUDA availability and falls back to CPU.
# =============================================================================

FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# ---------- System dependencies ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3-pip \
        libgomp1 \
        # libgomp: required by PyTorch for OpenMP parallelism
        curl \
        git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Make python3.11 the default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# ---------- Working directory ----------
WORKDIR /app

# ---------- Python dependencies ----------
# Install PyTorch first (CUDA 12.1 wheels from official index)
# These wheels are ~2.5 GB — installing separately from other deps
# so Docker cache is not invalidated when requirements.txt changes.
RUN pip install --no-cache-dir \
    torch==2.3.1+cu121 \
    torchvision==0.18.1+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121

# Install remaining requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------- Application code ----------
COPY . .

# Create directories the app expects at runtime
RUN mkdir -p /app/checkpoints /tmp/medseg

# ---------- Runtime configuration ----------
# Checkpoint path — override with -e MEDSEG_CHECKPOINT=/path/to/best.pth
ENV MEDSEG_CHECKPOINT=/app/checkpoints/model_best.pth
# Device — set to 'cpu' if running without GPU
ENV MEDSEG_DEVICE=cuda
ENV LOG_LEVEL=INFO
ENV PYTHONUNBUFFERED=1

# ---------- Expose & entrypoint ----------
EXPOSE 8000

# Production: uvicorn with 4 workers
# For GPU inference, 1 worker is safer (shared VRAM); adjust for CPU
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
