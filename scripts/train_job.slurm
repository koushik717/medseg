#!/bin/bash
# =============================================================================
# train_job.slurm — MedSeg SLURM GPU Cluster Job Submission Script
#
# PURPOSE: Submit the MedSeg training script to a SLURM-managed HPC cluster.
# This script is designed for academic HPC clusters (e.g., at MCW, MIT, UCSF)
# running SLURM Workload Manager with GPU partitions.
#
# USAGE:
#   sbatch scripts/train_job.slurm
#
# MONITOR:
#   squeue -u $USER           # check job status
#   tail -f logs/train_%j.log # stream training logs (use actual job ID)
#   scancel <JOBID>           # cancel if needed
# =============================================================================

# ---- Job metadata ----
#SBATCH --job-name=medseg_train
#SBATCH --output=logs/train_%j.log     # stdout + stderr → logs/train_<jobid>.log
#SBATCH --error=logs/train_%j.err
#SBATCH --time=24:00:00                # wall-clock limit (adjust per cluster policy)
#SBATCH --nodes=1                      # single node (use >1 for DDP multi-node)
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8              # DataLoader workers (--num-workers in train.py)
#SBATCH --mem=64G                      # RAM (64 GB for 128³ volumes + CacheDataset)
#SBATCH --partition=gpu                # GPU partition name (cluster-specific; may be 'gpuq', 'v100', etc.)
#SBATCH --gres=gpu:1                   # Request 1 GPU; use gpu:a100:1 for specific model
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your@email.edu     # ← Replace with your institutional email

# ---- Environment setup ----
# Load required modules (module names are cluster-specific — check `module avail`)
module purge
module load cuda/12.1
module load anaconda3/2023.09

# Activate the conda environment with project dependencies
conda activate medseg
# Or, if using a venv: source /path/to/venv/bin/activate

# ---- Directory setup ----
PROJECT_DIR=/path/to/medseg              # ← Replace with your actual project path
DATA_DIR=/scratch/$USER/medseg_data     # Scratch is typically faster than home for I/O
CKPT_DIR=$PROJECT_DIR/backend/checkpoints

mkdir -p $DATA_DIR $CKPT_DIR logs

cd $PROJECT_DIR/backend

# ---- Print GPU info (useful for debugging the job log) ----
echo "========================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $SLURMD_NODENAME"
echo "GPUs:         $CUDA_VISIBLE_DEVICES"
echo "Start time:   $(date)"
echo "========================================"
nvidia-smi

# ---- Training ----
# All CLI args map directly to argparse in train.py
srun python train.py \
    --data-dir $DATA_DIR \
    --epochs 200 \
    --batch-size 2 \
    --lr 1e-4 \
    --weight-decay 1e-5 \
    --warmup-epochs 10 \
    --num-workers 8 \
    --device cuda \
    --checkpoint-dir $CKPT_DIR \
    --log-level INFO \
    --log-file $CKPT_DIR/train_${SLURM_JOB_ID}.log \
    --cache-rate 0.5

echo "========================================"
echo "Training complete at $(date)"
echo "Best checkpoint: $CKPT_DIR/model_best.pth"
echo "========================================"

# ---- Optional: Copy best model to a shared results dir ----
# cp $CKPT_DIR/model_best.pth /shared/results/medseg/model_best_$(date +%Y%m%d).pth
