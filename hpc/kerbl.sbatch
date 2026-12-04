#!/bin/bash
# WARNING: for NeRF-synthetic (Blender) scenes use hpc/kerbl_paper.sbatch instead. This newer code scores
# against black-background ground truth while rendering on white, giving ~4 dB PSNR (found 2026-12-03).
# Kerbl 3DGS baseline: train + render test views + metrics (official scripts).
#   sbatch -J kerbl-lego-30k hpc/kerbl.sbatch lego output/kerbl_lego_30k_r1 30000 -r 1
# Arguments: <scene> <output dir> <iterations> [extra train.py args]
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=0-03:00
#SBATCH --output=hpc/logs/%x-%j.out
set -eo pipefail
source hpc/env.sh
SCENE=$1; OUT=$2; ITERS=$3; shift 3
echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader) | commit $(git rev-parse --short HEAD)"
START=$(date +%s)
python train.py -s "data/nerf_synthetic/$SCENE" -m "$OUT" --eval -w --iterations "$ITERS" \
    --test_iterations -1 --save_iterations "$ITERS" "$@"
echo "train_minutes $(( ($(date +%s) - START) / 60 ))"
python render.py -m "$OUT" --iteration "$ITERS" --skip_train
python metrics.py -m "$OUT"
