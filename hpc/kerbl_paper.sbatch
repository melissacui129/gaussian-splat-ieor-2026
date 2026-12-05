#!/bin/bash
# Kerbl 3DGS with the paper-era code (graphdeco-inria/gaussian-splatting @ 414b553): train, render the
# test views, score them. This is the version to use for the benchmark reproduction. (The newer code in
# this repo, hpc/kerbl.sbatch, scores Blender scenes against black-background ground truth.)
#
#   sbatch -J kp-lego-30k hpc/kerbl_paper.sbatch lego output/kerbl_paper/lego_r1_30k 30000 -r 1
# Capped at a primitive budget (scripts/kerbl_capped.py):
#   sbatch --export=ALL,KERBL_MAX_GAUSSIANS=8000 -J kpcap ... hpc/kerbl_paper.sbatch ...
# Arguments: <scene> <output dir, relative to this repo> <iterations> [extra train.py args]
# Needs hpc/build_kerbl_paper.sbatch to have run once.
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=0-03:00
#SBATCH --output=hpc/logs/%x-%j.out
set -eo pipefail
source hpc/env.sh
REPO=$(pwd)
P=$WORK/kerbl-paper-414b553
export PYTHONPATH="$WORK/ext/kerbl-paper-414b553${PYTHONPATH:+:$PYTHONPATH}"
SCENE=$1; OUT=$REPO/$2; ITERS=$3; shift 3
echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader) | kerbl $(git -C "$P" rev-parse --short HEAD) | scripts $(git rev-parse --short HEAD)"
cd "$P"
# Optional primitive budget (fair equal-count baseline): KERBL_MAX_GAUSSIANS=<n> [KERBL_INIT_POINTS=<n>]
TRAIN=train.py
if [ -n "${KERBL_MAX_GAUSSIANS:-}" ]; then TRAIN="$REPO/scripts/kerbl_capped.py"; fi
START=$(date +%s)
python "$TRAIN" -s "$REPO/data/nerf_synthetic/$SCENE" -m "$OUT" --eval -w --iterations "$ITERS" \
    --test_iterations -1 --save_iterations "$ITERS" --quiet "$@"
echo "train_seconds $(( $(date +%s) - START ))" | tee "$OUT/train_time.txt"
python render.py -m "$OUT" --iteration "$ITERS" --skip_train --quiet
python metrics.py -m "$OUT"
# Gaussians, parameters and render time, measured like our evaluate()
python "$REPO/scripts/kerbl_stats.py" -m "$OUT" --iteration "$ITERS"
