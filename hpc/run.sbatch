#!/bin/bash
# Generic GPU job: runs `python <args...>` from the repo root inside the project env.
#   sbatch -J v2-lego hpc/run.sbatch train_factorized.py -s data/nerf_synthetic/lego -m output/v2_lego -w -r 2
# Override resources on the command line, e.g.  sbatch --gres=gpu:h100:1 -t 6:00:00 ...
# edu account, partition/QoS burst (tested 2026-12-04; `short` with the default QoS `free` queued for hours).
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=0-04:00
#SBATCH --output=hpc/logs/%x-%j.out
set -eo pipefail
source hpc/env.sh
echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader) | commit $(git rev-parse --short HEAD)"
echo "python $*"
srun python "$@"
