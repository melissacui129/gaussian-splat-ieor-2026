#!/bin/bash
# Kerbl 3DGS reproduction on all 8 NeRF-synthetic scenes with the paper-era code (414b553).
# One array task per scene; %2 keeps us within the 2-GPU-per-user limit.
#
#   sbatch -J kp-synth hpc/kerbl_paper_array.sbatch output/kerbl_paper/r1_30k 30000 -r 1
# Arguments: <output root, relative to this repo> <iterations> [extra train.py args]
# Paper protocol for the synthetic scenes: full resolution (-r 1), 30K iterations, white background,
# train on the 100 train views, score all 200 test views.
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --array=0-7%2
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=0-03:00
#SBATCH --output=hpc/logs/%x-%A_%a.out
set -eo pipefail
SCENES=(chair drums ficus hotdog lego materials mic ship)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
ROOT=$1; ITERS=$2; shift 2
exec bash hpc/kerbl_paper.sbatch "$SCENE" "$ROOT/$SCENE" "$ITERS" "$@"
