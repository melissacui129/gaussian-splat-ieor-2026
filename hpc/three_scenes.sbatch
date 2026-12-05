#!/bin/bash
# Our model on Blender scenes at Melissa's 3DGS settings (scripts/run_three_scenes.sh, our part only).
# Variants / budgets / scenes / seeds through the environment, e.g.
#   sbatch --export=ALL,VARIANTS=rand_color,BUDGETS=8000 -J ours-rc hpc/three_scenes.sbatch
# Runs resume from their checkpoints if a job is cut off: resubmit the same command.
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=0-08:00
#SBATCH --output=hpc/logs/%x-%j.out
set -eo pipefail
source hpc/env.sh
echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader) | commit $(git rev-parse --short HEAD)"
echo "VARIANTS=${VARIANTS:-all} BUDGETS=${BUDGETS:-8000 32000} SCENES=${SCENES:-lego chair ficus} SEEDS=${SEEDS:-0}"
PY=python SKIP_KERBL=1 bash scripts/run_three_scenes.sh
for d in output/three_scenes/*/; do
    [ -f "$d/metrics.json" ] && python -c "import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[1], round(m['PSNR'],2), round(m['SSIM'],3), round(m['LPIPS'],3), m['primitives'], round(m['train_minutes'],1))" "$d/metrics.json"
done
