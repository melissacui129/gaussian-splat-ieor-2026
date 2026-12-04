#!/bin/bash
# Our model (v2) on Lego with the hyperparameters of Melissa's 3DGS baseline
# (testing/Project_3_Baseline_11_22_ipynb.ipynb: 400x400, 7,000 iterations, white background, all 200 test
# views, 3DGS defaults), trained like 3DGS on the full image every step (stage-2 tile kernel).
#   - 3DGS defaults at 7K iterations: densification window (until 15K) covers the whole run, including
#     opacity resets at 3K and 6K  ->  --densify_until 2.143 (= 15000 / 7000)
#   - deliberate differences: primitive budget (8K, then 32K); start from 2K space-carved points instead of
#     100K random points (random starts tested worse under a budget, see worklog 2026-12-04)
# Usage (repo root):  PY=/path/to/python bash scripts/run_lego_melissa_settings.sh
# --resume: rerunning this script after an interruption (e.g. a Windows Update reboot) continues each run
# from its last checkpoint (every 500 iterations); a finished run is skipped
set -e
PY=${PY:-python}
COMMON="-s data/nerf_synthetic/lego -w -r 2 --iterations 7000 --renderer tiles --backend triton
        --densify_until 2.143 --init carve --init_prims 2000 --resume"
"$PY" -W ignore train_factorized.py $COMMON --max_prims 8000 -m output/melissa_settings_lego_tiles_8k
"$PY" -W ignore train_factorized.py $COMMON --max_prims 32000 -m output/melissa_settings_lego_tiles_32k
