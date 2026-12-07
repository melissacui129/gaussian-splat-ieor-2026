#!/bin/bash
# Paper-era 3DGS (graphdeco-inria/gaussian-splatting @ 414b553) on a Blender scene (default Lego), on a
# Windows laptop, with the
# exact command of Melissa's Colab baseline (testing/Project_3_Baseline_11_22_ipynb.ipynb):
#   train.py --eval -w -r 2 --iterations 7000 --data_device cpu --test_iterations -1 --save_iterations 7000
# then the repo's own render.py (test views) and metrics.py (PSNR / SSIM / LPIPS-VGG).
#   1. uncapped (Lego: reproduces Melissa's 34.01 dB)
#   2. capped at 8K and 32K Gaussians (scripts/kerbl_capped.py): the equal-primitive-count baseline for
#      our 8K / 32K runs (scripts/run_lego_melissa_settings.sh)
#
# Local build of the CUDA extensions (Windows, MSVC 14.44 + CUDA 12.1; see docs/local_kerbl_build.md):
#   ext/kerbl-paper-414b553  simple_knn, diff_gaussian_rasterization   (pip install --target)
#   ext/pillow-10.4.0        Pillow 10.4.0 (Pillow >= 11 breaks this 3DGS version's Blender loader)
# Usage (from this repo's root, Git Bash):
#   SCENE=lego PY=/path/to/python KERBL=../kerbl-paper-414b553 EXT=../ext bash scripts/run_kerbl_local.sh [full|<N>k ...]
# then scripts/kerbl_stats.py (Gaussians, parameters, render time) for each run.
# Optional: KERBL_ARGS="--position_lr_init ..." extra train.py arguments, TAG=_xyz4 appended to the output name
# (2026-12-07: position learning-rate sweep of capped 3DGS, the fairness check for our own sweep).
set -eo pipefail
REPO=$(pwd)
PY=${PY:-python}
KERBL=$(cd "${KERBL:-../kerbl-paper-414b553}" && pwd -W)
EXT=$(cd "${EXT:-../ext}" && pwd -W)
export PYTHONPATH="$EXT/pillow-10.4.0;$EXT/kerbl-paper-414b553"
SCENE=${SCENE:-lego}
RUNS=${*:-full 8k 32k}
cd "$KERBL"
for R in $RUNS; do
    OUT="$REPO/output/kerbl_${SCENE}_melissa_$R${TAG:-}"
    if [ -f "$OUT/stats.json" ]; then echo "== $SCENE $R: done already, skipping"; continue; fi
    case $R in
        full) TRAIN=train.py; unset KERBL_MAX_GAUSSIANS ;;
        [0-9]*k) TRAIN="$REPO/scripts/kerbl_capped.py"; export KERBL_MAX_GAUSSIANS=$(( ${R%k} * 1000 )) ;;  # e.g. 1k, 8k, 32k
        *) echo "unknown run $R"; exit 1 ;;
    esac
    echo "== $SCENE $R: $TRAIN (cap ${KERBL_MAX_GAUSSIANS:-none}) -> $OUT"
    START=$(date +%s)        # includes scene loading, as in Melissa's timing
    # --port 0: the viewer socket only (6009 is in a Windows-reserved port range here); no effect on training
    "$PY" -W ignore "$TRAIN" -s "$REPO/data/nerf_synthetic/$SCENE" -m "$OUT" --eval -w -r 2 --iterations 7000 \
        --data_device cpu --test_iterations -1 --save_iterations 7000 --quiet --port 0 ${KERBL_ARGS:-}
    echo "train_seconds $(( $(date +%s) - START ))" | tee "$OUT/train_time.txt"
    "$PY" -W ignore render.py -m "$OUT" --iteration 7000 --skip_train --quiet
    "$PY" -W ignore metrics.py -m "$OUT"
    "$PY" -W ignore "$REPO/scripts/kerbl_stats.py" -m "$OUT" --iteration 7000
done
