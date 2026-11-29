#!/bin/bash
# v2 factorized model on lego / chair / ficus with the baseline notebook's settings:
# 400x400 (-r 2), white background, 7,000 iterations, all 200 held-out test views.
# Primitives grow by densification from 2,000 up to a budget of 8,000.
# Densification settings are the ones validated in testing/toy_v2_lego.ipynb.
#
# Usage (repo root):  PY=/path/to/python bash scripts/run_v2_three_scenes.sh
set -e
PY=${PY:-python}
for scene in lego chair ficus; do
  "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$scene" -m "output/v2_${scene}_r2_7k" -w -r 2 \
      --iterations 7000 --init_prims 2000 --max_prims 8000 \
      --densify_from 300 --densify_interval 150 --opacity_reset_interval 0 \
      --attention exact
done
