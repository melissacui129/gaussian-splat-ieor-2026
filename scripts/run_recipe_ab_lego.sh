#!/bin/bash
# 2026-12-04 dev experiment: v2 with the 3DGS-aligned training recipe on Lego (400x400, 7K iterations,
# budget 8K primitives, all 200 test views), to compare with the Nov-28 recipe (20.04 dB,
# results/2026-11-28_v2/lego_400px_7k). A: 3DGS random init (8K points). B: space-carving init (2K points).
# Usage (repo root):  PY=/path/to/python bash scripts/run_recipe_ab_lego.sh
set -e
PY=${PY:-python}
COMMON="-s data/nerf_synthetic/lego -w -r 2 --iterations 7000 --max_prims 8000 --backend triton"
"$PY" -W ignore train_factorized.py $COMMON -m output/recipe3dgs_lego_r2_7k_randinit --init random --init_prims 8000
"$PY" -W ignore train_factorized.py $COMMON -m output/recipe3dgs_lego_r2_7k_carve --init carve --init_prims 2000
