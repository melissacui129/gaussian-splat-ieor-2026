#!/bin/bash
# Fast test protocol for model changes (decided 2026-12-05): screen ideas cheaply before full 7K runs and
# comparisons with the 3DGS paper.
#   3 scenes (Lego, Chair, Ficus) x 4 primitive budgets (1K, 2K, 4K, 8K), seed 0, 400x400, white background,
#   all 200 test views, 3,000 iterations with the 7K schedule compressed (--schedule_scale 3000/7000),
#   random start with budget-many points (as capped 3DGS), CUDA backend, colour head on (the current best model).
# A change counts as an improvement if it wins consistently across the 12 (scene, budget) pairs; with one
# seed, single differences below ~0.7 dB are noise.
#
#   PY=/path/to/python NAME=baseline bash scripts/run_fast.sh
#   PY=... NAME=h8_k16 EXTRA="--hidden 8 --d_qk 8 --z_bins 16" bash scripts/run_fast.sh
#   [SCENES="lego chair ficus"] [BUDGETS="1000 2000 4000 8000"] [SEEDS="0"] [ITERS=3000] [COLOR=0: no colour head]
# Output: output/fast/<NAME>/<scene>_<N>k_s<seed>/ (metrics.json, log.txt). Finished runs are skipped,
# interrupted ones resume. Table: python scripts/fast_table.py
set -eo pipefail
PY=${PY:-python}
NAME=${NAME:?set NAME=<variant name>}
EXTRA=${EXTRA:-}
SCENES=${SCENES:-lego chair ficus}
BUDGETS=${BUDGETS:-1000 2000 4000 8000}
SEEDS=${SEEDS:-0}
ITERS=${ITERS:-3000}
COLOR_FLAG=--color_uv; [ "${COLOR:-1}" = 0 ] && COLOR_FLAG=
SCALE=$("$PY" -c "print(round($ITERS / 7000, 6))")
mkdir -p "output/fast/$NAME"
for seed in $SEEDS; do
    for budget in $BUDGETS; do
        for s in $SCENES; do
            out="output/fast/$NAME/${s}_$((budget / 1000))k_s${seed}"
            echo "== $NAME $s $budget seed $seed -> $out"
            "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations "$ITERS" \
                --schedule_scale "$SCALE" --renderer tiles --backend cuda --densify_until 2.143 \
                --init random --init_prims "$budget" --max_prims "$budget" $COLOR_FLAG --seed "$seed" \
                --resume $EXTRA -m "$out" > /dev/null
        done
    done
done
echo "ALL DONE $NAME"
