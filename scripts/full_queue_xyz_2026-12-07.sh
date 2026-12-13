#!/bin/bash
# 2026-12-07 (midday): full 7K runs with the position learning rate x4 (--xyz_lr_scale 4), the winner of the
# small-budget screens (scripts/screen_xyz_lr_2026-12-07.sh: +1.41 dB over code8 at 1K / 2K in the fast protocol,
# better in all 6 pairs; capped 3DGS with its own position rate x4 got worse, so 3DGS stays at paper settings).
# Same protocol as scripts/full_queue_2026-12-07.sh (400x400, 7,000 iterations, random start, colour head, CUDA).
# A run that dies is retried once (rare silent start-up exits on this laptop); stderr -> output/full_queue_xyz_1207.err
#   PY=/path/to/python bash scripts/full_queue_xyz_2026-12-07.sh > output/full_queue_xyz_1207.log 2>&1
# Table: python scripts/compare_3dgs.py
export PY=${PY:-python}
SCENES="lego chair ficus"
ERR=output/full_queue_xyz_1207.err
full() {   # name budgets extra
    local name=$1 budgets=$2 extra=$3
    for b in $budgets; do
        for s in $SCENES; do
            local out="output/full/$name/${s}_$((b / 1000))k_s0"
            for try in 1 2; do
                echo "== $name $s $b try $try -> $out ($(date +%H:%M))"
                "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
                    --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims "$b" \
                    --max_prims "$b" --color_uv --seed 0 --resume $extra -m "$out" > /dev/null 2>> $ERR && break
                echo "FAILED $name $s $b try $try"
            done
        done
    done
}
COMBO="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500"
full code8_xyz4 "1000 2000 4000 8000" "$COMBO --profile --code_dim 8 --xyz_lr_scale 4"
full combo_profile_xyz4 "1000 2000 4000 8000" "$COMBO --profile --xyz_lr_scale 4"
echo "QUEUE DONE"
