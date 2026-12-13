#!/bin/bash
# 2026-12-12: full 7K protocol, seeds 0 and 1, for the budget-free relocation alternative "20% per step, cosine
# decay to 0" (tied with the ~200 cap rule in the fast screen, scripts/screen_reloc_decay_2026-12-12.sh).
# 4K / 8K only by default: at 1K / 2K the fast screen showed no difference from flat 10%.
#   PY=... bash scripts/full_queue_cos20_2026-12-12.sh > output/full_cos20_1212.log 2>&1
export PY=${PY:-python}
BUDGETS=${BUDGETS:-4000 8000}
SCENES="lego chair ficus"
ERR=output/full_cos20_1212.err
NETS="--hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
RULE="--relocate_frac 0.20 --relocate_decay cosine"
for seed in 0 1; do
    for b in $BUDGETS; do
        for s in $SCENES; do
            out="output/full/code8_xyz4_cos20/${s}_$((b / 1000))k_s$seed"
            for try in 1 2; do
                echo "== cos20 $s $b seed $seed try $try ($(date +%H:%M))"
                "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
                    --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims "$b" \
                    --max_prims "$b" --color_uv --seed "$seed" --resume $NETS $RULE -m "$out" > /dev/null 2>> $ERR && break
                echo "FAILED cos20 $s $b try $try"
            done
        done
    done
done
echo "COS20 DONE ($(date +%H:%M))"
