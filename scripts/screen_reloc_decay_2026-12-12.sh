#!/bin/bash
# 2026-12-12: relocation rules in code instead of a per-budget hand choice (fast protocol, seed 0).
# Full 7K runs: constant 10% relocation beats capped 3DGS at 1K-2K but loses at 8K; 5% / 2.5% at 4K / 8K (~200 per
# step, chosen by hand) fixes it. Two budget-independent rules (train_factorized.py, 2026-12-12):
#   --relocate_max 200                       cap the number moved per step (the hand rule, now in code)
#   --relocate_decay linear|cosine           relocate a lot early, little late (late moves have no time to settle)
# A. 4K / 8K references (1K / 2K exist: output/fast/s_xyz4 = 2%, output/fast/w_reloc10 = 10% = 10% capped at 200):
#    d_c2 (2%), d_c10 (10%), d_cap200 (10%, at most 200)  -- does the fast protocol reproduce the 8K loss?
# B. decay rules at 1K-8K: d_lin10 (10% -> 0 linear), d_cos20 (20% -> 0 cosine)
#   PY=/path/to/python bash scripts/screen_reloc_decay_2026-12-12.sh > output/screen_reloc_decay_1212.log 2>&1
export PY=${PY:-python}
NETS="--hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
ERR=output/screen_reloc_decay_1212.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$NETS $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
run d_c2 "4000 8000" "--relocate_frac 0.02"
run d_c10 "4000 8000" "--relocate_frac 0.10"
run d_cap200 "4000 8000" "--relocate_frac 0.10 --relocate_max 200"
run d_lin10 "1000 2000 4000 8000" "--relocate_frac 0.10 --relocate_decay linear"
run d_cos20 "1000 2000 4000 8000" "--relocate_frac 0.20 --relocate_decay cosine"
echo "DECAY SCREEN DONE ($(date +%H:%M))"
