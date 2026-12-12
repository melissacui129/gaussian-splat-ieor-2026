#!/bin/bash
# 2026-12-12 (afternoon): sensitivity of the cosine relocation rule to its start fraction (fast protocol, seed 0).
# Main model: --relocate_frac 0.20 --relocate_decay cosine (output/fast/d_cos20 has 1K-8K). Is 20% a sharp optimum?
# Start fractions 10%, 30%, 40% at 1K / 4K / 8K on Lego / Chair / Ficus.
#   PY=/path/to/python bash scripts/screen_cos_frac_2026-12-12.sh > output/screen_cos_frac_1212.log 2>&1
export PY=${PY:-python}
NETS="--hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
ERR=output/screen_cos_frac_1212.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$NETS $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
for f in 10 30 40; do
    run d_cos$f "1000 4000 8000" "--relocate_frac 0.$f --relocate_decay cosine"
done
echo "COS FRAC SCREEN DONE ($(date +%H:%M))"
