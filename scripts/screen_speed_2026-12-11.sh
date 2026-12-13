#!/bin/bash
# 2026-12-11 afternoon: speed screen (fast protocol, Lego / Chair / Ficus x 1K / 2K, seed 0). Base = code8 + position
# lr x4 + relocate 10% (best after the overnight waves, output/fast/w_reloc10). What does each shading-cost knob cost
# in quality? Render time is re-measured afterwards for all runs back to back (scripts/bench_render.py), because
# the time recorded at the end of training drifts with the laptop GPU's state.
#   v_s4 / v_s2   4 / 2 samples per primitive segment instead of 8
#   v_h4          hidden 4, d_qk 4 instead of 8 (smaller per-primitive networks)
#   v_z8          8 depth bins in the k-grid instead of 16
#   v_tf32        TF32 tensor-core arithmetic in the kernels
#   v_lite        4 samples + hidden 4 + d_qk 4 + 8 bins together
#   PY=/path/to/python bash scripts/screen_speed_2026-12-11.sh > output/screen_speed_1211.log 2>&1
export PY=${PY:-python}
BASE="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.10 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
ERR=output/screen_speed_1211.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$BASE $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
run v_s4 "1000 2000" "--samples 4"
run v_h4 "1000 2000" "--hidden 4 --d_qk 4"
run v_z8 "1000 2000" "--z_bins 8"
run v_s2 "1000 2000" "--samples 2"
run v_tf32 "1000 2000" "--kernel_precision tf32"
run v_lite "1000 2000" "--samples 4 --hidden 4 --d_qk 4 --z_bins 8"
echo "SPEED SCREEN DONE ($(date +%H:%M))"
