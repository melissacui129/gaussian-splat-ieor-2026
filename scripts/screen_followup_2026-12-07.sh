#!/bin/bash
# 2026-12-07 follow-up to scripts/screen_small_budget_2026-12-07.sh: --xyz_lr_scale 2 was the only change that helped
# at 1K / 2K (+0.72 dB mean over the 4 finished pairs vs code8). Two runs of that screen died at start-up
# (s_noreloc Lego 1K, s_xyz2 Chair 2K; stderr was discarded), so stderr now goes to output/screen_followup_1207.err
# and a failed variant is retried once (finished runs are skipped).
#   PY=/path/to/python bash scripts/screen_followup_2026-12-07.sh
# Table: python scripts/fast_table.py --base code8
export PY=${PY:-python}
BASE="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500 --profile --code_dim 8"
ERR=output/screen_followup_1207.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$BASE $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
run s_xyz2 "1000 2000" "--xyz_lr_scale 2"                        # finish the screen
run s_noreloc "1000 2000" "--relocate_frac 0"
run s_xyz4 "1000 2000" "--xyz_lr_scale 4"                        # is 2 the right scale?
run s_xyz2_scal2 "1000 2000" "--xyz_lr_scale 2 --scaling_lr 0.01"
run s_xyz2 "4000 8000" "--xyz_lr_scale 2"                        # does it hold at larger budgets?
echo "FOLLOWUP DONE"
