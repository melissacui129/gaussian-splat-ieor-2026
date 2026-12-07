#!/bin/bash
# 2026-12-07: why do we lose to capped 3DGS at 1K? Train-view PSNR shows underfitting, not overfitting
# (Lego 1K: ours 23.1 train / 22.5 test, 3DGS 24.9 / 24.4; scripts/train_view_psnr.py). Fast protocol
# (scripts/run_fast.sh, 3,000 iterations) at 1K and 2K on Lego / Chair / Ficus, one optimisation change at a
# time on top of code8 (combo_profile + --code_dim 8; its 1K / 2K runs in output/fast/code8 are the reference).
#   PY=/path/to/python bash scripts/screen_small_budget_2026-12-07.sh
# Table: python scripts/fast_table.py --base code8
export PY=${PY:-python}
BASE="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500 --profile --code_dim 8"
run() {   # name extra
    echo "== screen $1 ($(date +%H:%M))"
    NAME=$1 BUDGETS="1000 2000" EXTRA="$BASE $2" bash scripts/run_fast.sh > /dev/null 2>&1 || echo "FAILED $1"
}
run s_noreloc "--relocate_frac 0"                # relocation churn at small budgets
run s_noreset "--opacity_reset_interval 0"       # opacity resets (white-background reset at densify_from stays off too)
run s_xyz2 "--xyz_lr_scale 2"                    # primitives must travel further when there are few
run s_scal2 "--scaling_lr 0.01"
run s_attn5 "--attn_lr 0.005"                    # network / decoder learning rate
run s_thr1 "--densify_grad_threshold 0.0001"     # more relocation candidates
echo "SCREEN DONE"
