#!/bin/bash
# 2026-12-11 afternoon, follow-up quality screen after the speed screen (fast protocol, Lego / Chair / Ficus x 1K / 2K,
# seed 0). Base = code8 + position lr x4 + relocate 10% (w_reloc10) unless BASE_EXTRA adds the speed setting that
# the speed screen (scripts/screen_speed_2026-12-11.sh) found to be free. Ideas aimed at the small budgets, where
# moving primitives (relocation) was the big lever overnight:
#   b_noreset   no opacity resets (3DGS-MCMC has none; relocation already removes transparent primitives)
#   b_grad1     densification gradient threshold 1e-4 instead of 2e-4 (more relocation targets per step)
#   b_from200   densification / relocation from iteration 200 instead of 500 (full-schedule units)
#   b_gap0      relocation also right after an opacity reset (lost overnight)
#   b_scale2    scale learning rate x2
#   b_codesh4   view-dependent colour decoded from the code (25 instead of 69 numbers per primitive; lost overnight)
#   PY=/path/to/python [BASE_EXTRA=...] [NS=prefix] bash scripts/screen_waveB_2026-12-11.sh > output/screen_waveB_1211.log 2>&1
export PY=${PY:-python}
BASE="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.10 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4 ${BASE_EXTRA:-}"
NS=${NS:-b}
ERR=output/screen_waveB_1211.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$BASE $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
run ${NS}_noreset "1000 2000" "--opacity_reset_interval 0"
run ${NS}_grad1 "1000 2000" "--densify_grad_threshold 0.0001"
run ${NS}_from200 "1000 2000" "--densify_from 200"
run ${NS}_gap0 "1000 2000" "--relocate_gap 0"
run ${NS}_scale2 "1000 2000" "--scaling_lr 0.01"
run ${NS}_codesh4 "1000 2000" "--code_sh --sh_dec_lr 1e-4"
echo "WAVE B DONE ($(date +%H:%M))"
