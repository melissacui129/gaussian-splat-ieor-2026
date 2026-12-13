#!/bin/bash
# 2026-12-11 overnight, wave 1: screen changes on top of the current best model (code8 + position lr x4,
# output/fast/s_xyz4) at small budgets, fast protocol (scripts/run_fast.sh), Lego / Chair / Ficus x 1K / 2K, seed 0.
#   allocation:  relocate 5% / 10% of the primitives per densification step instead of 2%
#   capacity:    bigger networks through the shared decoder (H = 16, d_qk = 16, K = 32; same stored numbers per primitive)
#                16 samples per segment instead of 8
#   rates:       per-primitive codes x4, profile exponent x4
#   size:        view-dependent colour decoded from the code (--code_sh: 68 -> 23 stored numbers per primitive),
#                at two decoder rates; SH degree 1 instead of 3 (68 -> 32)
#   PY=/path/to/python bash scripts/screen_wave1_2026-12-11.sh > output/screen_wave1_1211.log 2>&1
export PY=${PY:-python}
BASE="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
ERR=output/screen_wave1_1211.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$BASE $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
run w_reloc10 "1000 2000" "--relocate_frac 0.10"
run w_codesh "1000 2000" "--code_sh"
run w_nets16 "1000 2000" "--hidden 16 --d_qk 16 --z_bins 32"
run w_reloc5 "1000 2000" "--relocate_frac 0.05"
run w_codelr4 "1000 2000" "--code_lr 0.02"
run w_prof4 "1000 2000" "--profile_lr 0.04"
run w_codesh4 "1000 2000" "--code_sh --sh_dec_lr 1e-4"
run w_sh1 "1000 2000" "--sh_degree 1"
run w_s16 "1000 2000" "--samples 16"
echo "WAVE 1 DONE ($(date +%H:%M))"
