#!/bin/bash
# 2026-12-07: position learning-rate sweep at small budgets (follows scripts/screen_small_budget_2026-12-07.sh and
# scripts/screen_followup_2026-12-07.sh, where --xyz_lr_scale 2 gave +0.64 dB and 4 gave +1.41 dB over code8 at
# 1K / 2K, better in all 6 pairs). Found meanwhile: our position rate decays over the run (max_steps = iterations),
# 3DGS's over 30,000 steps whatever the run length, so over 7K iterations our mean position rate was 2.85x lower
# than 3DGS's. --xyz_lr_max_steps 30000 reproduces the 3DGS schedule.
#   1. ours (fast protocol, 1K / 2K): scale 8, 16; 3DGS schedule at scale 1 and 4
#   2. fairness: capped 3DGS (full 7K protocol, as all our 3DGS runs) at 1K / 2K with its position rate x4, x8
#   PY=/path/to/python KERBL=../kerbl-paper-414b553 EXT=../ext bash scripts/screen_xyz_lr_2026-12-07.sh
export PY=${PY:-python} KERBL=${KERBL:-../kerbl-paper-414b553} EXT=${EXT:-../ext}
BASE="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500 --profile --code_dim 8"
ERR=output/screen_xyz_1207.err
run() {   # name budgets extra
    for try in 1 2; do
        echo "== screen $1 [$2] try $try ($(date +%H:%M))"
        NAME=$1 BUDGETS="$2" EXTRA="$BASE $3" bash scripts/run_fast.sh > /dev/null 2>> $ERR && return
        echo "FAILED $1 try $try"
    done
}
run s_xyz8 "1000 2000" "--xyz_lr_scale 8"
run s_xyz16 "1000 2000" "--xyz_lr_scale 16"
run s_xyz1_30k "1000 2000" "--xyz_lr_max_steps 30000"
run s_xyz4_30k "1000 2000" "--xyz_lr_scale 4 --xyz_lr_max_steps 30000"
for M in 4 8; do
    for S in lego chair ficus; do
        echo "== 3DGS position lr x$M $S ($(date +%H:%M))"
        SCENE=$S TAG=_xyz$M KERBL_ARGS="--position_lr_init $(awk "BEGIN{print 1.6e-4 * $M}") --position_lr_final $(awk "BEGIN{print 1.6e-6 * $M}")" \
            bash scripts/run_kerbl_local.sh 1k 2k > /dev/null 2>> $ERR || echo "FAILED 3DGS x$M $S"
    done
done
echo "XYZ SCREEN DONE"
