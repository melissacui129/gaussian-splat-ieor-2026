#!/bin/bash
# 2026-12-14 (10:40 re-plan of full_queue_8scenes_2026-12-14.sh): the new scenes run ~20-40% slower than Lego, so
# the original order would leave Ship with only its low budgets. New order: 1K-8K (3DGS then ours) for the
# remaining scenes first, then the 16K pairs scene by scene while time allows. Same frozen model and protocol.
# Finished runs are skipped. No run starts unless its estimated duration (x1.2) ends before DEADLINE.
export PY=${PY:-python} KERBL=${KERBL:-../kerbl-paper-414b553} EXT=${EXT:-../ext}
FROZEN=${FROZEN:-.}   # checkout of the frozen model (main @ 61224ca)
REPO=$(pwd)
DEADLINE=$(date -d "today 14:45" +%s)
NAME=code8_xyz4_cos20
ERR=output/full_8scenes_1214.err
NETS="--hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
RULE="--relocate_frac 0.20 --relocate_decay cosine"
est_ours() { case $1 in 1) echo 6;; 2) echo 9;; 4) echo 9;; 8) echo 12;; 16) echo 24;; esac; }
fits() { [ $(( $(date +%s) + $1 * 60 * 12 / 10 )) -le $DEADLINE ]; }
run_3dgs() {
    local s=$1 b=$2
    [ -f "output/kerbl_${s}_melissa_${b}k/stats.json" ] && return
    fits 5 || { echo "SKIP (deadline) 3DGS $s ${b}k s0"; return; }
    echo "== 3DGS $s ${b}k seed 0 ($(date +%H:%M))"
    SCENE=$s bash scripts/run_kerbl_local.sh ${b}k >> "output/kerbl_${s}_runs.log" 2>> $ERR || echo "FAILED 3DGS $s ${b}k s0"
}
run_ours() {
    local s=$1 b=$2 n=$(( $2 * 1000 ))
    local out="$REPO/output/full/$NAME/${s}_${b}k_s0"
    [ -f "$out/metrics.json" ] && return
    fits $(est_ours $b) || { echo "SKIP (deadline) ours $s ${b}k s0"; return; }
    for try in 1 2; do
        echo "== ours $s ${b}k seed 0 try $try ($(date +%H:%M))"
        "$PY" -W ignore "$FROZEN/train_factorized.py" -s "$REPO/data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
            --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims $n \
            --max_prims $n --color_uv --seed 0 --resume $NETS $RULE -m "$out" > /dev/null 2>> $ERR && return
    done
    echo "FAILED ours $s ${b}k s0"
}
echo "v2 start $(date +%H:%M), frozen code $(git -C $FROZEN rev-parse --short HEAD)"
for s in materials mic ship; do
    for b in 1 2 4 8; do run_3dgs $s $b; done
    for b in 1 2 4 8; do run_ours $s $b; done
done
for s in hotdog materials mic ship; do run_3dgs $s 16; run_ours $s 16; done
echo "ALL DONE $(date +%H:%M)"
