#!/bin/bash
# 2026-12-14: frozen model (main @ 61224ca, run from a separate checkout of main, FROZEN) on the 5 NeRF-synthetic scenes it was
# never tuned on (drums, hotdog, materials, mic, ship), against capped 3DGS (scripts/run_kerbl_local.sh), 7K protocol.
#   Phase 1: seed 0 at 1K/2K/4K/8K/16K, scene by scene (3DGS then ours).
#   Phase 2: seed 1 at 1K/2K/4K, scene by scene, while time allows.
# No run starts unless its estimated duration (x1.3) ends before DEADLINE (laptop must be free at 15:00).
# Run from this repo's root:  bash scripts/full_queue_8scenes_2026-12-14.sh > output/full_8scenes_1214.log 2>&1
export PY=${PY:-python} KERBL=${KERBL:-../kerbl-paper-414b553} EXT=${EXT:-../ext}
FROZEN=${FROZEN:-.}   # checkout of the frozen model (main @ 61224ca)
REPO=$(pwd)
DEADLINE=$(date -d "today 14:45" +%s)
NAME=code8_xyz4_cos20
ERR=output/full_8scenes_1214.err
SCENES=${SCENES:-"drums hotdog materials mic ship"}
NETS="--hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
RULE="--relocate_frac 0.20 --relocate_decay cosine"
est_ours() { case $1 in 1) echo 6;; 2) echo 7;; 4) echo 7;; 8) echo 9;; 16) echo 15;; *) echo 10;; esac; }
fits() { [ $(( $(date +%s) + $1 * 60 * 13 / 10 )) -le $DEADLINE ]; }
run_3dgs() {  # scene budgetK seed
    local s=$1 b=$2 seed=$3
    fits 3 || { echo "SKIP (deadline) 3DGS $s ${b}k s$seed"; return; }
    echo "== 3DGS $s ${b}k seed $seed ($(date +%H:%M))"
    if [ $seed = 0 ]; then
        SCENE=$s bash scripts/run_kerbl_local.sh ${b}k >> "output/kerbl_${s}_runs.log" 2>> $ERR || echo "FAILED 3DGS $s ${b}k s$seed"
    else
        SCENE=$s TAG=_s1 KERBL_SEED=1 bash scripts/run_kerbl_local.sh ${b}k >> "output/kerbl_${s}_runs.log" 2>> $ERR || echo "FAILED 3DGS $s ${b}k s$seed"
    fi
}
run_ours() {  # scene budgetK seed
    local s=$1 b=$2 seed=$3 n=$(( $2 * 1000 ))
    local out="$REPO/output/full/$NAME/${s}_${b}k_s$seed"
    [ -f "$out/metrics.json" ] && { echo "== ours $s ${b}k s$seed done already"; return; }
    fits $(est_ours $b) || { echo "SKIP (deadline) ours $s ${b}k s$seed"; return; }
    for try in 1 2; do
        echo "== ours $s ${b}k seed $seed try $try ($(date +%H:%M))"
        "$PY" -W ignore "$FROZEN/train_factorized.py" -s "$REPO/data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
            --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims $n \
            --max_prims $n --color_uv --seed $seed --resume $NETS $RULE -m "$out" > /dev/null 2>> $ERR && return
    done
    echo "FAILED ours $s ${b}k s$seed"
}
echo "start $(date +%H:%M), frozen code $(git -C $FROZEN rev-parse --short HEAD)"
for s in $SCENES; do
    for b in 1 2 4 8 16; do run_3dgs $s $b 0; done
    for b in 1 2 4 8 16; do run_ours $s $b 0; done
done
for s in $SCENES; do
    for b in 1 2 4; do run_3dgs $s $b 1; done
    for b in 1 2 4; do run_ours $s $b 1; done
done
echo "ALL DONE $(date +%H:%M)"
