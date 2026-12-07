#!/bin/bash
# 2026-12-07 (afternoon): second seed for the comparison of code8 + position lr x4 (output/full/code8_xyz4) with
# capped 3DGS, which with seed 0 gave +0.18 dB mean at equal primitive count (9 / 12 PSNR wins, 12 / 12 LPIPS).
# Differences of 0.2-0.6 dB need a second seed before they count.
#   1. capped 3DGS, seed 1 (KERBL_SEED=1, scripts/kerbl_capped.py), 1K-8K -> output/kerbl_<scene>_melissa_<N>k_s1
#   2. ours, code8 + --xyz_lr_scale 4, seed 1, 1K-8K -> output/full/code8_xyz4/<scene>_<N>k_s1
#   then the rest of scripts/full_queue_xyz_2026-12-07.sh (combo_profile_xyz4; finished runs skipped)
# Table: python scripts/compare_3dgs.py --seeds 0 1
#   PY=/path/to/python bash scripts/full_queue_seed1_2026-12-07.sh > output/full_queue_seed1_1207.log 2>&1
export PY=${PY:-python} KERBL=${KERBL:-../kerbl-paper-414b553} EXT=${EXT:-../ext}
SCENES="lego chair ficus"
ERR=output/full_queue_seed1_1207.err
for s in $SCENES; do
    echo "== 3DGS seed 1 $s ($(date +%H:%M))"
    SCENE=$s TAG=_s1 KERBL_SEED=1 bash scripts/run_kerbl_local.sh 1k 2k 4k 8k >> "output/kerbl_${s}_runs.log" 2>> $ERR || echo "FAILED 3DGS seed 1 $s"
done
COMBO="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500"
for b in 1000 2000 4000 8000; do
    for s in $SCENES; do
        out="output/full/code8_xyz4/${s}_$((b / 1000))k_s1"
        for try in 1 2; do
            echo "== code8_xyz4 seed 1 $s $b try $try -> $out ($(date +%H:%M))"
            "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
                --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims "$b" \
                --max_prims "$b" --color_uv --seed 1 --resume $COMBO --profile --code_dim 8 --xyz_lr_scale 4 \
                -m "$out" > /dev/null 2>> $ERR && break
            echo "FAILED code8_xyz4 seed 1 $s $b try $try"
        done
    done
done
echo "SEED1 DONE"
bash scripts/full_queue_xyz_2026-12-07.sh
