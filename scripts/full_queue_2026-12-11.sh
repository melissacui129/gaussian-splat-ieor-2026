#!/bin/bash
# 2026-12-11 (morning): full 7K runs of the overnight screen winner, for the comparison with capped 3DGS
# (scripts/compare_3dgs.py; 3DGS seeds 0 and 1 exist at 1K-8K from 2026-12-07).
# Same protocol as scripts/full_queue_xyz_2026-12-07.sh (400x400, 7,000 iterations, random start, colour head, CUDA).
#   1. code8 + position lr x4 + relocation $RELOC (screens: scripts/screen_wave1/2_2026-12-11.sh), seed 0, 1K-8K
#   2. the same with view-dependent colour decoded from the code (--code_sh, 25 instead of 69 numbers per primitive),
#      seed 0, 1K-8K: the equal-memory comparison
#   3. step 1 with seed 1
# A run that dies is retried once; stderr -> output/full_queue_1211.err
#   PY=/path/to/python RELOC=0.10 SHLR=1e-4 bash scripts/full_queue_2026-12-11.sh > output/full_queue_1211.log 2>&1
export PY=${PY:-python}
RELOC=${RELOC:-0.10}
SHLR=${SHLR:-1e-4}
SCENES="lego chair ficus"
ERR=output/full_queue_1211.err
full() {   # name seed budgets extra
    local name=$1 seed=$2 budgets=$3 extra=$4
    for b in $budgets; do
        for s in $SCENES; do
            local out="output/full/$name/${s}_$((b / 1000))k_s$seed"
            for try in 1 2; do
                echo "== $name $s $b seed $seed try $try -> $out ($(date +%H:%M))"
                "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
                    --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims "$b" \
                    --max_prims "$b" --color_uv --seed "$seed" --resume $extra -m "$out" > /dev/null 2>> $ERR && break
                echo "FAILED $name $s $b try $try"
            done
        done
    done
}
BEST="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac $RELOC --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
TAG=r$(awk "BEGIN{print int($RELOC * 100)}")
full code8_xyz4_$TAG 0 "1000 2000 4000 8000" "$BEST"
full code8_xyz4_${TAG}_codesh 0 "1000 2000 4000 8000" "$BEST --code_sh --sh_dec_lr $SHLR"
full code8_xyz4_$TAG 1 "1000 2000 4000 8000" "$BEST"
echo "QUEUE DONE ($(date +%H:%M))"
