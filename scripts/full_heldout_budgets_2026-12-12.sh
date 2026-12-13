#!/bin/bash
# 2026-12-12 (night): check the relocation rule at primitive budgets it was NOT tuned on (3K, 6K, 16K; the rule was
# chosen from 1K / 2K / 4K / 8K runs). No other NeRF-synthetic scene is on the laptop, so held-out budgets stand in for
# a held-out scene. Full 7K protocol, seeds 0 and 1, for capped 3DGS (scripts/kerbl_capped.py) and for ours.
#   PY=... NAME=<output/full/ name> RULE="<relocation flags>" KERBL=../kerbl-paper-414b553 EXT=../ext \
#       bash scripts/full_heldout_budgets_2026-12-12.sh > output/full_heldout_1212.log 2>&1
export PY=${PY:-python} KERBL=${KERBL:-../kerbl-paper-414b553} EXT=${EXT:-../ext}
NAME=${NAME:?} RULE=${RULE:?}
BUDGETS=${BUDGETS:-3000 6000 16000}
SCENES="lego chair ficus"
ERR=output/full_heldout_1212.err
NETS="--hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
KB=$(for b in $BUDGETS; do printf "%sk " $((b / 1000)); done)
for seed in 0 1; do
    for s in $SCENES; do
        echo "== 3DGS $s [$KB] seed $seed ($(date +%H:%M))"
        if [ $seed = 0 ]; then
            SCENE=$s bash scripts/run_kerbl_local.sh $KB >> "output/kerbl_${s}_runs.log" 2>> $ERR || echo "FAILED 3DGS $s s$seed"
        else
            SCENE=$s TAG=_s1 KERBL_SEED=1 bash scripts/run_kerbl_local.sh $KB >> "output/kerbl_${s}_runs.log" 2>> $ERR || echo "FAILED 3DGS $s s$seed"
        fi
    done
    for b in $BUDGETS; do
        for s in $SCENES; do
            out="output/full/$NAME/${s}_$((b / 1000))k_s$seed"
            for try in 1 2; do
                echo "== ours $NAME $s $b seed $seed try $try ($(date +%H:%M))"
                "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
                    --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims "$b" \
                    --max_prims "$b" --color_uv --seed "$seed" --resume $NETS $RULE -m "$out" > /dev/null 2>> $ERR && break
                echo "FAILED ours $s $b try $try"
            done
        done
    done
done
echo "HELDOUT DONE ($(date +%H:%M))"
