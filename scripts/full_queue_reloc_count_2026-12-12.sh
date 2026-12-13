#!/bin/bash
# 2026-12-12 (night): does relocation need to scale with the budget? Full 7K runs of code8_xyz4 with 10% relocation
# (scripts/full_queue_2026-12-11.sh) beat capped 3DGS clearly at 1K-2K but fell behind the 2%-relocation model
# (code8_xyz4) at 8K (Chair 8K -1.0 dB, Ficus 8K -0.5). Hypothesis: what matters is the NUMBER of primitives moved
# per densification step (~100-200), not the fraction. Test: keep ~200 per step at the larger budgets,
#   4K -> 5%, 8K -> 2.5%   (1K / 2K at 10% = 100 / 200 per step already exist)
# Seeds 0 and 1, same protocol as the full queue. Output: output/full/code8_xyz4_rcount/<scene>_<N>k_s<seed>
#   PY=/path/to/python bash scripts/full_queue_reloc_count_2026-12-12.sh > output/full_queue_rcount_1212.log 2>&1
export PY=${PY:-python}
SCENES="lego chair ficus"
ERR=output/full_queue_rcount_1212.err
NETS="--hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4"
for seed in 0 1; do
    for bf in 4000:0.05 8000:0.025; do
        b=${bf%%:*} f=${bf#*:}
        for s in $SCENES; do
            out="output/full/code8_xyz4_rcount/${s}_$((b / 1000))k_s$seed"
            for try in 1 2; do
                echo "== rcount $s $b reloc $f seed $seed try $try -> $out ($(date +%H:%M))"
                "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
                    --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims "$b" \
                    --max_prims "$b" --color_uv --seed "$seed" --resume $NETS --relocate_frac "$f" -m "$out" \
                    > /dev/null 2>> $ERR && break
                echo "FAILED rcount $s $b try $try"
            done
        done
    done
done
echo "RCOUNT QUEUE DONE ($(date +%H:%M))"
