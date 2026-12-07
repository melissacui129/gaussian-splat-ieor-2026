#!/bin/bash
# 2026-12-07 overnight queue: full 7K runs at budgets 1K-8K on Lego, Chair, Ficus, all on the laptop, one
# training at a time. Tests the project goal at small budgets, where we had no 3DGS numbers.
#   1. 3DGS (paper-era 414b553) capped at 1K, 2K, 4K, 8K, 32K and uncapped (scripts/run_kerbl_local.sh)
#   2. ours, 400x400, 7,000 iterations, random start with budget-many points, colour head, CUDA backend:
#        combo_profile  --hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500 --profile
#        (then fast screens of --code_dim 8 and 16, and full runs of code8 = combo_profile --code_dim 8)
#        combo          the same without --profile
#        baseline       the Dec 4 model (H 16, K 32, no relocation); its 8K runs are output/three_scenes/*_rand_color_8k_s0
# Finished runs are skipped and interrupted ones resume, so the script can be restarted.
#   PY=/path/to/python bash scripts/full_queue_2026-12-07.sh > output/full_queue_1207.log 2>&1
# Output: output/kerbl_<scene>_melissa_<N>k/, output/full/<variant>/<scene>_<N>k_s0/; table:
#   python scripts/fast_table.py --root output/full --base baseline
export PY=${PY:-python}
SCENES="lego chair ficus"
full() {   # name budgets extra
    local name=$1 budgets=$2 extra=$3
    for b in $budgets; do
        for s in $SCENES; do
            local out="output/full/$name/${s}_$((b / 1000))k_s0"
            echo "== $name $s $b -> $out ($(date +%H:%M))"
            "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$s" -w -r 2 --iterations 7000 \
                --renderer tiles --backend cuda --densify_until 2.143 --init random --init_prims "$b" \
                --max_prims "$b" --color_uv --seed 0 --resume $extra -m "$out" > /dev/null || echo "FAILED $name $s $b"
        done
    done
}
mkdir -p output/full
for s in $SCENES; do
    echo "== 3DGS $s ($(date +%H:%M))"
    SCENE=$s bash scripts/run_kerbl_local.sh 1k 2k 4k 8k 32k full >> "output/kerbl_${s}_runs.log" 2>&1 || echo "FAILED 3DGS $s"
done
COMBO="--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500"
full combo_profile "1000 2000 4000 8000" "$COMBO --profile"
# Shared linear decoder (--code_dim C, 68 parameters per primitive at C = 8): screened with the fast
# protocol first (output/fast/code<C>/), against output/fast/combo_profile; moved ahead of the rest at 04:10
for C in 8 16; do
    echo "== fast screen code$C ($(date +%H:%M))"
    NAME=code$C EXTRA="$COMBO --profile --code_dim $C" bash scripts/run_fast.sh > /dev/null 2>&1 || echo "FAILED code$C"
done
# code8 was within noise of combo_profile in the screen (-0.13 dB mean) at 68 instead of 268 parameters per
# primitive: full 7K runs for the equal-parameter comparison with 3DGS (moved ahead of combo at 07:45)
full code8 "1000 2000 4000 8000" "$COMBO --profile --code_dim 8"
full combo "1000 2000 4000 8000" "$COMBO"
full baseline "1000 2000 4000" ""
echo "QUEUE DONE"
