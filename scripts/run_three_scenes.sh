#!/bin/bash
# Three Blender scenes (Lego, Chair, Ficus) at Melissa's 3DGS settings (400x400, 7,000 iterations, white
# background, all 200 test views), everything on one laptop:
#   3DGS (paper-era, 414b553): uncapped, capped at 8K and at 32K Gaussians   (scripts/run_kerbl_local.sh)
#   ours, at 8K and 32K primitives, three variants:
#     carve       2K space-carved start, grows to the budget (the Dec 4 runs)
#     rand        equal start: budget-many random points in [-1.3, 1.3]^3, as capped 3DGS
#     rand_color  equal start + colour head (colour varies across each primitive, --color_uv)
# Order = importance, so a partial run is still useful. Every run is skipped if finished and resumes
# from its checkpoint if interrupted: just run the script again.
#   PY=/path/to/python [SCENES="lego chair ficus"] [SEEDS="0"] [BUDGETS="8000 32000"] [BACKEND=triton] bash scripts/run_three_scenes.sh
# BACKEND: tile-renderer kernels, cuda (default, hand-written; used for all runs since 2026-12-05) or triton
# BUDGETS applies to our runs; the 3DGS baselines always include 8K and 32K (a few minutes each).
# VARIANTS selects our variants; SKIP_KERBL=1 skips the 3DGS part (on Insomnia 3DGS runs as separate jobs,
# hpc/kerbl_paper.sbatch; this script's 3DGS part is for the Windows laptop). Insomnia: hpc/three_scenes.sbatch
set -eo pipefail
PY=${PY:-python}
SCENES=${SCENES:-lego chair ficus}
SEEDS=${SEEDS:-0}
BUDGETS=${BUDGETS:-8000 32000}
VARIANTS=${VARIANTS:-rand_color rand carve}
BACKEND=${BACKEND:-cuda}
export PY

ours() {   # scene variant budget seed
    local scene=$1 variant=$2 budget=$3 seed=$4 extra
    case $variant in
        carve)      extra="--init carve --init_prims 2000" ;;
        rand)       extra="--init random --init_prims $budget" ;;
        rand_color) extra="--init random --init_prims $budget --color_uv" ;;
    esac
    local out="output/three_scenes/${scene}_${variant}_$((budget / 1000))k_s${seed}"
    echo "== ours $scene $variant $budget seed $seed -> $out"
    "$PY" -W ignore train_factorized.py -s "data/nerf_synthetic/$scene" -w -r 2 --iterations 7000 \
        --renderer tiles --backend "$BACKEND" --densify_until 2.143 --max_prims "$budget" --seed "$seed" \
        --resume $extra -m "$out" > /dev/null
}

# 1. 3DGS baselines (fast)
if [ -z "${SKIP_KERBL:-}" ]; then
    for s in $SCENES; do SCENE=$s bash scripts/run_kerbl_local.sh full 8k 32k > "output/kerbl_${s}_runs.log" 2>&1; done
fi
mkdir -p output/three_scenes
# 2. ours: equal start + colour head, 3. equal start, 4. the Dec 4 configuration
for seed in $SEEDS; do
    for variant in $VARIANTS; do
        for s in $SCENES; do
            for budget in $BUDGETS; do ours "$s" "$variant" "$budget" "$seed"; done
        done
    done
done
echo "ALL DONE"
