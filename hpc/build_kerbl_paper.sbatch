#!/bin/bash
# Build the paper-era Kerbl 3DGS extensions (graphdeco-inria/gaussian-splatting @ 414b553, the version the
# 3DGS paper reports and the Colab baseline used) into their own folder, so they don't clash with the newer
# extensions in the env that v2 and hpc/kerbl.sbatch use.
#
# Prerequisite (login node, once):
#   git clone https://github.com/graphdeco-inria/gaussian-splatting.git $WORK/kerbl-paper-414b553
#   cd $WORK/kerbl-paper-414b553 && git checkout --detach 414b553 && git submodule update --init --recursive -- submodules
# Submit from the repo root:  sbatch hpc/build_kerbl_paper.sbatch
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --job-name=build-kerbl-paper
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=0-00:45
#SBATCH --output=hpc/logs/%x-%j.out
set -euo pipefail
source hpc/env.sh
P=$WORK/kerbl-paper-414b553
EXT=$WORK/ext/kerbl-paper-414b553
test "$(git -C "$P" rev-parse --short=7 HEAD)" = "414b553"

export TORCH_CUDA_ARCH_LIST="8.6;8.9;9.0"   # A6000, L40/L40S, H100
export MAX_JOBS=8
export NVCC_PREPEND_FLAGS="--pre-include=cfloat --pre-include=cstdint"   # old sources miss these headers
rm -rf "$EXT"
python -m pip install --no-build-isolation --no-deps --target "$EXT" \
    "$P/submodules/simple-knn" "$P/submodules/diff-gaussian-rasterization"

PYTHONPATH="$EXT" python - <<EOF
import torch, diff_gaussian_rasterization, simple_knn
from simple_knn._C import distCUDA2
assert diff_gaussian_rasterization.__file__.startswith("$EXT"), diff_gaussian_rasterization.__file__
assert distCUDA2(torch.rand(1024, 3, device="cuda")).shape == (1024,)
print("paper-era extensions OK from", "$EXT", "on", torch.cuda.get_device_name())
EOF
echo BUILD DONE
