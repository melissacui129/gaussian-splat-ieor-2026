#!/bin/bash
# One-time setup on Insomnia: conda env, CUDA compiler, Kerbl's CUDA extensions, Blender data.
# Safe to re-run: every step skips work that is already done.
# Submit from the repo root:  sbatch hpc/setup_env.sbatch
#
# 2026-11-28: the first version failed because GPU nodes have no nvcc even after `module load cuda`.
# Fix: install the CUDA 12.1 compiler + headers into the env (matches PyTorch's cu121 build).
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --job-name=gs-setup
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=0-01:30
#SBATCH --output=hpc/logs/%x-%j.out
set -euo pipefail
source hpc/env.sh
module load anaconda/2023.09
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if [ ! -x "$ENV/bin/python" ]; then
  conda create -y -p "$ENV" --override-channels -c conda-forge python=3.10 pip
fi
if [ ! -x "$ENV/bin/nvcc" ]; then
  conda install -y -p "$ENV" --override-channels -c nvidia/label/cuda-12.1.1 \
      cuda-nvcc cuda-cudart cuda-cudart-dev cuda-cccl
fi
nvcc --version | tail -1

PY=$ENV/bin/python
$PY -c "import torch" 2>/dev/null || \
  $PY -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install -q plyfile tqdm opencv-python-headless joblib "numpy<2" huggingface_hub pandas matplotlib "Pillow==10.4.0"   # Kerbl's Blender loader breaks on Pillow >= 11

# A6000 = 8.6, L40/L40S = 8.9, H100 = 9.0
export TORCH_CUDA_ARCH_LIST="8.6;8.9;9.0"
export MAX_JOBS=8
for ext in simple-knn diff-gaussian-rasterization fused-ssim; do
  $PY -m pip install --no-build-isolation --no-deps "./submodules/$ext"
done

$PY - <<'EOF'
import torch
from simple_knn._C import distCUDA2
from diff_gaussian_rasterization import GaussianRasterizer  # noqa: F401
from fused_ssim import fused_ssim  # noqa: F401
p = torch.rand(1024, 3, device="cuda")
assert distCUDA2(p).shape == (1024,)
print("torch", torch.__version__, "cuda", torch.version.cuda, "on", torch.cuda.get_device_name())
print("All CUDA extensions OK")
EOF

# Same NeRF-synthetic mirror + revision as the Colab baseline notebook
$PY - <<'EOF'
from huggingface_hub import snapshot_download
scenes = ["lego", "chair", "ficus", "mic", "drums", "hotdog", "materials", "ship"]
pats = [f"{s}/{x}" for s in scenes for x in ("transforms_*.json", "train/*.png", "test/*.png")]
snapshot_download("rishitdagli/nerf-gs-datasets", repo_type="dataset",
                  revision="ba2938ee53ed123b179e1fc1b1adad58ae83c97e",
                  allow_patterns=pats, local_dir="data/nerf_synthetic")
EOF
for s in lego chair ficus; do
  echo "$s: train $(ls data/nerf_synthetic/$s/train | wc -l), test $(ls data/nerf_synthetic/$s/test | grep -cE '^r_[0-9]+\.png$')"
done
$PY -m pip cache purge >/dev/null 2>&1 || true   # group storage is nearly full
echo SETUP DONE
