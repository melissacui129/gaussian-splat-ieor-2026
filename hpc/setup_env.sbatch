#!/bin/bash
# One-time setup on Insomnia: conda env + CUDA extensions + Blender data.
# Submit from the repo root:  sbatch hpc/setup_env.sbatch
# KNOWN ISSUE (2026-11-28): the first run failed while compiling simple-knn because nvcc is missing on the
# GPU node even after `module load cuda`. Planned fix: install conda-forge cuda-nvcc + cuda-cudart-dev into
# the env and point CUDA_HOME at the env. Not yet applied or tested.
#SBATCH --account=edu
#SBATCH --partition=short          # edu account: short partition (max 12h, preemptible)
#SBATCH --job-name=gs-setup
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=0-01:30
#SBATCH --output=hpc/logs/%x-%j.out
set -euo pipefail

WORK=/insomnia001/depts/edu/users/$USER
ENV=$WORK/envs/gs
export CONDA_PKGS_DIRS=$WORK/.conda_pkgs
export PIP_CACHE_DIR=$WORK/.pip_cache

module load anaconda/2023.09
module load cuda/12.3
nvidia-smi --query-gpu=name --format=csv,noheader

if [ ! -x "$ENV/bin/python" ]; then
  conda create -y -p "$ENV" --override-channels -c conda-forge python=3.10 pip
fi
PY=$ENV/bin/python
$PY -m pip install --upgrade pip
$PY -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install plyfile tqdm opencv-python-headless joblib "numpy<2" huggingface_hub pandas matplotlib

# A6000 = 8.6, L40/L40S = 8.9, H100 = 9.0
export TORCH_CUDA_ARCH_LIST="8.6;8.9;9.0"
for ext in simple-knn diff-gaussian-rasterization fused-ssim; do
  $PY -m pip install --no-build-isolation --no-deps "./submodules/$ext"
done

$PY - <<'EOF'
import torch
from simple_knn._C import distCUDA2
from diff_gaussian_rasterization import GaussianRasterizer
from fused_ssim import fused_ssim
p = torch.rand(1024, 3, device="cuda")
assert distCUDA2(p).shape == (1024,)
print("torch", torch.__version__, "cuda", torch.version.cuda, "on", torch.cuda.get_device_name())
print("All CUDA extensions OK")
EOF

# Same NeRF-synthetic mirror + revision as the Colab baseline notebook
$PY - <<'EOF'
from huggingface_hub import snapshot_download
scenes = ["lego", "chair", "ficus", "mic", "drums", "hotdog", "materials", "ship"]
pats = [f"{s}/{x}" for s in scenes for x in ("transforms_*.json", "train/*.png", "test/*.png", "val/*.png")]
snapshot_download("rishitdagli/nerf-gs-datasets", repo_type="dataset",
                  revision="ba2938ee53ed123b179e1fc1b1adad58ae83c97e",
                  allow_patterns=pats, local_dir="data/nerf_synthetic")
EOF
for s in lego chair ficus; do
  echo "$s: train $(ls data/nerf_synthetic/$s/train | wc -l), test $(ls data/nerf_synthetic/$s/test | wc -l)"
done
echo SETUP DONE
