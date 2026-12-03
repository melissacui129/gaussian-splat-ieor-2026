# Sourced by every Insomnia job script: puts the project's conda env on PATH and keeps
# all caches inside the group work directory (home is only 50 GB).
WORK=/insomnia001/depts/edu/users/$USER
ENV=$WORK/envs/gs
export PATH="$ENV/bin:$PATH"
export CUDA_HOME="$ENV"                      # nvcc + CUDA headers come from the env (cuda-nvcc)
export PYTHONNOUSERSITE=1                    # ignore ~/.local packages
export TORCH_HOME="$WORK/.cache/torch"       # VGG/LPIPS weights (~0.5 GB)
export HF_HOME="$WORK/.cache/huggingface"
export PIP_CACHE_DIR="$WORK/.pip_cache"
export CONDA_PKGS_DIRS="$WORK/.conda_pkgs"
export PYTHONUNBUFFERED=1
