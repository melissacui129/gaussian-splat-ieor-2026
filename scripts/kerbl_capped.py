"""
Run the paper-era 3DGS training script (graphdeco-inria/gaussian-splatting @ 414b553) with a primitive
budget, without editing its code: the fair "same number of primitives" baseline for our method.

Run from the 3DGS checkout, with the same arguments as its train.py:
    KERBL_MAX_GAUSSIANS=8000 python /path/to/scripts/kerbl_capped.py -s <scene> -m <out> --eval -w ...

Two changes, both applied in memory (monkeypatching the GaussianModel class):
  1. Growth budget. 3DGS densifies every Gaussian whose average screen-space gradient is >= 0.0002.
     If more qualify than the budget has room for, the threshold is raised to the gradient of the
     `room`-th strongest candidate, so only the strongest ones are cloned/split (each adds exactly one
     Gaussian: a clone adds a copy, a split replaces 1 by 2). Same rule as our model
     (LocalFactorizedModel.densify_and_prune). Pruning is unchanged.
  2. Initialisation. The 100K random Blender points are subsampled to KERBL_INIT_POINTS
     (default: the budget), so the budget also holds at the start, as in our runs.
  3. Seed (optional). 3DGS always seeds Python/NumPy/PyTorch with 0 (utils.general_utils.safe_state);
     KERBL_SEED=<n> reseeds them with n right after, so repeated runs are independent seeds, as ours.
Everything else (losses, learning rates, schedule, opacity reset, rasterizer) is the unmodified 3DGS code.
"""
import os
import runpy
import sys

import numpy as np
import torch

CAP = int(os.environ["KERBL_MAX_GAUSSIANS"])
INIT = int(os.environ.get("KERBL_INIT_POINTS", CAP))
sys.path.insert(0, os.getcwd())                      # the 3DGS checkout

from scene.gaussian_model import GaussianModel      # noqa: E402
from utils.graphics_utils import BasicPointCloud     # noqa: E402

_orig_densify_and_prune = GaussianModel.densify_and_prune
_orig_create_from_pcd = GaussianModel.create_from_pcd


def densify_and_prune_capped(self, max_grad, min_opacity, extent, max_screen_size):
    grads = (self.xyz_gradient_accum / self.denom).squeeze(-1)
    grads[grads.isnan()] = 0.0
    room = CAP - self.get_xyz.shape[0]
    if room <= 0:
        max_grad = float("inf")                                       # budget full: no growth
    elif int((grads >= max_grad).sum()) > room:
        max_grad = max(max_grad, torch.topk(grads, room).values[-1].item())
    return _orig_densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size)


def create_from_pcd_subsampled(self, pcd, spatial_lr_scale):
    n = len(pcd.points)
    if n > INIT:
        idx = np.random.permutation(n)[:INIT]
        pcd = BasicPointCloud(points=pcd.points[idx], colors=pcd.colors[idx], normals=pcd.normals[idx])
        print(f"[kerbl_capped] init: {INIT} of {n} points")
    return _orig_create_from_pcd(self, pcd, spatial_lr_scale)


import utils.general_utils as _gu                   # noqa: E402
SEED = os.environ.get("KERBL_SEED")
if SEED is not None:
    _orig_safe_state = _gu.safe_state

    def safe_state_seeded(silent):
        _orig_safe_state(silent)
        import random
        random.seed(int(SEED))
        np.random.seed(int(SEED))
        torch.manual_seed(int(SEED))

    _gu.safe_state = safe_state_seeded              # train.py imports it by name when run below

GaussianModel.densify_and_prune = densify_and_prune_capped
GaussianModel.create_from_pcd = create_from_pcd_subsampled
print(f"[kerbl_capped] primitive budget {CAP}, init points {INIT}, seed {SEED if SEED is not None else 0}")

sys.argv = ["train.py"] + sys.argv[1:]
runpy.run_path("train.py", run_name="__main__")
