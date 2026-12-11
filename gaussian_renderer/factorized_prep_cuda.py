"""
CUDA version of factorized_tiles.prepare_fast() (inference only, added 2026-12-11; kernels in
gaussian_renderer/cuda/factorized_prep.cu). Uses the view-independent tensors of factorized_tiles.prepare_static()
and does the per-view work in two kernels plus one key sort, as the 3DGS rasterizer does, instead of ~60 small
PyTorch operations. Same rules as prepare_fast(): the tile lists can differ from it only where a box corner
projects within float rounding of a tile border, which cannot change a pixel (the exact ray-box test decides),
and the centre depths used for the order are computed as in prepare() so that near-ties break the same way.
scripts/bench_render.py --check compares tile lists and rendered images on every test view.

    static = prepare_static(model)                       # once per trained model
    prep = prepare_cuda(static, cam)                     # per view; render_tiles_cuda(*prep, cam, bg, ...)
"""
import math
import os
import sys

import torch

from gaussian_renderer.factorized_splat import TILE

_EXT = []
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda", "factorized_prep.cu")
_DECL = """
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> prep_pre(torch::Tensor mu, torch::Tensor off, torch::Tensor feats, int64_t deg,
                               std::vector<double> cam_v, int64_t W, int64_t H, int64_t ntx, int64_t nty,
                               double nearz);
std::vector<torch::Tensor> prep_dup(torch::Tensor rect, torch::Tensor cnt, torch::Tensor incl, torch::Tensor rank,
                               int64_t total, int64_t ntx);
"""


def _ext():
    if not _EXT:
        from torch.utils.cpp_extension import load_inline
        from gaussian_renderer.factorized_tiles_cuda import _windows_env
        if sys.platform == "win32":
            _windows_env()
        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        flags = ["-O3"]
        if sys.platform == "win32":
            flags += ["-allow-unsupported-compiler", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]
        with open(_SRC) as f:
            src = f.read()
        _EXT.append(load_inline("factorized_prep_cuda", cpp_sources=_DECL, cuda_sources=src, functions=["prep_pre", "prep_dup"],
                                extra_cuda_cflags=flags, extra_cflags=["/O2" if sys.platform == "win32" else "-O3"],
                                verbose=False))
    return _EXT[0]


@torch.no_grad()
def prepare_cuda(static, cam, near=0.01):
    ext = _ext()
    mu = static["mu"].contiguous()
    N = mu.shape[0]
    ntx, nty = math.ceil(cam.W / TILE), math.ceil(cam.H / TILE)
    cams = static.setdefault("_cam_v", {})       # camera as host floats (a viewer has them on the CPU anyway)
    if id(cam) not in cams:
        cams[id(cam)] = cam.R.reshape(-1).tolist() + cam.T.tolist() + cam.center.tolist() + [cam.fx, cam.fy]
    cam_v = cams[id(cam)]
    color, radii, rect, cnt, depth = ext.prep_pre(mu, static["_corner_off"].contiguous(), static["_feats"],
                                             static["_sh_degree"], cam_v, cam.W, cam.H, ntx, nty, near)
    incl = torch.cumsum(cnt, 0)                                        # int64
    total = int(incl[-1]) if N else 0
    rank = torch.empty(N, dtype=torch.int64, device=mu.device)
    # sort depth as prepare() computes it (cuBLAS), so near-ties of two centres break the same way
    depth = (mu @ cam.R + cam.T)[:, 2]
    rank[torch.argsort(depth, stable=True)] = torch.arange(N, device=mu.device)
    keys, vals = ext.prep_dup(rect, cnt, incl, rank, total, ntx)
    skeys, idx = torch.sort(keys)
    tile_prims = vals[idx].contiguous()
    counts = torch.bincount(skeys // N, minlength=ntx * nty)
    ranges = torch.zeros(ntx * nty + 1, dtype=torch.int64, device=mu.device)
    ranges[1:] = torch.cumsum(counts, 0)
    prim = {k: v for k, v in static.items() if not k.startswith("_")}
    prim["color"], prim["radii"] = color, radii
    return prim, tile_prims, ranges, (ntx, nty)
