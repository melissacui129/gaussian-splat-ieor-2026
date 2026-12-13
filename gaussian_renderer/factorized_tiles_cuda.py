"""
CUDA backend of the stage-2 tile renderer (kernels: gaussian_renderer/cuda/factorized_tiles.cu).

Same inputs, rules and result as factorized_tiles.render_tiles_triton / render_tiles_torch: prepare() and the
pair compaction (_compact_pairs) are shared, only the three kernels differ. Written in the style of the 3DGS
CUDA rasterizer (one thread per pixel, one block per 16x16 tile, primitives in shared memory) so that our
renderer and 3DGS can be timed on equal terms. See docs/kernels.md section 9.

The extension is compiled on first use with torch.utils.cpp_extension.load_inline (cached afterwards in the
torch extensions folder, about 1-2 minutes the first time). On Windows the MSVC environment (vcvars64) is
imported automatically and the CUDA toolkit matching torch's CUDA version is used.
"""
import glob
import os
import subprocess
import sys

import torch

import gaussian_renderer.factorized_tiles as ft     # blending-rule constants read at call time (tests change them)
from gaussian_renderer.factorized_tiles import PARAM_NAMES, _compact_pairs

_EXT = {}                                      # (H, K) -> extension built for that network size
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda", "factorized_tiles.cu")
_DECL = """
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> fwd(torch::Tensor ranges, torch::Tensor tprims, std::vector<torch::Tensor> params,
                               std::vector<double> cam_v, int64_t W, int64_t Hh, int64_t ntx, int64_t nty,
                               std::vector<double> bg, double jitter, double amin, double amax, double tmin,
                               int64_t S, bool color_uv, bool store);
void dtau(torch::Tensor ranges, torch::Tensor tprims, torch::Tensor gout, torch::Tensor tfin, torch::Tensor last,
          torch::Tensor abuf, torch::Tensor cbuf, torch::Tensor col, torch::Tensor gcol, std::vector<double> cam_v,
          int64_t W, int64_t Hh, int64_t ntx, int64_t nty, std::vector<double> bg, double amax, bool color_uv);
void pgrad(torch::Tensor chunk_prim, torch::Tensor chunk_start, torch::Tensor chunk_end, torch::Tensor pair_tile,
           torch::Tensor pair_pix, torch::Tensor pair_dtau, torch::Tensor pair_gc, std::vector<torch::Tensor> params,
           std::vector<torch::Tensor> grads, std::vector<double> cam_v, int64_t W, int64_t Hh, int64_t ntx,
           double jitter, int64_t S, bool color_uv);
"""


def _windows_env():
    """Import the MSVC x64 build environment (vcvars64.bat) and pick the CUDA toolkit matching torch."""
    import torch.utils.cpp_extension as ce
    if "VCToolsInstallDir" not in os.environ:
        vswhere = os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe")
        vs = subprocess.check_output([vswhere, "-latest", "-products", "*", "-property", "installationPath"],
                                     text=True).strip()
        bat = os.path.join(vs, "VC", "Auxiliary", "Build", "vcvars64.bat")
        out = subprocess.check_output(f'cmd /c ""{bat}" >nul 2>&1 && set"', text=True, shell=True)
        for line in out.splitlines():
            k, sep, v = line.partition("=")
            if sep:
                os.environ[k] = v
    cuda = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA GPU Computing Toolkit", "CUDA",
                        "v" + torch.version.cuda)
    if os.path.isdir(cuda):
        os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = cuda
        os.environ["PATH"] = os.path.join(cuda, "bin") + os.pathsep + os.environ["PATH"]
        ce.CUDA_HOME = cuda
    os.environ.setdefault("DISTUTILS_USE_SDK", "1")


def _ext(H=16, K=32):
    if (H, K) not in _EXT:
        if H % 4 or K % 4:
            raise ValueError(f"CUDA backend needs hidden width and depth bins divisible by 4 (got {H}, {K})")
        from torch.utils.cpp_extension import load_inline
        if sys.platform == "win32":
            _windows_env()
        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        flags = ["-O3", f"-DHD={H}", f"-DKB={K}"]                     # no --use_fast_math: same arithmetic as the Triton kernels
        if sys.platform == "win32":   # newer MSVC than this CUDA version officially supports (see docs)
            flags += ["-allow-unsupported-compiler", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]
        with open(_SRC) as f:
            src = f.read()
        name = "factorized_tiles_cuda" if (H, K) == (16, 32) else f"factorized_tiles_cuda_h{H}_k{K}"
        _EXT[(H, K)] = load_inline(name, cpp_sources=_DECL, cuda_sources=src,
                           functions=["fwd", "dtau", "pgrad"], extra_cuda_cflags=flags,
                           extra_cflags=["/O2" if sys.platform == "win32" else "-O3"], verbose=False)
    return _EXT[(H, K)]


class _RenderTilesCUDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tile_prims, ranges, cam_v, dims, bg, samples, jitter, want_grad, *params):
        W, Hh, ntx, nty = dims
        p = [t.detach().float().contiguous() for t in params]       # ..., cw, beta (empty: Gaussian)
        color_uv = p[9].dim() == 3
        hk = tuple(p[6].shape[1:])                 # A: (N, H, K)
        bgl = [float(x) for x in bg.tolist()]
        out, tfin, last, abuf, cbuf = _ext(*hk).fwd(ranges, tile_prims, p, cam_v, W, Hh, ntx, nty, bgl, float(jitter),
                                                 ft.ALPHA_MIN, ft.ALPHA_MAX, ft.T_MIN, samples, color_uv, want_grad)
        ctx.save_for_backward(tile_prims, ranges, tfin, last, abuf, cbuf, *p)
        ctx.meta = (cam_v, dims, bgl, float(jitter), samples, color_uv, hk)
        return out

    @staticmethod
    def backward(ctx, gout):
        tile_prims, ranges, tfin, last, abuf, cbuf, *p = ctx.saved_tensors
        cam_v, (W, Hh, ntx, nty), bgl, jitter, samples, color_uv, hk = ctx.meta
        grads = [torch.zeros_like(t) for t in p]
        ext = _ext(*hk)
        # 1. dL/dtau per composited pair (in place in abuf), colour gradients (cbuf: dL/d pair colour)
        ext.dtau(ranges, tile_prims, gout.contiguous().float(), tfin, last, abuf, cbuf, p[8], grads[8], cam_v,
                 W, Hh, ntx, nty, bgl, ft.ALPHA_MAX, color_uv)
        # 2. compaction (shared with the Triton backend); 3. per-primitive parameter gradients
        (chunk_prim, chunk_start, chunk_end, pair_tile, pair_pix, pair_dtau,
         pair_gc) = _compact_pairs(abuf, tile_prims, ranges, cbuf if color_uv else None)
        if chunk_prim.numel():
            ext.pgrad(chunk_prim, chunk_start, chunk_end, pair_tile, pair_pix, pair_dtau, pair_gc.contiguous(), p,
                      grads[:8] + grads[9:], cam_v, W, Hh, ntx, jitter, samples, color_uv)
        return (None,) * 8 + tuple(grads)


def render_tiles_cuda(prim, tile_prims, ranges, tiles_xy, cam, bg, samples=8, jitter=0.0, precision=None):
    """CUDA stage-2 renderer. Same inputs and result as render_tiles_triton. Returns (3, H, W).
    `precision` is accepted for interface compatibility and ignored (always full fp32)."""
    if not ft.T_MIN > 0:
        raise ValueError("render_tiles_cuda requires T_MIN > 0 (3DGS early stop)")
    ntx, nty = tiles_xy
    cam_v = getattr(cam, "_cam_v", None)
    if cam_v is None:
        cam_v = [float(x) for x in cam.center.tolist()] + [float(x) for x in cam.R.reshape(-1).tolist()] + \
                [float(cam.fx), float(cam.fy)]
        cam._cam_v = cam_v
    params = [prim[k] for k in PARAM_NAMES[:-1]]
    params.append(prim["cw"] if "cw" in prim else torch.zeros(1, device=bg.device))
    params.append(prim["beta"] if "beta" in prim else torch.zeros(0, device=bg.device))   # learnable 2D profile
    want_grad = torch.is_grad_enabled() and any(t.requires_grad for t in params)
    return _RenderTilesCUDA.apply(tile_prims, ranges, cam_v, (cam.W, cam.H, ntx, nty), bg, samples, jitter,
                                  want_grad, *params)
