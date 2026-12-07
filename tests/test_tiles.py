"""
Tests for the stage-2 fused tile renderer: the Triton kernels (gaussian_renderer/factorized_tiles.py) and
the CUDA kernels (gaussian_renderer/factorized_tiles_cuda.py) must each reproduce the PyTorch reference
render_tiles_torch (image and the gradient of every model parameter).

    python tests/test_tiles.py [path/to/trained/model.pt]

Uses a trained v2 model if one is given (and data/nerf_synthetic/lego exists), else a random scene.
Images are rendered at low resolution because the reference loops over tiles in Python.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import factorized_compat  # noqa: F401,E402
import gaussian_renderer.factorized_tiles as ft  # noqa: E402
from gaussian_renderer.factorized_splat import Cam  # noqa: E402
from gaussian_renderer.factorized_tiles import prepare, render_tiles_torch, render_tiles_triton  # noqa: E402
from gaussian_renderer.factorized_tiles_cuda import render_tiles_cuda  # noqa: E402

BACKENDS = {"triton": render_tiles_triton, "cuda": render_tiles_cuda}
from scene.factorized_local import LocalFactorizedModel  # noqa: E402


def random_scene(N=300, seed=0, color_uv=False, **size):
    torch.manual_seed(seed)          # the attention networks are initialised from the global RNG
    g = torch.Generator().manual_seed(seed)
    m = LocalFactorizedModel(device="cuda", color_uv=color_uv, **size)
    m.init_from_points(torch.rand(N, 3, generator=g) * 1.6 - 0.8, torch.rand(N, 3, generator=g))
    with torch.no_grad():
        m.p["rotation"].copy_(torch.randn(N, 4, generator=g))
        m.p["scaling"].copy_(torch.log(0.03 + 0.12 * torch.rand(N, 3, generator=g)))
        m.p["opacity"].copy_(torch.randn(N, 1, generator=g) + 1.0)
        m.p["f_rest"].copy_(torch.randn(*m.p["f_rest"].shape, generator=g) * 0.1)
        for n in ("qw2", "kw2"):
            if n in m.p:
                m.p[n].copy_(torch.randn(*m.p[n].shape, generator=g) * 0.5)
        if color_uv and "cw" in m.p:  # a colour head that actually varies across each primitive
            m.p["cw"].copy_(torch.randn(*m.p["cw"].shape, generator=g) * 0.3)
        if size.get("code_dim"):     # shared decoder: make the decoded q / k / colour weights vary a lot
            m.shared["dec_w"].add_(torch.randn(*m.shared["dec_w"].shape, generator=g).cuda() * 0.2)
            m.shared["dec_b"].add_(torch.randn(*m.shared["dec_b"].shape, generator=g).cuda() * 0.2)
        if size.get("profile"):      # 2D-profile exponents spread over (1, 8)
            m.p["profile"].copy_(torch.randn(*m.p["profile"].shape, generator=g) * 1.5)
    m.active_sh_degree = 3
    # camera at distance 4 looking at the origin (Blender-like), COLMAP convention
    import numpy as np
    eye = np.array([2.5, -2.0, 2.5]); fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    Rc2w = np.stack([right, down, fwd], 1)
    cam = Cam(Rc2w, -Rc2w.T @ eye, 0.69, 0.69, 72, 56)
    return m, cam


def parallel_axis_scene(seed=0):
    """Regression scene for the --profile NaN (worklog 2026-12-06): primitive 0 sits at the image centre
    with its local u axis perpendicular to the ray of pixel (0, 0) and beta near 8. The padding rows of
    pgrad_kernel use that ray, which misses the box: the slab test puts the sample ~1e9 box widths out,
    where r^beta overflows to inf. The kernel must give finite gradients (it used to give 0 * inf = NaN)."""
    m, cam = random_scene(seed=seed, color_uv=True, profile=True)
    R = cam.R.double().cpu()
    d = R @ torch.tensor([(0.5 - cam.W / 2) / cam.fx, (0.5 - cam.H / 2) / cam.fy, 1.0], dtype=torch.float64)
    d = d / d.norm()
    a0 = torch.linalg.cross(d, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)); a0 = a0 / a0.norm()
    a1 = d - (d @ a0) * a0; a1 = a1 / a1.norm()
    M = torch.stack([a0, a1, torch.linalg.cross(a0, a1)], 1)        # columns: local axes in world space
    w = 0.5 * math.sqrt(max(1.0 + M.trace().item(), 1e-12))          # rotation matrix -> quaternion (w,x,y,z)
    q = torch.tensor([w, (M[2, 1] - M[1, 2]) / (4 * w), (M[0, 2] - M[2, 0]) / (4 * w), (M[1, 0] - M[0, 1]) / (4 * w)])
    with torch.no_grad():
        m.p["xyz"][0] = 0.0
        m.p["rotation"][0] = q.float()
        m.p["scaling"][0] = math.log(0.1)
        m.p["opacity"][0] = 3.0
        m.p["profile"][0] = 8.0                                       # beta = 1 + 7 sigmoid(8 - log 6) ~ 7.97
    return m, cam


def trained_scene(path):
    import train_factorized as tf
    m = LocalFactorizedModel.from_state(torch.load(path, weights_only=False))
    m.min_scale = max(m.min_scale, 1e-3)   # training default since 2026-12-04 (2e-4 x Lego extent 5.2)
    _, _, test, _ = tf.load_views("data/nerf_synthetic/lego", True, 8, "cuda")        # 100x100
    return m, test[0]["cam"]


def grads_of(m, img, upstream):
    params = {**m.p, **m.shared}     # per-primitive tensors and the shared decoder (--code_dim)
    for v in params.values():
        v.grad = None
    (img * upstream).sum().backward()
    return {k: v.grad.detach().clone() for k, v in params.items() if v.grad is not None}


def compare(m, cam, label, jitter=0.0, rules=True):
    """rules=False switches off the two discrete 3DGS rules (alpha < 1/255 skipped, stop at T < 1e-4) in
    both implementations, so they must agree to float precision. With the rules on, a primitive whose
    alpha lies within ~1e-6 of 1/255 can be skipped by one implementation and kept by the other (both
    are right up to rounding); such a flip changes a pixel by less than 1/255 and is allowed in few pixels."""
    ft.ALPHA_MIN, ft.T_MIN = (1.0 / 255.0, 1e-4) if rules else (0.0, 1e-30)
    for v in list(m.p.values()) + list(m.shared.values()):
        v.requires_grad_(True)
    bg = torch.ones(3, device="cuda")
    torch.manual_seed(1)
    upstream = torch.randn(3, cam.H, cam.W, device="cuda")
    prep = prepare(m, cam)
    img_r = render_tiles_torch(*prep, cam, bg, 8, jitter)
    g_r = grads_of(m, img_r, upstream)
    scale = max(g.norm().item() for g in g_r.values())
    for name, fn in BACKENDS.items():
        if name == "triton" and (getattr(m, "profile", False) or (m.hidden, m.K) != (16, 32) or m.code_dim):
            continue                 # Triton (reference only): default network size, Gaussian profile
        prep = prepare(m, cam)
        img_t = fn(*prep, cam, bg, 8, jitter, precision="ieee")
        g_t = grads_of(m, img_t, upstream)
        bad = [k for k, g in g_t.items() if not torch.isfinite(g).all()]
        assert not bad, (name, "non-finite gradients", bad)
        d = (img_t - img_r).abs().amax(0)
        pix = d.max().item()
        n_off = int((d > 1e-4).sum())
        errs = {k: ((g_t[k] - g).norm() / g.norm()).item() for k, g in g_r.items()
                if g.norm().item() > 1e-5 * scale}
        n_entries = int(prep[2][-1])
        print(f"[{label}, {name}] {cam.W}x{cam.H}, {m.N} prims, {n_entries} tile entries | max pixel diff "
              f"{pix:.2e} ({n_off} px > 1e-4) | max rel. grad diff {max(errs.values()):.2e} "
              f"({max(errs, key=errs.get)})")
        if rules:
            assert pix < 1.0 / 255.0 and n_off <= max(3, d.numel() // 1000), (name, pix, n_off)
            assert max(errs.values()) < 2e-2, (name, errs)    # a flipped primitive also changes its gradients
        else:
            assert pix < 1e-4, (name, pix)
            assert max(errs.values()) < 1e-3, (name, errs)
    ft.ALPHA_MIN, ft.T_MIN = 1.0 / 255.0, 1e-4
    return pix, errs


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    for seed in (0, 3, 37):          # 3 and 37 have a primitive with alpha within 1e-6 of 1/255
        m, cam = random_scene(seed=seed)
        compare(m, cam, f"random scene {seed}, strict", rules=False)
        compare(m, cam, f"random scene {seed}, 3DGS rules")
    m, cam = random_scene(seed=0)
    compare(m, cam, "random scene 0, jitter 0.3, strict", jitter=0.3, rules=False)
    for seed in (0, 3):              # colour head (colour varies across each primitive)
        m, cam = random_scene(seed=seed, color_uv=True)
        compare(m, cam, f"random scene {seed}, colour head, strict", rules=False)
        compare(m, cam, f"random scene {seed}, colour head, 3DGS rules")
    for h, k in ((8, 16), (4, 8), (12, 20)):   # smaller networks (CUDA builds one extension per size)
        m, cam = random_scene(seed=1, color_uv=True, hidden=h, d_qk=h, num_z_bins=k)
        compare(m, cam, f"random scene 1, colour head, H={h}, K={k}, strict", rules=False)
    for seed in (0, 5):              # learnable 2D profile (exponent beta per primitive)
        m, cam = random_scene(seed=seed, color_uv=True, profile=True)
        compare(m, cam, f"random scene {seed}, colour head, learnable profile, strict", rules=False)
        compare(m, cam, f"random scene {seed}, colour head, learnable profile, 3DGS rules")
    for seed in (0, 2):              # shared decoder: weights decoded from 8-number codes (gradients to codes, W, b)
        m, cam = random_scene(seed=seed, color_uv=True, profile=True, hidden=8, d_qk=8, num_z_bins=16, code_dim=8)
        compare(m, cam, f"random scene {seed}, code_dim 8, H=8, K=16, profile, strict", rules=False)
        compare(m, cam, f"random scene {seed}, code_dim 8, H=8, K=16, profile, 3DGS rules")
    m, cam = parallel_axis_scene()   # regression: padding rows with an axis-parallel miss ray (NaN before 2026-12-06)
    compare(m, cam, "learnable profile, axis perpendicular to the pixel (0, 0) ray, strict", rules=False)
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        m, cam = trained_scene(sys.argv[1])
        # Only with the 3DGS rules: without the early stop, transmittance through an opaque trained scene
        # underflows to 0 in float32, and the backward pass (which, like 3DGS, recovers each layer's
        # transmittance by dividing the final one) cannot work. See docs/kernels.md, section 7.
        compare(m, cam, "trained lego, 3DGS rules")
    print("ALL TILE TESTS PASSED")
