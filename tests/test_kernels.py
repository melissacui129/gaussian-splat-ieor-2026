"""
Tests for gaussian_renderer/factorized_kernels.py: the fused Triton kernels must reproduce the PyTorch
reference (forward values and every gradient), and the reference must reproduce the model's own
density code. Run from the repo root:

    python -m pytest tests/test_kernels.py -q        (or)   python tests/test_kernels.py

Needs a CUDA GPU and Triton (laptop: triton-windows 3.1; cluster: Triton 3.0 that ships with PyTorch).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import factorized_compat  # noqa: F401,E402  (no compiled Kerbl extensions needed)
from gaussian_renderer.factorized_kernels import optical_depth_torch, optical_depth_triton  # noqa: E402
from scene.factorized_local import LocalFactorizedModel  # noqa: E402

DEV = "cuda"
PARAMS = ("mu", "R", "s", "rho", "w1", "b1", "w2", "b2", "kg")


def make_case(N=40, P=3000, S=8, H=16, D=16, K=32, seed=0, attn_scale=0.5):
    """A random scene: N primitives with non-trivial attention networks, and P (ray, primitive)
    pairs whose samples lie mostly inside the primitive's box (some outside, to test the mask)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *sh: torch.randn(*sh, generator=g)  # noqa: E731
    m = LocalFactorizedModel(d_qk=D, hidden=H, num_z_bins=K, device=DEV)
    xyz = torch.rand(N, 3, generator=g) * 2 - 1
    m.init_from_points(xyz, torch.rand(N, 3, generator=g))
    with torch.no_grad():
        m.p["rotation"].copy_(r(N, 4))
        m.p["scaling"].copy_(torch.log(0.05 + 0.2 * torch.rand(N, 3, generator=g)))
        m.p["opacity"].copy_(r(N, 1))
        for name in ("qw2", "kw2"):
            m.p[name].copy_(r(*m.p[name].shape) * attn_scale)
        for name in ("qb1", "qb2", "kb2"):
            m.p[name].copy_(r(*m.p[name].shape) * 0.3)
    prim = torch.randint(0, N, (P,), generator=g).to(DEV)
    R, s = m.rotmats().detach(), m.scales().detach()
    # sample points: local coords mostly in [-1.1, 1.1] * 3s, then to world space
    loc = (torch.rand(P, S, 3, generator=g).to(DEV) * 2.2 - 1.1) * 3 * s[prim][:, None, :]
    x = m.p["xyz"].detach()[prim][:, None, :] + torch.einsum("pij,psj->psi", R[prim], loc)
    dt = (0.01 + 0.05 * torch.rand(P, generator=g)).to(DEV)
    return m, prim, x, dt


def leaf_inputs(m):
    """The kernel's per-primitive inputs, as leaf tensors so we can compare their gradients."""
    with torch.no_grad():
        vals = dict(mu=m.p["xyz"], R=m.rotmats(), s=m.scales(),
                    rho=-torch.log1p(-m.opacities().clamp(max=0.999)).squeeze(-1),
                    w1=m.p["qw1"], b1=m.p["qb1"], w2=m.p["qw2"], b2=m.p["qb2"], kg=m.k_grid())
    return {k: v.detach().clone().requires_grad_(True) for k, v in vals.items()}


def run(fn, prim, x, dt, inp, prior, upstream, **kw):
    for v in inp.values():
        v.grad = None
    tau = fn(prim, x, dt, *(inp[k] for k in PARAMS), prior, **kw)
    (tau * upstream).sum().backward()
    return tau.detach(), {k: inp[k].grad.detach().clone() for k in PARAMS}


def rel_err(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def test_reference_matches_model_density():
    m, prim, x, dt = make_case()
    with torch.no_grad():
        ref_model = m.density(prim, x, m.k_grid()).sum(-1) * dt
        inp = leaf_inputs(m)
        ref = optical_depth_torch(prim, x, dt, *(inp[k] for k in PARAMS), m.prior)
    assert rel_err(ref, ref_model) < 1e-6, rel_err(ref, ref_model)


def check_kernel(seed, P, block_pairs=16, attn_scale=0.5, tol_fwd=1e-5, tol_bwd=1e-4):
    m, prim, x, dt = make_case(P=P, seed=seed, attn_scale=attn_scale)
    upstream = torch.randn(P, device=DEV)
    tau_r, g_r = run(optical_depth_torch, prim, x, dt, leaf_inputs(m), m.prior, upstream)
    tau_t, g_t = run(optical_depth_triton, prim, x, dt, leaf_inputs(m), m.prior, upstream,
                     precision="ieee", block_pairs=block_pairs)
    errs = {"tau": rel_err(tau_t, tau_r), **{f"d{k}": rel_err(g_t[k], g_r[k]) for k in PARAMS}}
    bad = {k: v for k, v in errs.items() if v > (tol_fwd if k == "tau" else tol_bwd)}
    assert not bad, f"seed {seed}, P {P}: errors above tolerance {bad} (all: {errs})"
    return errs


def test_kernel_matches_reference():
    for seed, P in ((0, 3000), (1, 1), (2, 17), (3, 5000)):
        check_kernel(seed, P)


def test_kernel_block_size_and_strong_attention():
    check_kernel(4, 2000, block_pairs=32)
    check_kernel(5, 2000, attn_scale=2.0)


def test_empty_input():
    m, prim, x, dt = make_case(P=10)
    inp = leaf_inputs(m)
    tau = optical_depth_triton(prim[:0], x[:0], dt[:0], *(inp[k] for k in PARAMS), m.prior)
    assert tau.shape == (0,)
    tau.sum().backward()
    assert all(inp[k].grad is not None and inp[k].grad.abs().sum() == 0 for k in PARAMS)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    test_reference_matches_model_density()
    print("reference == model.density: OK")
    for seed, P in ((0, 3000), (1, 1), (2, 17), (3, 5000)):
        errs = check_kernel(seed, P)
        print(f"seed {seed} P {P:5d}: max rel. error {max(errs.values()):.2e}  ({errs})")
    test_kernel_block_size_and_strong_attention()
    print("block size 32 / strong attention: OK")
    test_empty_input()
    print("empty input: OK")
    print("ALL KERNEL TESTS PASSED")
