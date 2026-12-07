"""
Fused optical-depth computation for the v2 factorized primitive (exact attention).

For every (ray, primitive) pair the renderer needs
    tau = dt * sum_s sigma(x_s)
over S samples x_s inside the primitive's box. This module provides:

  optical_depth_torch(...)   plain-PyTorch reference: the specification, used by the tests and as a fallback
  optical_depth_triton(...)  fused Triton kernels (forward + hand-written backward), same signature and result
  optical_depth(...)         dispatcher

The math, including every gradient, is written out in docs/kernels.md; equation tags (F1)..(F8) and
(B1)..(B8) in the comments below refer to that file.

Shapes (P pairs, S samples per pair, N primitives):
  prim  (P,)       int64 primitive index of each pair
  x     (P, S, 3)  sample points in world space (constant: no gradient)
  dt    (P,)       segment length / S           (constant: no gradient)
  mu    (N, 3)     centres
  R     (N, 3, 3)  rotation; columns are the local axes in world space
  s     (N, 3)     scales (s_u, s_v, s_w)
  rho   (N,)       density scale, -log(1 - opacity)
  w1    (N, 2, H), b1 (N, H), w2 (N, H, D), b2 (N, D)   q-network
  kg    (N, K, D)  k-network evaluated on the K depth-grid points
  prior (K,)       fixed prior added to the attention logits
Returns tau (P,). Gradients flow to mu, R, s, rho, w1, b1, w2, b2, kg.
"""
import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:          # the PyTorch reference still works without Triton
    HAVE_TRITON = False


# --------------------------------------------------------------------------------------------
# Reference implementation (the specification)
# --------------------------------------------------------------------------------------------
def optical_depth_torch(prim, x, dt, mu, R, s, rho, w1, b1, w2, b2, kg, prior, cw=None, beta=None):
    """Same math as LocalFactorizedModel.density (exact attention) + the sum over samples.
    With cw (N,H,3) (colour head, see LocalFactorizedModel) also returns the density-weighted mean colour
    offset along each segment, sum_s sigma_s h_s @ cw / sum_s sigma_s (0 where the density is 0).
    beta (N,): learnable 2D-profile exponents (see scene/factorized_local.py); None = Gaussian."""
    from scene.factorized_local import profile_2d
    K = kg.shape[1]
    local = torch.bmm(x - mu[prim][:, None, :], R[prim])                        # (F1) (P,S,3)
    sp = s[prim]
    hat = local / (3.0 * sp[:, None, :])                                         # (F2)
    g = profile_2d(hat[..., 0], hat[..., 1], None if beta is None else beta[prim][:, None])   # (F3)
    h = torch.tanh(torch.bmm(hat[..., :2], w1[prim]) + b1[prim][:, None, :])     # (F4)
    q = torch.bmm(h, w2[prim]) + b2[prim][:, None, :]
    pmf = torch.softmax(torch.einsum("psd,pkd->psk", q, kg[prim]) + prior, -1)   # (F5)
    f = (hat[..., 2].clamp(-1, 1) + 1) * 0.5 * (K - 1)                           # (F6)
    j0 = f.floor().clamp(0, K - 2).long()
    a = f - j0.float()
    p = pmf.gather(-1, j0[..., None]).squeeze(-1) * (1 - a) \
        + pmf.gather(-1, (j0 + 1)[..., None]).squeeze(-1) * a
    cell = (2.0 / (K - 1)) * 3.0 * sp[:, 2:3]
    inside = (hat.abs() <= 1).all(-1)
    sigma = rho[prim][:, None] * g * (p / cell) * inside                         # (F7)
    tau = sigma.sum(-1) * dt                                                     # (F8)
    if cw is None:
        return tau
    dc = torch.bmm(h, cw[prim])                                                  # (P,S,3)
    den = sigma.sum(-1, keepdim=True)
    # den below 1e-20 counts as 0 (2026-12-07): the segment's opacity is then ~1e-20 and its colour irrelevant,
    # while autograd's -num / den^2 would underflow to num / 0 = NaN in float32
    ok = den > 1e-20
    cbar = torch.where(ok, (sigma[..., None] * dc).sum(1), 0.0) / torch.where(ok, den, torch.ones_like(den))
    return tau, cbar


# --------------------------------------------------------------------------------------------
# Triton kernels
# --------------------------------------------------------------------------------------------
if HAVE_TRITON:

    @triton.jit
    def _tanh(z):
        # tanh(z) = 2 sigmoid(2z) - 1; portable across Triton 3.0 / 3.1
        return 2.0 * tl.sigmoid(2.0 * z) - 1.0

    @triton.jit
    def _forward_block(x_ptr, pair, valid, rr,
                       mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22,
                       s0, s1, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior,
                       S: tl.constexpr, K: tl.constexpr, PREC: tl.constexpr):
        """Forward quantities for one block of rows (= BP pairs x S samples). Shared by both kernels."""
        xo = (pair * S + rr % S) * 3
        d0 = tl.load(x_ptr + xo + 0, mask=valid, other=0.0) - mu0
        d1 = tl.load(x_ptr + xo + 1, mask=valid, other=0.0) - mu1
        d2 = tl.load(x_ptr + xo + 2, mask=valid, other=0.0) - mu2
        # (F1) l_c = sum_a d_a R_ac ; (F2)
        hu = (d0 * R00 + d1 * R10 + d2 * R20) / (3.0 * s0)
        hv = (d0 * R01 + d1 * R11 + d2 * R21) / (3.0 * s1)
        hw = (d0 * R02 + d1 * R12 + d2 * R22) / (3.0 * s2)
        inside = (tl.abs(hu) <= 1.0) & (tl.abs(hv) <= 1.0) & (tl.abs(hw) <= 1.0) & valid
        g = tl.exp(-4.5 * (hu * hu + hv * hv))                                   # (F3)
        h = _tanh(hu[:, None] * w1u[None, :] + hv[:, None] * w1v[None, :] + b1[None, :])   # (F4)
        q = tl.dot(h, W2, input_precision=PREC) + b2[None, :]
        logits = tl.dot(q, KGt, input_precision=PREC) + prior[None, :]           # (F5)
        m = tl.max(logits, 1)
        e = tl.exp(logits - m[:, None])
        P = e / tl.sum(e, 1)[:, None]
        f = (tl.minimum(tl.maximum(hw, -1.0), 1.0) + 1.0) * (0.5 * (K - 1))      # (F6)
        j0 = tl.minimum(tl.floor(f), K - 2.0)
        a = f - j0
        kk = tl.arange(0, K)
        j0i = j0.to(tl.int32)
        sel0 = kk[None, :] == j0i[:, None]
        sel1 = kk[None, :] == (j0i[:, None] + 1)
        P0 = tl.sum(tl.where(sel0, P, 0.0), 1)
        P1 = tl.sum(tl.where(sel1, P, 0.0), 1)
        p = P0 * (1.0 - a) + P1 * a
        cell = (2.0 / (K - 1)) * 3.0 * s2
        sigma = tl.where(inside, rho * g * p / cell, 0.0)                        # (F7)
        return d0, d1, d2, hu, hv, hw, inside, g, h, q, P, a, sel0, sel1, P0, P1, p, cell, sigma

    @triton.jit
    def _load_prim(pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, prior_ptr,
                   H: tl.constexpr, D: tl.constexpr, K: tl.constexpr):
        hh = tl.arange(0, H)
        dd = tl.arange(0, D)
        kk = tl.arange(0, K)
        mu0 = tl.load(mu_ptr + pid * 3 + 0)
        mu1 = tl.load(mu_ptr + pid * 3 + 1)
        mu2 = tl.load(mu_ptr + pid * 3 + 2)
        Rb = R_ptr + pid * 9
        R00 = tl.load(Rb + 0); R01 = tl.load(Rb + 1); R02 = tl.load(Rb + 2)
        R10 = tl.load(Rb + 3); R11 = tl.load(Rb + 4); R12 = tl.load(Rb + 5)
        R20 = tl.load(Rb + 6); R21 = tl.load(Rb + 7); R22 = tl.load(Rb + 8)
        s0 = tl.load(s_ptr + pid * 3 + 0)
        s1 = tl.load(s_ptr + pid * 3 + 1)
        s2 = tl.load(s_ptr + pid * 3 + 2)
        rho = tl.load(rho_ptr + pid)
        w1u = tl.load(w1_ptr + pid * 2 * H + hh)
        w1v = tl.load(w1_ptr + pid * 2 * H + H + hh)
        b1 = tl.load(b1_ptr + pid * H + hh)
        W2 = tl.load(w2_ptr + pid * H * D + hh[:, None] * D + dd[None, :])          # (H, D)
        b2 = tl.load(b2_ptr + pid * D + dd)
        KGt = tl.load(kg_ptr + pid * K * D + kk[None, :] * D + dd[:, None])        # (D, K) = k^T
        prior = tl.load(prior_ptr + kk)
        return (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22,
                s0, s1, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior)

    @triton.jit
    def _tau_fwd_kernel(seg_ptr, uprim_ptr, x_ptr, dt_ptr, out_ptr,
                        mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, prior_ptr,
                        S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, K: tl.constexpr,
                        BP: tl.constexpr, PREC: tl.constexpr):
        """One program per primitive: tau for all of its pairs (pairs sorted by primitive)."""
        gi = tl.program_id(0)
        start = tl.load(seg_ptr + gi)
        end = tl.load(seg_ptr + gi + 1)
        pid = tl.load(uprim_ptr + gi)
        (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22,
         s0, s1, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior) = _load_prim(
            pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, prior_ptr, H, D, K)
        rr = tl.arange(0, BP * S)
        bp = tl.arange(0, BP)
        for b in range(start, end, BP):
            pair = b + rr // S
            valid = pair < end
            dt = tl.load(dt_ptr + pair, mask=valid, other=0.0)
            (d0, d1, d2, hu, hv, hw, inside, g, h, q, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _forward_block(
                x_ptr, pair, valid, rr, mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22,
                s0, s1, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior, S, K, PREC)
            tau = tl.sum(tl.reshape(sigma * dt, (BP, S)), 1)                     # (F8)
            tl.store(out_ptr + b + bp, tau, mask=(b + bp) < end)

    @triton.jit
    def _tau_bwd_kernel(seg_ptr, uprim_ptr, x_ptr, dt_ptr, gtau_ptr,
                        mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, prior_ptr,
                        gmu_ptr, gR_ptr, gs_ptr, grho_ptr, gw1_ptr, gb1_ptr, gw2_ptr, gb2_ptr, gkg_ptr,
                        S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, K: tl.constexpr,
                        BP: tl.constexpr, PREC: tl.constexpr):
        """One program per primitive: recompute the forward pass, accumulate this primitive's gradients
        in registers over all of its pairs, write them once (no atomics)."""
        gi = tl.program_id(0)
        start = tl.load(seg_ptr + gi)
        end = tl.load(seg_ptr + gi + 1)
        pid = tl.load(uprim_ptr + gi)
        (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22,
         s0, s1, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior) = _load_prim(
            pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, prior_ptr, H, D, K)
        KG = tl.trans(KGt)                                                       # (K, D)
        W2t = tl.trans(W2)                                                       # (D, H)
        hh = tl.arange(0, H)
        dd = tl.arange(0, D)
        kk = tl.arange(0, K)
        rr = tl.arange(0, BP * S)
        z1 = tl.zeros((BP * S,), tl.float32)
        # per-primitive accumulators
        a_mu0 = tl.sum(z1); a_mu1 = tl.sum(z1); a_mu2 = tl.sum(z1)
        a_R00 = tl.sum(z1); a_R01 = tl.sum(z1); a_R02 = tl.sum(z1)
        a_R10 = tl.sum(z1); a_R11 = tl.sum(z1); a_R12 = tl.sum(z1)
        a_R20 = tl.sum(z1); a_R21 = tl.sum(z1); a_R22 = tl.sum(z1)
        a_s0 = tl.sum(z1); a_s1 = tl.sum(z1); a_s2 = tl.sum(z1); a_rho = tl.sum(z1)
        a_w1u = tl.zeros((H,), tl.float32); a_w1v = tl.zeros((H,), tl.float32); a_b1 = tl.zeros((H,), tl.float32)
        a_W2 = tl.zeros((H, D), tl.float32); a_b2 = tl.zeros((D,), tl.float32)
        a_KG = tl.zeros((K, D), tl.float32)
        for b in range(start, end, BP):
            pair = b + rr // S
            valid = pair < end
            dt = tl.load(dt_ptr + pair, mask=valid, other=0.0)
            gt = tl.load(gtau_ptr + pair, mask=valid, other=0.0)
            (d0, d1, d2, hu, hv, hw, inside, g, h, q, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _forward_block(
                x_ptr, pair, valid, rr, mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22,
                s0, s1, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior, S, K, PREC)
            gsig = tl.where(inside, gt * dt, 0.0)                                # (B8)
            # (B7)
            a_rho += tl.sum(gsig * g * p / cell)
            gg = gsig * rho * p / cell
            gp = gsig * rho * g / cell
            a_s2 += tl.sum(-gsig * sigma / s2)
            # (B6)
            gP = tl.where(sel0, (gp * (1.0 - a))[:, None], 0.0) + tl.where(sel1, (gp * a)[:, None], 0.0)
            ghw = tl.where(tl.abs(hw) < 1.0, gp * (P1 - P0) * (0.5 * (K - 1)), 0.0)
            # (B5) softmax backward, then logits = q . k_j + prior_j
            gl = P * (gP - tl.sum(P * gP, 1)[:, None])
            gq = tl.dot(gl, KG, input_precision=PREC)                            # (rows, D)
            a_KG += tl.dot(tl.trans(gl), q, input_precision=PREC)                # (K, D)
            # (B4) q-network
            a_W2 += tl.dot(tl.trans(h), gq, input_precision=PREC)                # (H, D)
            a_b2 += tl.sum(gq, 0)
            gh = tl.dot(gq, W2t, input_precision=PREC)                           # (rows, H)
            gz = gh * (1.0 - h * h)
            a_w1u += tl.sum(gz * hu[:, None], 0)
            a_w1v += tl.sum(gz * hv[:, None], 0)
            a_b1 += tl.sum(gz, 0)
            ghu = tl.sum(gz * w1u[None, :], 1)
            ghv = tl.sum(gz * w1v[None, :], 1)
            # (B3) 2D Gaussian
            ghu += -9.0 * hu * g * gg
            ghv += -9.0 * hv * g * gg
            # (B2) normalisation
            gl0 = ghu / (3.0 * s0)
            gl1 = ghv / (3.0 * s1)
            gl2 = ghw / (3.0 * s2)
            a_s0 += tl.sum(-ghu * hu / s0)
            a_s1 += tl.sum(-ghv * hv / s1)
            a_s2 += tl.sum(-ghw * hw / s2)
            # (B1) local frame: l_c = sum_a d_a R_ac
            a_R00 += tl.sum(d0 * gl0); a_R01 += tl.sum(d0 * gl1); a_R02 += tl.sum(d0 * gl2)
            a_R10 += tl.sum(d1 * gl0); a_R11 += tl.sum(d1 * gl1); a_R12 += tl.sum(d1 * gl2)
            a_R20 += tl.sum(d2 * gl0); a_R21 += tl.sum(d2 * gl1); a_R22 += tl.sum(d2 * gl2)
            a_mu0 += tl.sum(-(R00 * gl0 + R01 * gl1 + R02 * gl2))
            a_mu1 += tl.sum(-(R10 * gl0 + R11 * gl1 + R12 * gl2))
            a_mu2 += tl.sum(-(R20 * gl0 + R21 * gl1 + R22 * gl2))
        # write this primitive's gradients
        tl.store(gmu_ptr + pid * 3 + 0, a_mu0); tl.store(gmu_ptr + pid * 3 + 1, a_mu1)
        tl.store(gmu_ptr + pid * 3 + 2, a_mu2)
        Rb = gR_ptr + pid * 9
        tl.store(Rb + 0, a_R00); tl.store(Rb + 1, a_R01); tl.store(Rb + 2, a_R02)
        tl.store(Rb + 3, a_R10); tl.store(Rb + 4, a_R11); tl.store(Rb + 5, a_R12)
        tl.store(Rb + 6, a_R20); tl.store(Rb + 7, a_R21); tl.store(Rb + 8, a_R22)
        tl.store(gs_ptr + pid * 3 + 0, a_s0); tl.store(gs_ptr + pid * 3 + 1, a_s1)
        tl.store(gs_ptr + pid * 3 + 2, a_s2)
        tl.store(grho_ptr + pid, a_rho)
        tl.store(gw1_ptr + pid * 2 * H + hh, a_w1u)
        tl.store(gw1_ptr + pid * 2 * H + H + hh, a_w1v)
        tl.store(gb1_ptr + pid * H + hh, a_b1)
        tl.store(gw2_ptr + pid * H * D + hh[:, None] * D + dd[None, :], a_W2)
        tl.store(gb2_ptr + pid * D + dd, a_b2)
        tl.store(gkg_ptr + pid * K * D + kk[:, None] * D + dd[None, :], a_KG)


def _check_shapes(x, w2, kg, block_pairs):
    S, (H, D), K = x.shape[1], w2.shape[1:], kg.shape[1]
    for name, v in (("hidden H", H), ("d_qk D", D), ("depth bins K", K), ("BP*S", block_pairs * S)):
        if v < 16 or v & (v - 1):
            raise ValueError(f"Triton kernel needs {name} to be a power of two >= 16, got {v}")
    if S & (S - 1):
        raise ValueError(f"Triton kernel needs samples S to be a power of two, got {S}")
    return S, H, D, K


class _OpticalDepthTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prim, x, dt, mu, R, s, rho, w1, b1, w2, b2, kg, prior, precision, block_pairs):
        S, H, D, K = _check_shapes(x, w2, kg, block_pairs)
        P = prim.numel()
        if P == 0:
            ctx.empty = True
            ctx.save_for_backward(mu, R, s, rho, w1, b1, w2, b2, kg)
            return x.new_zeros(0)
        ctx.empty = False
        # sort pairs by primitive, so each program owns one contiguous segment
        perm = torch.argsort(prim)
        prim_s = prim[perm]
        uprim, counts = torch.unique_consecutive(prim_s, return_counts=True)
        seg = torch.zeros(uprim.numel() + 1, dtype=torch.int64, device=prim.device)
        seg[1:] = torch.cumsum(counts, 0)
        x_s = x[perm].float().contiguous()
        dt_s = dt[perm].float().contiguous()
        params = [t.detach().float().contiguous() for t in (mu, R, s, rho, w1, b1, w2, b2, kg, prior)]
        tau_s = torch.empty(P, device=x.device, dtype=torch.float32)
        _tau_fwd_kernel[(uprim.numel(),)](seg, uprim, x_s, dt_s, tau_s, *params,
                                          S=S, H=H, D=D, K=K, BP=block_pairs, PREC=precision)
        tau = torch.empty_like(tau_s)
        tau[perm] = tau_s
        ctx.save_for_backward(perm, seg, uprim, x_s, dt_s, *params)
        ctx.meta = (S, H, D, K, precision, block_pairs)
        return tau

    @staticmethod
    def backward(ctx, gtau):
        if ctx.empty:
            mu, R, s, rho, w1, b1, w2, b2, kg = ctx.saved_tensors
            z = [torch.zeros_like(t) for t in (mu, R, s, rho, w1, b1, w2, b2, kg)]
            return (None, None, None, *z, None, None, None)
        perm, seg, uprim, x_s, dt_s, mu, R, s, rho, w1, b1, w2, b2, kg, prior = ctx.saved_tensors
        S, H, D, K, precision, block_pairs = ctx.meta
        gtau_s = gtau[perm].float().contiguous()
        grads = [torch.zeros_like(t) for t in (mu, R, s, rho, w1, b1, w2, b2, kg)]
        _tau_bwd_kernel[(uprim.numel(),)](seg, uprim, x_s, dt_s, gtau_s,
                                          mu, R, s, rho, w1, b1, w2, b2, kg, prior, *grads,
                                          S=S, H=H, D=D, K=K, BP=block_pairs, PREC=precision)
        return (None, None, None, *grads, None, None, None)


def optical_depth_triton(prim, x, dt, mu, R, s, rho, w1, b1, w2, b2, kg, prior,
                         precision="ieee", block_pairs=16):
    """Fused version of optical_depth_torch. precision: "ieee" (full fp32) or "tf32" (faster on
    Ampere+ GPUs, ~1e-3 relative error in the matrix products)."""
    if not HAVE_TRITON:
        raise RuntimeError("Triton is not installed")
    return _OpticalDepthTriton.apply(prim, x, dt, mu, R, s, rho, w1, b1, w2, b2, kg, prior,
                                     precision, block_pairs)


def optical_depth(prim, x, dt, mu, R, s, rho, w1, b1, w2, b2, kg, prior, backend="torch", **kw):
    if backend == "triton":
        return optical_depth_triton(prim, x, dt, mu, R, s, rho, w1, b1, w2, b2, kg, prior, **kw)
    return optical_depth_torch(prim, x, dt, mu, R, s, rho, w1, b1, w2, b2, kg, prior)
