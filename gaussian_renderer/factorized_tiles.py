"""
Stage-2 renderer for the v2 factorized primitive: the tile pipeline in Triton, structured like the 3DGS
CUDA rasterizer. See docs/kernels.md, sections 7 (design) and 8 (2026-12-04 speed-up).

Pipeline
  prepare()   (PyTorch)  per-primitive tensors, view-dependent colour (SH), and for every 16x16 screen
                         tile the list of primitives whose projected box overlaps it, sorted by the
                         view-space depth of their centre (3DGS ordering).
  forward     (Triton)   one program per quarter tile (64 pixels). For each primitive in the tile's list,
                         front to back: exact ray-box test, S samples inside the box, optical depth
                         tau = dt * sum_s sigma(x_s) (same math as factorized_kernels, eqs. F1-F8),
                         alpha = min(0.99, 1 - exp(-tau)), alpha < 1/255 skipped, and the pixel stops once
                         its transmittance would fall below 1e-4. These are the 3DGS blending rules.
                         Stores the alpha of every composited (entry, pixel) pair for the backward.
  backward    (Triton)   (1) per tile, back to front as 3DGS: dL/dalpha, colour gradients, dL/dtau per
                         pair, no network evaluation; (2) keep the pairs with a gradient (3-6% of all
                         pairs on trained Lego), sorted by primitive; (3) one program per primitive
                         (chunk) computes the per-sample gradients (eqs. B1-B7) of its pairs only.

render_tiles_torch() is a slow pure-PyTorch implementation of exactly the same rules (autograd for the
gradients). It is the specification the kernels are tested against (tests/test_tiles.py).

Differences from the stage-1 renderer (factorized_splat.render_block): ordering per tile by centre view
depth instead of per ray by centre ray-depth; 3DGS blending rules instead of a 64-hits-per-ray cap; samples
at fixed stratified positions (optional global jitter) instead of per-pair random jitter.
"""
import math

import torch

from utils.sh_utils import eval_sh
from gaussian_renderer.factorized_splat import TILE, _tile_rects

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

ALPHA_MIN = 1.0 / 255.0     # 3DGS: contributions below this are skipped
ALPHA_MAX = 0.99            # 3DGS: alpha is clamped to this
T_MIN = 1e-4                # 3DGS: a pixel stops once its transmittance would fall below this
NPIX = TILE * TILE
PB_FWD = 64                 # pixels per forward program (a quarter tile)


# --------------------------------------------------------------------------------------------
# Preparation (PyTorch)
# --------------------------------------------------------------------------------------------
def prepare(model, cam):
    """Per-primitive tensors (differentiable) and per-tile depth-sorted primitive lists (constant)."""
    rho = -torch.log1p(-model.opacities().clamp(max=0.999)).squeeze(-1)
    feats = torch.cat([model.p["f_dc"], model.sh_rest()], 1).transpose(1, 2)          # (N,3,16)
    dirs = model.p["xyz"] - cam.center
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    color = (eval_sh(model.active_sh_degree, feats, dirs) + 0.5).clamp_min(0)          # (N,3)
    nt = model.nets()            # per-primitive network weights (stored, or decoded from codes)
    kg = model.k_grid(nt)                                                                # (N,K,D)
    prim = dict(mu=model.p["xyz"], R=model.rotmats().reshape(-1, 9), s=model.scales(), rho=rho,
                w1=nt["qw1"], b1=nt["qb1"], w2=nt["qw2"], b2=nt["qb2"],
                kg=kg, color=color)
    # Triton kernels: q-network output layer folded into the k-grid (see the comment above the kernels)
    prim["A"] = torch.bmm(nt["qw2"], kg.transpose(1, 2)).contiguous()                    # (N,H,K)
    prim["c"] = (torch.bmm(nt["qb2"][:, None, :], kg.transpose(1, 2)).squeeze(1) + _prior(prim)).contiguous()
    if getattr(model, "color_uv", False):
        prim["cw"] = nt["cw"]                            # (N,H,3) colour head on the q-network's hidden layer
    if getattr(model, "profile", False):
        prim["beta"] = model.betas()                     # (N,) learnable 2D-profile exponents
    with torch.no_grad():
        N = model.N
        ntx, nty = math.ceil(cam.W / TILE), math.ceil(cam.H / TILE)
        vis, tx0, tx1, ty0, ty1, radius = _tile_rects(model, cam)
        prim["radii"] = radius          # screen half-size (px), for the densification statistics
        tx0, tx1 = tx0.clamp(0, ntx - 1), tx1.clamp(0, ntx - 1)
        ty0, ty1 = ty0.clamp(0, nty - 1), ty1.clamp(0, nty - 1)
        keep = vis & (tx0 <= tx1) & (ty0 <= ty1)
        pid = keep.nonzero().squeeze(-1)
        tx0, tx1, ty0, ty1 = tx0[pid], tx1[pid], ty0[pid], ty1[pid]
        w, h = tx1 - tx0 + 1, ty1 - ty0 + 1
        cnt = w * h
        total = int(cnt.sum())
        tp = pid.repeat_interleave(cnt, output_size=total)
        k = torch.arange(total, device=pid.device) - torch.repeat_interleave(
            torch.cumsum(cnt, 0) - cnt, cnt, output_size=total)
        ww = w.repeat_interleave(cnt, output_size=total)
        tile = (ty0.repeat_interleave(cnt, output_size=total) + k // ww) * ntx + \
            tx0.repeat_interleave(cnt, output_size=total) + k % ww
        depth = (model.p["xyz"] @ cam.R + cam.T)[:, 2]
        rank = torch.empty(N, dtype=torch.int64, device=pid.device)
        rank[torch.argsort(depth, stable=True)] = torch.arange(N, device=pid.device)
        order = torch.argsort(tile * N + rank[tp])          # unique keys: (tile, depth rank, ties by prim id)
        tile_prims = tp[order].contiguous()
        counts = torch.bincount(tile[order], minlength=ntx * nty)
        ranges = torch.zeros(ntx * nty + 1, dtype=torch.int64, device=pid.device)
        ranges[1:] = torch.cumsum(counts, 0)
    return prim, tile_prims, ranges, (ntx, nty)


def _pixel_rays(cam, tile, ntx, device):
    pix = torch.arange(NPIX, device=device)
    px = (tile % ntx) * TILE + pix % TILE
    py = (tile // ntx) * TILE + pix // TILE
    valid = (px < cam.W) & (py < cam.H)
    o, d = cam.rays(px, py)
    return px, py, valid, o, d


# --------------------------------------------------------------------------------------------
# Reference renderer (the specification; slow, small images only)
# --------------------------------------------------------------------------------------------
def render_tiles_torch(prim, tile_prims, ranges, tiles_xy, cam, bg, samples=8, jitter=0.0):
    """Same rules as the Triton kernels, in plain PyTorch. Returns (3, H, W)."""
    from gaussian_renderer.factorized_kernels import optical_depth_torch
    ntx, nty = tiles_xy
    dev = bg.device
    out = torch.zeros(3, nty * TILE, ntx * TILE, device=dev)
    out = out + bg[:, None, None]
    rows = []
    for tile in range(ntx * nty):
        a, b = int(ranges[tile]), int(ranges[tile + 1])
        px, py, valid, o, d = _pixel_rays(cam, torch.tensor(tile, device=dev), ntx, dev)
        L = b - a
        if L == 0:
            rows.append((px, py, bg.expand(NPIX, 3)))
            continue
        ids = tile_prims[a:b]
        with torch.no_grad():                                         # ray-box bounds: constants
            Rm = prim["R"].detach()[ids].view(L, 3, 3)
            ext = 3.0 * prim["s"].detach()[ids]
            ol = torch.einsum("pa,lac->plc", o, Rm) - torch.einsum("la,lac->lc", prim["mu"].detach()[ids], Rm)[None]
            dl = torch.einsum("pa,lac->plc", d, Rm)
            inv = 1.0 / torch.where(dl.abs() < 1e-9, torch.full_like(dl, 1e-9), dl)
            ta, tb = (-ext[None] - ol) * inv, (ext[None] - ol) * inv
            t0 = torch.minimum(ta, tb).amax(-1).clamp_min(0.01)
            t1 = torch.maximum(ta, tb).amin(-1)
            hit = (t1 > t0) & valid[:, None]                          # (256, L)
            u = (torch.arange(samples, device=dev).float() + 0.5 + jitter) / samples
            tt = t0[..., None] + (t1 - t0)[..., None] * u              # (256, L, S)
            x = o[:, None, None, :] + tt[..., None] * d[:, None, None, :]
            dt = (t1 - t0) / samples
        pp, ll = hit.nonzero(as_tuple=True)
        tau = torch.zeros(NPIX, L, device=dev)
        pcol = prim["color"][ids][None].expand(NPIX, L, 3)            # per-pair colour
        if pp.numel():
            res = optical_depth_torch(ids[ll], x[pp, ll], dt[pp, ll], prim["mu"], prim["R"].view(-1, 3, 3),
                                      prim["s"], prim["rho"], prim["w1"], prim["b1"], prim["w2"],
                                      prim["b2"], prim["kg"], _prior(prim), prim.get("cw"), prim.get("beta"))
            tau_hit = res[0] if "cw" in prim else res
            tau = tau.index_put((pp, ll), tau_hit)
            if "cw" in prim:                                              # + colour-head mean
                pcol = pcol + torch.zeros(NPIX, L, 3, device=dev).index_put((pp, ll), res[1])
        alpha = (1 - torch.exp(-tau)).clamp(max=ALPHA_MAX)
        alpha = torch.where(hit & (alpha >= ALPHA_MIN), alpha, torch.zeros_like(alpha))
        with torch.no_grad():                                          # 3DGS stopping rule
            cp = torch.cumprod(1 - alpha.detach(), 1)
            stop = (cp < T_MIN) & (alpha.detach() > 0)
            first = torch.where(stop.any(1), stop.float().argmax(1), torch.full((NPIX,), L, device=dev))
            use = torch.arange(L, device=dev)[None] < first[:, None]
        a_used = alpha * use
        T = torch.cumprod(torch.cat([torch.ones(NPIX, 1, device=dev), 1 - a_used], 1), 1)
        col = (T[:, :-1, None] * a_used[..., None] * pcol).sum(1) + T[:, -1:] * bg
        rows.append((px, py, col))
    img = torch.zeros(nty * TILE, ntx * TILE, 3, device=dev)
    for px, py, col in rows:
        img = img.index_put((py, px), col)
    return img[:cam.H, :cam.W].permute(2, 0, 1)


def _prior(prim):
    K = prim["kg"].shape[1]
    g = torch.linspace(-1, 1, K, device=prim["kg"].device)
    return -0.5 * (g * 3.0) ** 2


# --------------------------------------------------------------------------------------------
# Triton kernels
# --------------------------------------------------------------------------------------------
# The depth logits of a sample are q . k_j = h . (W2 k_j) + b2 . k_j  (q = W2^T h + b2, eq. F4-F5), so
# prepare() folds the q-network's output layer into the k-grid once per primitive per step:
#   A = W2 KG^T  (H x K),   c = KG b2 + prior  (K)   ->   logits = h A + c.
# Same function, 1/3 fewer multiply-adds per sample in both passes; autograd maps the gradients of A, c
# back to W2, b2 and the k-network.
if HAVE_TRITON:

    @triton.jit
    def _tanh(z):
        return 2.0 * tl.sigmoid(2.0 * z) - 1.0

    @triton.jit
    def _prim_params(pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, A_ptr, c_ptr, col_ptr,
                     H: tl.constexpr, K: tl.constexpr):
        hh = tl.arange(0, H)
        kk = tl.arange(0, K)
        mu0 = tl.load(mu_ptr + pid * 3 + 0); mu1 = tl.load(mu_ptr + pid * 3 + 1); mu2 = tl.load(mu_ptr + pid * 3 + 2)
        Rb = R_ptr + pid * 9
        R00 = tl.load(Rb + 0); R01 = tl.load(Rb + 1); R02 = tl.load(Rb + 2)
        R10 = tl.load(Rb + 3); R11 = tl.load(Rb + 4); R12 = tl.load(Rb + 5)
        R20 = tl.load(Rb + 6); R21 = tl.load(Rb + 7); R22 = tl.load(Rb + 8)
        s0 = tl.load(s_ptr + pid * 3 + 0); s1 = tl.load(s_ptr + pid * 3 + 1); s2 = tl.load(s_ptr + pid * 3 + 2)
        rho = tl.load(rho_ptr + pid)
        w1u = tl.load(w1_ptr + pid * 2 * H + hh)
        w1v = tl.load(w1_ptr + pid * 2 * H + H + hh)
        b1 = tl.load(b1_ptr + pid * H + hh)
        A = tl.load(A_ptr + pid * H * K + hh[:, None] * K + kk[None, :])                       # (H, K)
        cb = tl.load(c_ptr + pid * K + kk)                                                    # (K,)
        c0 = tl.load(col_ptr + pid * 3 + 0); c1 = tl.load(col_ptr + pid * 3 + 1); c2 = tl.load(col_ptr + pid * 3 + 2)
        return (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22, s0, s1, s2, rho,
                w1u, w1v, b1, A, cb, c0, c1, c2)

    @triton.jit
    def _pixel_ray(px, py, C00, C01, C02, C10, C11, C12, C20, C21, C22, fx, fy, W, Hh):
        """Camera ray direction of pixel (px, py), as Cam.rays: C @ ((px+.5-W/2)/fx, (py+.5-H/2)/fy, 1), unit."""
        u = (px.to(tl.float32) + 0.5 - W * 0.5) / fx
        v = (py.to(tl.float32) + 0.5 - Hh * 0.5) / fy
        dx = C00 * u + C01 * v + C02
        dy = C10 * u + C11 * v + C12
        dz = C20 * u + C21 * v + C22
        nrm = tl.sqrt(dx * dx + dy * dy + dz * dz)
        return dx / nrm, dy / nrm, dz / nrm

    @triton.jit
    def _ray_box(ox, oy, oz, dx, dy, dz, mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22,
                 s0, s1, s2):
        """Local ray origin/direction (o_l = R^T(o - mu), d_l = R^T d) and the slab test."""
        qx = ox - mu0; qy = oy - mu1; qz = oz - mu2
        ol0 = qx * R00 + qy * R10 + qz * R20
        ol1 = qx * R01 + qy * R11 + qz * R21
        ol2 = qx * R02 + qy * R12 + qz * R22
        dl0 = dx * R00 + dy * R10 + dz * R20
        dl1 = dx * R01 + dy * R11 + dz * R21
        dl2 = dx * R02 + dy * R12 + dz * R22
        e0 = 3.0 * s0; e1 = 3.0 * s1; e2 = 3.0 * s2
        i0 = 1.0 / tl.where(tl.abs(dl0) < 1e-9, 1e-9, dl0)
        i1 = 1.0 / tl.where(tl.abs(dl1) < 1e-9, 1e-9, dl1)
        i2 = 1.0 / tl.where(tl.abs(dl2) < 1e-9, 1e-9, dl2)
        a0 = (-e0 - ol0) * i0; b0 = (e0 - ol0) * i0
        a1 = (-e1 - ol1) * i1; b1 = (e1 - ol1) * i1
        a2 = (-e2 - ol2) * i2; b2 = (e2 - ol2) * i2
        t0 = tl.maximum(tl.maximum(tl.minimum(a0, b0), tl.minimum(a1, b1)), tl.minimum(a2, b2))
        t0 = tl.maximum(t0, 0.01)
        t1 = tl.minimum(tl.minimum(tl.maximum(a0, b0), tl.maximum(a1, b1)), tl.maximum(a2, b2))
        return ol0, ol1, ol2, dl0, dl1, dl2, t0, t1

    @triton.jit
    def _sample_sigma(hu, hv, hw, valid, s2, rho, w1u, w1v, b1, A, cb, K: tl.constexpr, PREC: tl.constexpr):
        """Density at one sample per row (rows = pixels or pairs), eqs. F2-F7 from local normalised coords."""
        inside = (tl.abs(hu) <= 1.0) & (tl.abs(hv) <= 1.0) & (tl.abs(hw) <= 1.0) & valid
        g = tl.exp(-4.5 * (hu * hu + hv * hv))
        h = _tanh(hu[:, None] * w1u[None, :] + hv[:, None] * w1v[None, :] + b1[None, :])
        logits = tl.dot(h, A, input_precision=PREC) + cb[None, :]
        m = tl.max(logits, 1)
        e = tl.exp(logits - m[:, None])
        P = e / tl.sum(e, 1)[:, None]
        f = (tl.minimum(tl.maximum(hw, -1.0), 1.0) + 1.0) * (0.5 * (K - 1))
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
        sigma = tl.where(inside, rho * g * p / cell, 0.0)
        return inside, g, h, P, a, sel0, sel1, P0, P1, p, cell, sigma

    @triton.jit
    def _tile_fwd_kernel(ranges_ptr, tprims_ptr, out_ptr, tfin_ptr, last_ptr, abuf_ptr, cbuf_ptr,
                         mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, A_ptr, c_ptr, col_ptr, cw_ptr,
                         cx, cy, cz, C00, C01, C02, C10, C11, C12, C20, C21, C22, fx, fy, W, Hh, ntx,
                         bg0, bg1, bg2, jitter, amin, amax, tmin,
                         S: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                         TILE_: tl.constexpr, PREC: tl.constexpr, PB: tl.constexpr, STORE_ALPHA: tl.constexpr,
                         COLOR_UV: tl.constexpr):
        # each program handles PB of the tile's TILE_*TILE_ pixels (pixels are independent), so the
        # per-program working set fits in on-chip memory
        NSUB: tl.constexpr = (TILE_ * TILE_) // PB
        tile = tl.program_id(0) // NSUB
        pix = (tl.program_id(0) % NSUB) * PB + tl.arange(0, PB)
        px = (tile % ntx) * TILE_ + pix % TILE_
        py = (tile // ntx) * TILE_ + pix // TILE_
        valid = (px < W) & (py < Hh)
        dx, dy, dz = _pixel_ray(px, py, C00, C01, C02, C10, C11, C12, C20, C21, C22, fx, fy, W, Hh)
        start = tl.load(ranges_ptr + tile)
        end = tl.load(ranges_ptr + tile + 1)
        T = tl.full((PB,), 1.0, tl.float32)
        acc0 = tl.zeros((PB,), tl.float32); acc1 = tl.zeros((PB,), tl.float32); acc2 = tl.zeros((PB,), tl.float32)
        done = ~valid
        last = tl.zeros((PB,), tl.int32)
        for i in range(start, end):
            n_active = tl.sum((~done).to(tl.int32))
            if n_active > 0:
                pid = tl.load(tprims_ptr + i)
                (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22, s0, s1, s2, rho,
                 w1u, w1v, b1, A, cb, c0, c1, c2) = _prim_params(
                    pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, A_ptr, c_ptr, col_ptr, H, K)
                ol0, ol1, ol2, dl0, dl1, dl2, t0, t1 = _ray_box(cx, cy, cz, dx, dy, dz, mu0, mu1, mu2,
                                                                R00, R01, R02, R10, R11, R12, R20, R21, R22,
                                                                s0, s1, s2)
                hit = (t1 > t0) & ~done
                tau = tl.zeros((PB,), tl.float32)
                # colour head: density-weighted mean of h(u,v) @ Wc along the segment (0 when off)
                den = tl.zeros((PB,), tl.float32)
                n0 = tl.zeros((PB,), tl.float32); n1 = tl.zeros((PB,), tl.float32); n2 = tl.zeros((PB,), tl.float32)
                if tl.sum(hit.to(tl.int32)) > 0:
                    dt = (t1 - t0) / S
                    if COLOR_UV:
                        hh_ = tl.arange(0, H)
                        wc0 = tl.load(cw_ptr + pid * H * 3 + hh_ * 3 + 0)
                        wc1 = tl.load(cw_ptr + pid * H * 3 + hh_ * 3 + 1)
                        wc2 = tl.load(cw_ptr + pid * H * 3 + hh_ * 3 + 2)
                    for si in tl.static_range(S):
                        t = t0 + (t1 - t0) * ((si + 0.5 + jitter) / S)
                        hu = (ol0 + t * dl0) / (3.0 * s0)
                        hv = (ol1 + t * dl1) / (3.0 * s1)
                        hw = (ol2 + t * dl2) / (3.0 * s2)
                        (inside, g, h, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _sample_sigma(
                            hu, hv, hw, hit, s2, rho, w1u, w1v, b1, A, cb, K, PREC)
                        tau += sigma * dt
                        if COLOR_UV:
                            den += sigma
                            n0 += sigma * tl.sum(h * wc0[None, :], 1)
                            n1 += sigma * tl.sum(h * wc1[None, :], 1)
                            n2 += sigma * tl.sum(h * wc2[None, :], 1)
                cb0 = tl.where(den > 0.0, n0 / den, 0.0)
                cb1 = tl.where(den > 0.0, n1 / den, 0.0)
                cb2 = tl.where(den > 0.0, n2 / den, 0.0)
                alpha = tl.minimum(1.0 - tl.exp(-tau), amax)
                alpha = tl.where(hit & (alpha >= amin), alpha, 0.0)
                test_T = T * (1.0 - alpha)
                stop = (alpha > 0.0) & (test_T < tmin) & ~done
                done = done | stop
                use = (alpha > 0.0) & ~done
                w = tl.where(use, T * alpha, 0.0)
                if STORE_ALPHA:
                    # alpha of every composited (entry, pixel) pair, 0 where not composited: the input of
                    # the backward (pairs with alpha = 0 get no gradient)
                    tl.store(abuf_ptr + i * (TILE_ * TILE_) + pix, tl.where(use, alpha, 0.0), mask=valid)
                    if COLOR_UV:
                        cbo = cbuf_ptr + (i * (TILE_ * TILE_) + pix) * 3
                        tl.store(cbo + 0, tl.where(use, cb0, 0.0), mask=valid)
                        tl.store(cbo + 1, tl.where(use, cb1, 0.0), mask=valid)
                        tl.store(cbo + 2, tl.where(use, cb2, 0.0), mask=valid)
                acc0 += w * (c0 + cb0); acc1 += w * (c1 + cb1); acc2 += w * (c2 + cb2)
                T = tl.where(use, test_T, T)
                last = tl.where(~done, (i - start + 1).to(tl.int32), last)
        off = py * W + px
        tl.store(out_ptr + 0 * W * Hh + off, acc0 + T * bg0, mask=valid)
        tl.store(out_ptr + 1 * W * Hh + off, acc1 + T * bg1, mask=valid)
        tl.store(out_ptr + 2 * W * Hh + off, acc2 + T * bg2, mask=valid)
        tl.store(tfin_ptr + off, T, mask=valid)
        tl.store(last_ptr + off, last, mask=valid)

    # ---------------------------------------------------------------- backward
    # Only 3-6% of (pixel, tile entry) pairs are composited on trained Lego models, so the backward first
    # finds them and then spends the expensive per-sample network gradients on those pairs only:
    #   1. _tile_dtau_kernel  (per tile, back to front, no network): from the per-pair alpha stored by the
    #      forward, dL/dalpha by the 3DGS recursion, colour gradients, and dL/dtau per pair (in place)
    #   2. _compact_pairs (PyTorch): keep pairs with dL/dtau != 0, sort by primitive, cut into chunks
    #   3. _prim_grad_kernel  (one program per chunk = one primitive or part of one): per-sample
    #      gradients (eqs. B1-B7) of the chunk's pairs, BP at a time, summed in registers, added to global
    #      memory once per chunk.
    # (Until 2026-12-04 a single kernel did all of this per tile with ~850 atomics per (block, primitive):
    # 5-6x slower, see docs/kernels.md section 8.)

    @triton.jit
    def _tile_dtau_kernel(ranges_ptr, tprims_ptr, gout_ptr, tfin_ptr, last_ptr, abuf_ptr, cbuf_ptr, col_ptr, gcol_ptr,
                          W, Hh, ntx, bg0, bg1, bg2, amax, TILE_: tl.constexpr, PB: tl.constexpr,
                          COLOR_UV: tl.constexpr):
        NSUB: tl.constexpr = (TILE_ * TILE_) // PB
        tile = tl.program_id(0) // NSUB
        pix = (tl.program_id(0) % NSUB) * PB + tl.arange(0, PB)
        px = (tile % ntx) * TILE_ + pix % TILE_
        py = (tile // ntx) * TILE_ + pix // TILE_
        valid = (px < W) & (py < Hh)
        off = py * W + px
        start = tl.load(ranges_ptr + tile)
        g0 = tl.load(gout_ptr + 0 * W * Hh + off, mask=valid, other=0.0)
        g1 = tl.load(gout_ptr + 1 * W * Hh + off, mask=valid, other=0.0)
        g2 = tl.load(gout_ptr + 2 * W * Hh + off, mask=valid, other=0.0)
        T_fin = tl.load(tfin_ptr + off, mask=valid, other=1.0)
        last = tl.load(last_ptr + off, mask=valid, other=0)
        bg_dot = bg0 * g0 + bg1 * g1 + bg2 * g2
        T = T_fin
        ar0 = tl.zeros((PB,), tl.float32); ar1 = tl.zeros((PB,), tl.float32); ar2 = tl.zeros((PB,), tl.float32)
        la = tl.zeros((PB,), tl.float32)
        lc0 = tl.zeros((PB,), tl.float32); lc1 = tl.zeros((PB,), tl.float32); lc2 = tl.zeros((PB,), tl.float32)
        n = tl.max(last)                     # entries at or after every pixel's stop have alpha = 0
        for j in range(0, n):
            i = start + n - 1 - j
            ap = abuf_ptr + i * (TILE_ * TILE_) + pix
            alpha = tl.load(ap, mask=valid, other=0.0)
            used = alpha > 0.0
            if tl.sum(used.to(tl.int32)) > 0:
                pid = tl.load(tprims_ptr + i)
                c0 = tl.load(col_ptr + pid * 3 + 0); c1 = tl.load(col_ptr + pid * 3 + 1); c2 = tl.load(col_ptr + pid * 3 + 2)
                if COLOR_UV:                     # per-pair colour = SH colour + colour-head mean
                    cbo = cbuf_ptr + (i * (TILE_ * TILE_) + pix) * 3
                    c0 = c0 + tl.load(cbo + 0, mask=valid, other=0.0)
                    c1 = c1 + tl.load(cbo + 1, mask=valid, other=0.0)
                    c2 = c2 + tl.load(cbo + 2, mask=valid, other=0.0)
                # 3DGS: recover each layer's transmittance from the final one, accumulate the colour behind
                T = tl.where(used, T / (1.0 - alpha), T)
                ar0 = tl.where(used, la * lc0 + (1.0 - la) * ar0, ar0)
                ar1 = tl.where(used, la * lc1 + (1.0 - la) * ar1, ar1)
                ar2 = tl.where(used, la * lc2 + (1.0 - la) * ar2, ar2)
                dalpha = ((c0 - ar0) * g0 + (c1 - ar1) * g1 + (c2 - ar2) * g2) * T
                dalpha += -T_fin / (1.0 - alpha) * bg_dot
                wcol = tl.where(used, alpha * T, 0.0)
                tl.atomic_add(gcol_ptr + pid * 3 + 0, tl.sum(wcol * g0))
                tl.atomic_add(gcol_ptr + pid * 3 + 1, tl.sum(wcol * g1))
                tl.atomic_add(gcol_ptr + pid * 3 + 2, tl.sum(wcol * g2))
                if COLOR_UV:                     # dL/d(pair colour), in place, for _prim_grad_kernel
                    tl.store(cbo + 0, wcol * g0, mask=valid)
                    tl.store(cbo + 1, wcol * g1, mask=valid)
                    tl.store(cbo + 2, wcol * g2, mask=valid)
                la = tl.where(used, alpha, la)
                lc0 = tl.where(used, c0, lc0); lc1 = tl.where(used, c1, lc1); lc2 = tl.where(used, c2, lc2)
                # alpha = min(amax, 1 - exp(-tau)): d alpha / d tau = 1 - alpha below the clamp, else 0
                tl.store(ap, tl.where(used & (alpha < amax), dalpha * (1.0 - alpha), 0.0), mask=valid)

    @triton.jit
    def _prim_grad_kernel(chunk_prim_ptr, chunk_start_ptr, chunk_end_ptr, pair_tile_ptr, pair_pix_ptr, pair_dtau_ptr,
                          pair_gc_ptr,
                          mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, A_ptr, c_ptr, col_ptr, cw_ptr,
                          gmu_ptr, gR_ptr, gs_ptr, grho_ptr, gw1_ptr, gb1_ptr, gA_ptr, gc_ptr, gcw_ptr,
                          cx, cy, cz, C00, C01, C02, C10, C11, C12, C20, C21, C22, fx, fy, W, Hh, ntx, jitter,
                          S: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                          TILE_: tl.constexpr, PREC: tl.constexpr, BP: tl.constexpr, COLOR_UV: tl.constexpr):
        ch = tl.program_id(0)
        pid = tl.load(chunk_prim_ptr + ch)
        a_ = tl.load(chunk_start_ptr + ch)
        b_ = tl.load(chunk_end_ptr + ch)
        hh = tl.arange(0, H); kk = tl.arange(0, K)
        (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22, s0, s1, s2, rho,
         w1u, w1v, b1, A, cb, c0, c1, c2) = _prim_params(
            pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, A_ptr, c_ptr, col_ptr, H, K)
        At = tl.trans(A)
        a_mu0 = tl.sum(tl.zeros((BP,), tl.float32)); a_mu1 = a_mu0; a_mu2 = a_mu0
        a_R00 = a_mu0; a_R01 = a_mu0; a_R02 = a_mu0
        a_R10 = a_mu0; a_R11 = a_mu0; a_R12 = a_mu0
        a_R20 = a_mu0; a_R21 = a_mu0; a_R22 = a_mu0
        a_s0 = a_mu0; a_s1 = a_mu0; a_s2 = a_mu0; a_rho = a_mu0
        a_w1u = tl.zeros((H,), tl.float32); a_w1v = tl.zeros((H,), tl.float32)
        a_b1 = tl.zeros((H,), tl.float32)
        a_A = tl.zeros((H, K), tl.float32); a_c = tl.zeros((K,), tl.float32)
        a_wc0 = tl.zeros((H,), tl.float32); a_wc1 = tl.zeros((H,), tl.float32); a_wc2 = tl.zeros((H,), tl.float32)
        if COLOR_UV:
            wc0 = tl.load(cw_ptr + pid * H * 3 + hh * 3 + 0)
            wc1 = tl.load(cw_ptr + pid * H * 3 + hh * 3 + 1)
            wc2 = tl.load(cw_ptr + pid * H * 3 + hh * 3 + 2)
        for blk in range(a_, b_, BP):
            r = blk + tl.arange(0, BP)
            rv = r < b_
            tile = tl.load(pair_tile_ptr + r, mask=rv, other=0)
            pix = tl.load(pair_pix_ptr + r, mask=rv, other=0)
            dtau = tl.load(pair_dtau_ptr + r, mask=rv, other=0.0)
            px = (tile % ntx) * TILE_ + pix % TILE_
            py = (tile // ntx) * TILE_ + pix // TILE_
            dx, dy, dz = _pixel_ray(px, py, C00, C01, C02, C10, C11, C12, C20, C21, C22, fx, fy, W, Hh)
            ol0, ol1, ol2, dl0, dl1, dl2, t0, t1 = _ray_box(cx, cy, cz, dx, dy, dz, mu0, mu1, mu2,
                                                            R00, R01, R02, R10, R11, R12, R20, R21, R22,
                                                            s0, s1, s2)
            used = rv & (t1 > t0)
            dt = (t1 - t0) / S
            gc0 = tl.zeros((BP,), tl.float32); gc1 = gc0; gc2 = gc0
            den = tl.zeros((BP,), tl.float32); cm0 = den; cm1 = den; cm2 = den
            if COLOR_UV:
                # dL/d(pair colour), and a first pass for the colour mean cbar = sum sigma dc / sum sigma
                gc0 = tl.load(pair_gc_ptr + r * 3 + 0, mask=rv, other=0.0)
                gc1 = tl.load(pair_gc_ptr + r * 3 + 1, mask=rv, other=0.0)
                gc2 = tl.load(pair_gc_ptr + r * 3 + 2, mask=rv, other=0.0)
                for si in tl.static_range(S):
                    t = t0 + (t1 - t0) * ((si + 0.5 + jitter) / S)
                    (inside, g, h, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _sample_sigma(
                        (ol0 + t * dl0) / (3.0 * s0), (ol1 + t * dl1) / (3.0 * s1), (ol2 + t * dl2) / (3.0 * s2),
                        used, s2, rho, w1u, w1v, b1, A, cb, K, PREC)
                    den += sigma
                    cm0 += sigma * tl.sum(h * wc0[None, :], 1)
                    cm1 += sigma * tl.sum(h * wc1[None, :], 1)
                    cm2 += sigma * tl.sum(h * wc2[None, :], 1)
                den = tl.where(den > 0.0, den, 1.0)
                cm0 = cm0 / den; cm1 = cm1 / den; cm2 = cm2 / den
            for si in tl.static_range(S):
                t = t0 + (t1 - t0) * ((si + 0.5 + jitter) / S)
                hu = (ol0 + t * dl0) / (3.0 * s0)
                hv = (ol1 + t * dl1) / (3.0 * s1)
                hw = (ol2 + t * dl2) / (3.0 * s2)
                (inside, g, h, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _sample_sigma(
                    hu, hv, hw, used, s2, rho, w1u, w1v, b1, A, cb, K, PREC)
                # B7-B6: sigma = rho g p / cell; sigma enters tau and (colour head) the weights sigma / den
                gsig = dtau * dt
                gh_c = tl.zeros((BP, H), tl.float32)
                if COLOR_UV:
                    dc0 = tl.sum(h * wc0[None, :], 1); dc1 = tl.sum(h * wc1[None, :], 1); dc2 = tl.sum(h * wc2[None, :], 1)
                    gsig += (gc0 * (dc0 - cm0) + gc1 * (dc1 - cm1) + gc2 * (dc2 - cm2)) / den
                    wgt = sigma / den
                    gd0 = wgt * gc0; gd1 = wgt * gc1; gd2 = wgt * gc2         # dL/d(dc_s)
                    a_wc0 += tl.sum(h * gd0[:, None], 0)
                    a_wc1 += tl.sum(h * gd1[:, None], 0)
                    a_wc2 += tl.sum(h * gd2[:, None], 0)
                    gh_c = gd0[:, None] * wc0[None, :] + gd1[:, None] * wc1[None, :] + gd2[:, None] * wc2[None, :]
                gsig = tl.where(inside, gsig, 0.0)
                a_rho += tl.sum(gsig * g * p / cell)
                gg = gsig * rho * p / cell
                gp = gsig * rho * g / cell
                a_s2 += tl.sum(-gsig * sigma / s2)
                # B5-B4: linear interpolation in the K-bin pmf, softmax
                gP = tl.where(sel0, (gp * (1.0 - a))[:, None], 0.0) + tl.where(sel1, (gp * a)[:, None], 0.0)
                ghw = tl.where(tl.abs(hw) < 1.0, gp * (P1 - P0) * (0.5 * (K - 1)), 0.0)
                gl = P * (gP - tl.sum(P * gP, 1)[:, None])                     # dL/dlogits (BP, K)
                # B3-B2: logits = h A + c, h = tanh(W1 (u, v) + b1)
                a_A += tl.dot(tl.trans(h), gl, input_precision=PREC)
                a_c += tl.sum(gl, 0)
                gh = tl.dot(gl, At, input_precision=PREC) + gh_c
                gz = gh * (1.0 - h * h)
                a_w1u += tl.sum(gz * hu[:, None], 0)
                a_w1v += tl.sum(gz * hv[:, None], 0)
                a_b1 += tl.sum(gz, 0)
                # B1: local normalised coords -> centre, rotation, scales (the sample point is a constant)
                ghu = tl.sum(gz * w1u[None, :], 1) - 9.0 * hu * g * gg
                ghv = tl.sum(gz * w1v[None, :], 1) - 9.0 * hv * g * gg
                gl0 = ghu / (3.0 * s0); gl1 = ghv / (3.0 * s1); gl2 = ghw / (3.0 * s2)
                a_s0 += tl.sum(-ghu * hu / s0)
                a_s1 += tl.sum(-ghv * hv / s1)
                a_s2 += tl.sum(-ghw * hw / s2)
                d0 = cx + t * dx - mu0; d1 = cy + t * dy - mu1; d2 = cz + t * dz - mu2
                a_R00 += tl.sum(d0 * gl0); a_R01 += tl.sum(d0 * gl1); a_R02 += tl.sum(d0 * gl2)
                a_R10 += tl.sum(d1 * gl0); a_R11 += tl.sum(d1 * gl1); a_R12 += tl.sum(d1 * gl2)
                a_R20 += tl.sum(d2 * gl0); a_R21 += tl.sum(d2 * gl1); a_R22 += tl.sum(d2 * gl2)
                a_mu0 += tl.sum(-(R00 * gl0 + R01 * gl1 + R02 * gl2))
                a_mu1 += tl.sum(-(R10 * gl0 + R11 * gl1 + R12 * gl2))
                a_mu2 += tl.sum(-(R20 * gl0 + R21 * gl1 + R22 * gl2))
        tl.atomic_add(gmu_ptr + pid * 3 + 0, a_mu0)
        tl.atomic_add(gmu_ptr + pid * 3 + 1, a_mu1)
        tl.atomic_add(gmu_ptr + pid * 3 + 2, a_mu2)
        Rb = gR_ptr + pid * 9
        tl.atomic_add(Rb + 0, a_R00); tl.atomic_add(Rb + 1, a_R01); tl.atomic_add(Rb + 2, a_R02)
        tl.atomic_add(Rb + 3, a_R10); tl.atomic_add(Rb + 4, a_R11); tl.atomic_add(Rb + 5, a_R12)
        tl.atomic_add(Rb + 6, a_R20); tl.atomic_add(Rb + 7, a_R21); tl.atomic_add(Rb + 8, a_R22)
        tl.atomic_add(gs_ptr + pid * 3 + 0, a_s0)
        tl.atomic_add(gs_ptr + pid * 3 + 1, a_s1)
        tl.atomic_add(gs_ptr + pid * 3 + 2, a_s2)
        tl.atomic_add(grho_ptr + pid, a_rho)
        tl.atomic_add(gw1_ptr + pid * 2 * H + hh, a_w1u)
        tl.atomic_add(gw1_ptr + pid * 2 * H + H + hh, a_w1v)
        tl.atomic_add(gb1_ptr + pid * H + hh, a_b1)
        tl.atomic_add(gA_ptr + pid * H * K + hh[:, None] * K + kk[None, :], a_A)
        tl.atomic_add(gc_ptr + pid * K + kk, a_c)
        if COLOR_UV:
            tl.atomic_add(gcw_ptr + pid * H * 3 + hh * 3 + 0, a_wc0)
            tl.atomic_add(gcw_ptr + pid * H * 3 + hh * 3 + 1, a_wc1)
            tl.atomic_add(gcw_ptr + pid * H * 3 + hh * 3 + 2, a_wc2)


PB_DTAU = 64                # pixels per program of _tile_dtau_kernel
BP_PAIRS = 32               # pairs per inner block of _prim_grad_kernel
CHUNK = 512                 # max pairs per _prim_grad_kernel program (bounds the work of one program)


def _compact_pairs(dtau_buf, tile_prims, ranges, gc_buf=None):
    """Pairs (tile entry, pixel) with a gradient (dL/dtau != 0, or dL/dcolour != 0 with the colour head),
    sorted by primitive, cut into chunks of <= CHUNK."""
    keep = dtau_buf != 0
    if gc_buf is not None:
        keep |= (gc_buf.view(-1, 3) != 0).any(1)
    nz = keep.nonzero().squeeze(1)
    entry = nz // NPIX
    prim = tile_prims[entry]
    order = torch.argsort(prim, stable=True)
    nz, entry, prim = nz[order], entry[order], prim[order]
    pair_pix = (nz % NPIX).to(torch.int32)
    pair_tile = (torch.searchsorted(ranges, entry, right=True) - 1).to(torch.int32)
    pair_dtau = dtau_buf[nz].contiguous()
    uprim, cnt = torch.unique_consecutive(prim, return_counts=True)
    nch = (cnt + CHUNK - 1) // CHUNK
    run_start = torch.cumsum(cnt, 0) - cnt
    k = torch.arange(int(nch.sum()), device=nz.device) - torch.repeat_interleave(torch.cumsum(nch, 0) - nch, nch)
    chunk_start = run_start.repeat_interleave(nch) + k * CHUNK
    chunk_end = torch.minimum(chunk_start + CHUNK, (run_start + cnt).repeat_interleave(nch))
    pair_gc = gc_buf.view(-1, 3)[nz].contiguous() if gc_buf is not None else pair_dtau
    return (uprim.repeat_interleave(nch).contiguous(), chunk_start.contiguous(), chunk_end.contiguous(),
            pair_tile, pair_pix, pair_dtau, pair_gc)


PARAM_NAMES = ("mu", "R", "s", "rho", "w1", "b1", "A", "c", "color", "cw")


class _RenderTiles(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tile_prims, ranges, cam_args, bg, samples, jitter, precision, want_grad, *params):
        (cx, cy, cz, C, fx, fy, W, Hh, ntx, nty) = cam_args
        H, K = params[6].shape[1], params[6].shape[2]
        p = [t.detach().float().contiguous() for t in params]
        out = torch.empty(3, Hh, W, device=bg.device)
        tfin = torch.empty(Hh, W, device=bg.device)
        last = torch.empty(Hh, W, device=bg.device, dtype=torch.int32)
        bgl = tuple(float(x) for x in bg.tolist())
        cargs = (cx, cy, cz, *[float(x) for x in C.reshape(-1).tolist()], fx, fy, W, Hh, ntx)
        rules = (float(ALPHA_MIN), float(ALPHA_MAX), float(T_MIN))
        # every composited pair's alpha (entries x 256 floats) for the backward; not stored when no
        # gradient will be taken (want_grad: autograd enabled and some parameter requires grad)
        color_uv = p[9].dim() == 3
        abuf = torch.zeros(int(ranges[-1]) * NPIX if want_grad else 1, device=bg.device)
        # colour-head mean per composited pair (entries x 256 x 3), then its gradient (in place)
        cbuf = torch.zeros(int(ranges[-1]) * NPIX * 3 if (want_grad and color_uv) else 1, device=bg.device)
        _tile_fwd_kernel[(ntx * nty * (NPIX // PB_FWD),)](ranges, tile_prims, out, tfin, last, abuf, cbuf, *p,
                                                         *cargs, *bgl, float(jitter), *rules, S=samples, H=H, K=K,
                                                         TILE_=TILE, PREC=precision, PB=PB_FWD,
                                                         STORE_ALPHA=want_grad, COLOR_UV=color_uv, num_warps=4)
        ctx.save_for_backward(tile_prims, ranges, tfin, last, abuf, cbuf, *p)
        ctx.meta = (cargs, bgl, float(jitter), rules, samples, precision, H, K, ntx * nty, color_uv)
        return out

    @staticmethod
    def backward(ctx, gout):
        tile_prims, ranges, tfin, last, abuf, cbuf, *p = ctx.saved_tensors
        cargs, bgl, jitter, rules, samples, precision, H, K, ntiles, color_uv = ctx.meta
        W, Hh, ntx = cargs[14], cargs[15], cargs[16]
        grads = [torch.zeros_like(t) for t in p]
        gout = gout.contiguous().float()
        # 1. dL/dtau per composited pair (in place in abuf) and the colour gradients
        _tile_dtau_kernel[(ntiles * (NPIX // PB_DTAU),)](ranges, tile_prims, gout, tfin, last, abuf, cbuf, p[8],
                                                       grads[8], W, Hh, ntx, *bgl, rules[1], TILE_=TILE, PB=PB_DTAU,
                                                       COLOR_UV=color_uv, num_warps=2)
        # 2. compaction; 3. per-primitive gradients of geometry, opacity and network parameters
        (chunk_prim, chunk_start, chunk_end, pair_tile, pair_pix, pair_dtau,
         pair_gc) = _compact_pairs(abuf, tile_prims, ranges, cbuf if color_uv else None)
        if chunk_prim.numel():
            _prim_grad_kernel[(chunk_prim.numel(),)](chunk_prim, chunk_start, chunk_end, pair_tile, pair_pix, pair_dtau,
                                                     pair_gc, *p, *grads[:8], grads[9], *cargs, jitter, S=samples,
                                                     H=H, K=K, TILE_=TILE, PREC=precision, BP=BP_PAIRS,
                                                     COLOR_UV=color_uv, num_warps=4)
        return (None,) * 8 + tuple(grads)


def render_tiles_triton(prim, tile_prims, ranges, tiles_xy, cam, bg, samples=8, jitter=0.0, precision="ieee"):
    """Fused stage-2 renderer. Same inputs and result as render_tiles_torch. Returns (3, H, W)."""
    if not T_MIN > 0:
        # The backward recovers each layer's transmittance as T_final / prod(1 - alpha), as 3DGS does;
        # without the early stop T_final can underflow to 0 in float32 and the gradients break.
        raise ValueError("render_tiles_triton requires T_MIN > 0 (3DGS early stop)")
    if "beta" in prim:
        raise NotImplementedError("learnable 2D profile: CUDA backend only (--backend cuda)")
    ntx, nty = tiles_xy
    c = cam.center.tolist()
    cam_args = (c[0], c[1], c[2], cam.R, float(cam.fx), float(cam.fy), cam.W, cam.H, ntx, nty)
    params = [prim[k] for k in PARAM_NAMES[:-1]]
    params.append(prim["cw"] if "cw" in prim else torch.zeros(1, device=bg.device))   # no colour head: dummy
    want_grad = torch.is_grad_enabled() and any(t.requires_grad for t in params)
    return _RenderTiles.apply(tile_prims, ranges, cam_args, bg, samples, jitter, precision, want_grad, *params)


def render_full(model, cam, bg, samples=8, jitter=0.0, backend="triton", precision="ieee"):
    """Convenience: prepare + render the whole image. Returns (3, H, W)."""
    prim, tile_prims, ranges, tiles_xy = prepare(model, cam)
    fn = render_tiles_triton if backend == "triton" else render_tiles_torch
    kw = dict(precision=precision) if backend == "triton" else {}
    return fn(prim, tile_prims, ranges, tiles_xy, cam, bg, samples, jitter, **kw)


# --------------------------------------------------------------------------------------------
# Inference-only preparation (added 2026-12-11)
# --------------------------------------------------------------------------------------------
# For a trained (fixed) model, everything prepare() computes except the SH colour and the tile lists is
# the same for every view: opacity -> rho, rotations, scales, the per-primitive networks decoded from the
# codes, the k-grid, the folded A / c, the profile exponents, and the 8 world-space box-corner offsets.
# prepare_static() computes them once; prepare_fast() then does only the per-view work, with one sort of
# (tile, depth rank) keys instead of two stable sorts. The result is identical to prepare(): same tensors,
# same tile lists in the same order (checked in scripts/bench_render.py --check).
_CORNER_SIGNS = [[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]


@torch.no_grad()
def prepare_static(model):
    nt = model.nets()
    kg = model.k_grid(nt)
    R, s = model.rotmats(), model.scales()
    st = dict(mu=model.p["xyz"].detach(), R=R.reshape(-1, 9), s=s,
              rho=-torch.log1p(-model.opacities().clamp(max=0.999)).squeeze(-1),
              w1=nt["qw1"], b1=nt["qb1"], w2=nt["qw2"], b2=nt["qb2"], kg=kg)
    st["A"] = torch.bmm(nt["qw2"], kg.transpose(1, 2)).contiguous()
    st["c"] = (torch.bmm(nt["qb2"][:, None, :], kg.transpose(1, 2)).squeeze(1) + _prior(st)).contiguous()
    if getattr(model, "color_uv", False):
        st["cw"] = nt["cw"]
    if getattr(model, "profile", False):
        st["beta"] = model.betas()
    signs = torch.tensor(_CORNER_SIGNS, dtype=torch.float32, device=s.device)
    st["_corner_off"] = torch.einsum("nij,nkj->nki", R, signs[None, :, :] * (3.0 * s)[:, None, :])   # (N,8,3)
    st["_feats"] = torch.cat([model.p["f_dc"], model.sh_rest()], 1).transpose(1, 2).contiguous()
    st["_sh_degree"] = model.active_sh_degree
    return st


@torch.no_grad()
def prepare_fast(static, cam, near=0.01):
    mu = static["mu"]
    N = mu.shape[0]
    prim = {k: v for k, v in static.items() if not k.startswith("_")}
    dirs = mu - cam.center
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    prim["color"] = (eval_sh(static["_sh_degree"], static["_feats"], dirs) + 0.5).clamp_min(0)
    # screen rectangles: same arithmetic as factorized_splat._tile_rects
    pc = (mu[:, None, :] + static["_corner_off"]) @ cam.R + cam.T
    z = pc[..., 2]
    vis = (z > near).any(1)
    straddle = (z <= near).any(1)
    zc = z.clamp_min(near)
    px = cam.fx * pc[..., 0] / zc + cam.W / 2
    py = cam.fy * pc[..., 1] / zc + cam.H / 2
    x0 = torch.where(straddle, torch.zeros_like(px[:, 0]), px.amin(1))
    x1 = torch.where(straddle, torch.full_like(px[:, 0], cam.W), px.amax(1))
    y0 = torch.where(straddle, torch.zeros_like(py[:, 0]), py.amin(1))
    y1 = torch.where(straddle, torch.full_like(py[:, 0], cam.H), py.amax(1))
    ntx, nty = math.ceil(cam.W / TILE), math.ceil(cam.H / TILE)
    tx0 = (x0 / TILE).floor().clamp(min=-1, max=1e6).long().clamp(0, ntx - 1)
    tx1 = (x1 / TILE).floor().clamp(min=-1, max=1e6).long().clamp(0, ntx - 1)
    ty0 = (y0 / TILE).floor().clamp(min=-1, max=1e6).long().clamp(0, nty - 1)
    ty1 = (y1 / TILE).floor().clamp(min=-1, max=1e6).long().clamp(0, nty - 1)
    prim["radii"] = torch.where(vis, 0.5 * torch.maximum(x1 - x0, y1 - y0), torch.zeros_like(x0))
    keep = vis & (tx0 <= tx1) & (ty0 <= ty1)
    pid = keep.nonzero().squeeze(-1)
    tx0, tx1, ty0, ty1 = tx0[pid], tx1[pid], ty0[pid], ty1[pid]
    w, h = tx1 - tx0 + 1, ty1 - ty0 + 1
    cnt = w * h
    total = int(cnt.sum())
    tp = pid.repeat_interleave(cnt, output_size=total)
    k = torch.arange(total, device=mu.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt,
                                                                        output_size=total)
    ww = w.repeat_interleave(cnt, output_size=total)
    tile = (ty0.repeat_interleave(cnt, output_size=total) + k // ww) * ntx + \
        tx0.repeat_interleave(cnt, output_size=total) + k % ww
    depth = (mu @ cam.R + cam.T)[:, 2]
    rank = torch.empty(N, dtype=torch.int64, device=mu.device)
    rank[torch.argsort(depth, stable=True)] = torch.arange(N, device=mu.device)
    order = torch.argsort(tile * N + rank[tp])          # keys are unique: (tile, depth rank, ties by index)
    tile_prims = tp[order].contiguous()
    counts = torch.bincount(tile[order], minlength=ntx * nty)
    ranges = torch.zeros(ntx * nty + 1, dtype=torch.int64, device=mu.device)
    ranges[1:] = torch.cumsum(counts, 0)
    return prim, tile_prims, ranges, (ntx, nty)
