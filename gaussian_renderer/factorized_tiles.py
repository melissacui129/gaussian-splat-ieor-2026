"""
Stage-2 renderer for the v2 factorized primitive: the whole tile pipeline in one Triton kernel (forward)
and one (backward), structured like the 3DGS CUDA rasterizer. See docs/kernels.md, section 7.

Pipeline
  prepare()   (PyTorch)  per-primitive tensors, view-dependent colour (SH), and for every 16x16 screen
                         tile the list of primitives whose projected box overlaps it, sorted by the
                         view-space depth of their centre (3DGS ordering).
  forward     (Triton)   one program per tile, 256 pixels at once. For each primitive in the tile's list,
                         front to back: exact ray-box test, S samples inside the box, optical depth
                         tau = dt * sum_s sigma(x_s) (same math as factorized_kernels, eqs. F1-F8),
                         alpha = min(0.99, 1 - exp(-tau)), alpha < 1/255 skipped, and the pixel stops once
                         its transmittance would fall below 1e-4. These are the 3DGS blending rules.
  backward    (Triton)   one program per tile, walking each pixel's list back to front as 3DGS does,
                         recomputing alpha, then the per-sample gradients (eqs. B1-B8) accumulated per
                         primitive and added to global memory with atomics (many tiles share a primitive).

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
PB_BWD = 64                 # pixels per backward program


# --------------------------------------------------------------------------------------------
# Preparation (PyTorch)
# --------------------------------------------------------------------------------------------
def prepare(model, cam):
    """Per-primitive tensors (differentiable) and per-tile depth-sorted primitive lists (constant)."""
    rho = -torch.log1p(-model.opacities().clamp(max=0.999)).squeeze(-1)
    feats = torch.cat([model.p["f_dc"], model.p["f_rest"]], 1).transpose(1, 2)          # (N,3,16)
    dirs = model.p["xyz"] - cam.center
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    color = (eval_sh(model.active_sh_degree, feats, dirs) + 0.5).clamp_min(0)          # (N,3)
    prim = dict(mu=model.p["xyz"], R=model.rotmats().reshape(-1, 9), s=model.scales(), rho=rho,
                w1=model.p["qw1"], b1=model.p["qb1"], w2=model.p["qw2"], b2=model.p["qb2"],
                kg=model.k_grid(), color=color)
    with torch.no_grad():
        ntx, nty = math.ceil(cam.W / TILE), math.ceil(cam.H / TILE)
        vis, tx0, tx1, ty0, ty1, _ = _tile_rects(model, cam)
        tx0, tx1 = tx0.clamp(0, ntx - 1), tx1.clamp(0, ntx - 1)
        ty0, ty1 = ty0.clamp(0, nty - 1), ty1.clamp(0, nty - 1)
        keep = vis & (tx0 <= tx1) & (ty0 <= ty1)
        pid = keep.nonzero().squeeze(-1)
        tx0, tx1, ty0, ty1 = tx0[pid], tx1[pid], ty0[pid], ty1[pid]
        w, h = tx1 - tx0 + 1, ty1 - ty0 + 1
        cnt = w * h
        tp = pid.repeat_interleave(cnt)
        k = torch.arange(int(cnt.sum()), device=pid.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        ww = w.repeat_interleave(cnt)
        tile = (ty0.repeat_interleave(cnt) + k // ww) * ntx + tx0.repeat_interleave(cnt) + k % ww
        depth = (model.p["xyz"] @ cam.R + cam.T)[:, 2]
        order = torch.argsort(depth[tp], stable=True)                  # by depth ...
        tp, tile = tp[order], tile[order]
        order = torch.argsort(tile, stable=True)                       # ... within each tile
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
        if pp.numel():
            tau_hit = optical_depth_torch(ids[ll], x[pp, ll], dt[pp, ll], prim["mu"], prim["R"].view(-1, 3, 3),
                                          prim["s"], prim["rho"], prim["w1"], prim["b1"], prim["w2"],
                                          prim["b2"], prim["kg"], _prior(prim))
            tau = tau.index_put((pp, ll), tau_hit)
        alpha = (1 - torch.exp(-tau)).clamp(max=ALPHA_MAX)
        alpha = torch.where(hit & (alpha >= ALPHA_MIN), alpha, torch.zeros_like(alpha))
        with torch.no_grad():                                          # 3DGS stopping rule
            cp = torch.cumprod(1 - alpha.detach(), 1)
            stop = (cp < T_MIN) & (alpha.detach() > 0)
            first = torch.where(stop.any(1), stop.float().argmax(1), torch.full((NPIX,), L, device=dev))
            use = torch.arange(L, device=dev)[None] < first[:, None]
        a_used = alpha * use
        T = torch.cumprod(torch.cat([torch.ones(NPIX, 1, device=dev), 1 - a_used], 1), 1)
        col = (T[:, :-1, None] * a_used[..., None] * prim["color"][ids][None]).sum(1) + T[:, -1:] * bg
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
if HAVE_TRITON:

    @triton.jit
    def _tanh(z):
        return 2.0 * tl.sigmoid(2.0 * z) - 1.0

    @triton.jit
    def _prim_params(pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, col_ptr,
                     H: tl.constexpr, D: tl.constexpr, K: tl.constexpr):
        hh = tl.arange(0, H)
        dd = tl.arange(0, D)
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
        W2 = tl.load(w2_ptr + pid * H * D + hh[:, None] * D + dd[None, :])                     # (H, D)
        b2 = tl.load(b2_ptr + pid * D + dd)
        KGt = tl.load(kg_ptr + pid * K * D + kk[None, :] * D + dd[:, None])                   # (D, K)
        c0 = tl.load(col_ptr + pid * 3 + 0); c1 = tl.load(col_ptr + pid * 3 + 1); c2 = tl.load(col_ptr + pid * 3 + 2)
        return (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22, s0, s1, s2, rho,
                w1u, w1v, b1, W2, b2, KGt, c0, c1, c2)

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
    def _sample_sigma(hu, hv, hw, valid, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior,
                      K: tl.constexpr, PREC: tl.constexpr):
        """Density at one sample per pixel (rows = pixels), eqs. F2-F7 from local normalised coords."""
        inside = (tl.abs(hu) <= 1.0) & (tl.abs(hv) <= 1.0) & (tl.abs(hw) <= 1.0) & valid
        g = tl.exp(-4.5 * (hu * hu + hv * hv))
        h = _tanh(hu[:, None] * w1u[None, :] + hv[:, None] * w1v[None, :] + b1[None, :])
        q = tl.dot(h, W2, input_precision=PREC) + b2[None, :]
        logits = tl.dot(q, KGt, input_precision=PREC) + prior[None, :]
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
        return inside, g, h, q, P, a, sel0, sel1, P0, P1, p, cell, sigma

    @triton.jit
    def _tile_fwd_kernel(ranges_ptr, tprims_ptr, out_ptr, tfin_ptr, last_ptr,
                         mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, col_ptr, prior_ptr,
                         cx, cy, cz, C00, C01, C02, C10, C11, C12, C20, C21, C22, fx, fy, W, Hh, ntx,
                         bg0, bg1, bg2, jitter, amin, amax, tmin,
                         S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, K: tl.constexpr,
                         TILE_: tl.constexpr, PREC: tl.constexpr, PB: tl.constexpr):
        # each program handles PB of the tile's TILE_*TILE_ pixels (pixels are independent), so the
        # per-program working set fits in on-chip memory
        NSUB: tl.constexpr = (TILE_ * TILE_) // PB
        tile = tl.program_id(0) // NSUB
        NP: tl.constexpr = PB
        pix = (tl.program_id(0) % NSUB) * PB + tl.arange(0, NP)
        px = (tile % ntx) * TILE_ + pix % TILE_
        py = (tile // ntx) * TILE_ + pix // TILE_
        valid = (px < W) & (py < Hh)
        # camera ray (same as Cam.rays): d = C @ ((px + .5 - W/2)/fx, (py + .5 - H/2)/fy, 1), normalised
        u = (px.to(tl.float32) + 0.5 - W * 0.5) / fx
        v = (py.to(tl.float32) + 0.5 - Hh * 0.5) / fy
        dx = C00 * u + C01 * v + C02
        dy = C10 * u + C11 * v + C12
        dz = C20 * u + C21 * v + C22
        nrm = tl.sqrt(dx * dx + dy * dy + dz * dz)
        dx = dx / nrm; dy = dy / nrm; dz = dz / nrm
        prior = tl.load(prior_ptr + tl.arange(0, K))
        start = tl.load(ranges_ptr + tile)
        end = tl.load(ranges_ptr + tile + 1)
        T = tl.full((NP,), 1.0, tl.float32)
        acc0 = tl.zeros((NP,), tl.float32); acc1 = tl.zeros((NP,), tl.float32); acc2 = tl.zeros((NP,), tl.float32)
        done = ~valid
        last = tl.zeros((NP,), tl.int32)
        for i in range(start, end):
            n_active = tl.sum((~done).to(tl.int32))
            if n_active > 0:
                pid = tl.load(tprims_ptr + i)
                (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22, s0, s1, s2, rho,
                 w1u, w1v, b1, W2, b2, KGt, c0, c1, c2) = _prim_params(
                    pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, col_ptr, H, D, K)
                ol0, ol1, ol2, dl0, dl1, dl2, t0, t1 = _ray_box(cx, cy, cz, dx, dy, dz, mu0, mu1, mu2,
                                                                R00, R01, R02, R10, R11, R12, R20, R21, R22,
                                                                s0, s1, s2)
                hit = (t1 > t0) & ~done
                tau = tl.zeros((NP,), tl.float32)
                if tl.sum(hit.to(tl.int32)) > 0:
                    dt = (t1 - t0) / S
                    for si in tl.static_range(S):
                        t = t0 + (t1 - t0) * ((si + 0.5 + jitter) / S)
                        hu = (ol0 + t * dl0) / (3.0 * s0)
                        hv = (ol1 + t * dl1) / (3.0 * s1)
                        hw = (ol2 + t * dl2) / (3.0 * s2)
                        (inside, g, h, q, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _sample_sigma(
                            hu, hv, hw, hit, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior, K, PREC)
                        tau += sigma * dt
                alpha = tl.minimum(1.0 - tl.exp(-tau), amax)
                alpha = tl.where(hit & (alpha >= amin), alpha, 0.0)
                test_T = T * (1.0 - alpha)
                stop = (alpha > 0.0) & (test_T < tmin) & ~done
                done = done | stop
                use = (alpha > 0.0) & ~done
                w = tl.where(use, T * alpha, 0.0)
                acc0 += w * c0; acc1 += w * c1; acc2 += w * c2
                T = tl.where(use, test_T, T)
                last = tl.where(~done, (i - start + 1).to(tl.int32), last)
        off = py * W + px
        tl.store(out_ptr + 0 * W * Hh + off, acc0 + T * bg0, mask=valid)
        tl.store(out_ptr + 1 * W * Hh + off, acc1 + T * bg1, mask=valid)
        tl.store(out_ptr + 2 * W * Hh + off, acc2 + T * bg2, mask=valid)
        tl.store(tfin_ptr + off, T, mask=valid)
        tl.store(last_ptr + off, last, mask=valid)

    @triton.jit
    def _tile_bwd_kernel(ranges_ptr, tprims_ptr, gout_ptr, tfin_ptr, last_ptr,
                         mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, col_ptr, prior_ptr,
                         gmu_ptr, gR_ptr, gs_ptr, grho_ptr, gw1_ptr, gb1_ptr, gw2_ptr, gb2_ptr, gkg_ptr, gcol_ptr,
                         cx, cy, cz, C00, C01, C02, C10, C11, C12, C20, C21, C22, fx, fy, W, Hh, ntx,
                         bg0, bg1, bg2, jitter, amin, amax, tmin,
                         S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, K: tl.constexpr,
                         TILE_: tl.constexpr, PREC: tl.constexpr, PB: tl.constexpr):
        # each program handles PB of the tile's TILE_*TILE_ pixels (pixels are independent), so the
        # per-program working set fits in on-chip memory
        NSUB: tl.constexpr = (TILE_ * TILE_) // PB
        tile = tl.program_id(0) // NSUB
        NP: tl.constexpr = PB
        pix = (tl.program_id(0) % NSUB) * PB + tl.arange(0, NP)
        px = (tile % ntx) * TILE_ + pix % TILE_
        py = (tile // ntx) * TILE_ + pix // TILE_
        valid = (px < W) & (py < Hh)
        u = (px.to(tl.float32) + 0.5 - W * 0.5) / fx
        v = (py.to(tl.float32) + 0.5 - Hh * 0.5) / fy
        dx = C00 * u + C01 * v + C02
        dy = C10 * u + C11 * v + C12
        dz = C20 * u + C21 * v + C22
        nrm = tl.sqrt(dx * dx + dy * dy + dz * dz)
        dx = dx / nrm; dy = dy / nrm; dz = dz / nrm
        hh = tl.arange(0, H); dd = tl.arange(0, D); kk = tl.arange(0, K)
        prior = tl.load(prior_ptr + kk)
        start = tl.load(ranges_ptr + tile)
        end = tl.load(ranges_ptr + tile + 1)
        off = py * W + px
        g0 = tl.load(gout_ptr + 0 * W * Hh + off, mask=valid, other=0.0)
        g1 = tl.load(gout_ptr + 1 * W * Hh + off, mask=valid, other=0.0)
        g2 = tl.load(gout_ptr + 2 * W * Hh + off, mask=valid, other=0.0)
        T_fin = tl.load(tfin_ptr + off, mask=valid, other=1.0)
        last = tl.load(last_ptr + off, mask=valid, other=0)
        bg_dot = bg0 * g0 + bg1 * g1 + bg2 * g2
        T = T_fin
        ar0 = tl.zeros((NP,), tl.float32); ar1 = tl.zeros((NP,), tl.float32); ar2 = tl.zeros((NP,), tl.float32)
        la = tl.zeros((NP,), tl.float32)
        lc0 = tl.zeros((NP,), tl.float32); lc1 = tl.zeros((NP,), tl.float32); lc2 = tl.zeros((NP,), tl.float32)
        n = end - start
        for j in range(0, n):
            i = end - 1 - j
            inrange = valid & ((i - start) < last)
            if tl.sum(inrange.to(tl.int32)) > 0:
                pid = tl.load(tprims_ptr + i)
                (mu0, mu1, mu2, R00, R01, R02, R10, R11, R12, R20, R21, R22, s0, s1, s2, rho,
                 w1u, w1v, b1, W2, b2, KGt, c0, c1, c2) = _prim_params(
                    pid, mu_ptr, R_ptr, s_ptr, rho_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, kg_ptr, col_ptr, H, D, K)
                ol0, ol1, ol2, dl0, dl1, dl2, t0, t1 = _ray_box(cx, cy, cz, dx, dy, dz, mu0, mu1, mu2,
                                                                R00, R01, R02, R10, R11, R12, R20, R21, R22,
                                                                s0, s1, s2)
                hit = (t1 > t0) & inrange
                if tl.sum(hit.to(tl.int32)) > 0:
                    dt = (t1 - t0) / S
                    # pass 1: recompute tau -> alpha
                    tau = tl.zeros((NP,), tl.float32)
                    for si in tl.static_range(S):
                        t = t0 + (t1 - t0) * ((si + 0.5 + jitter) / S)
                        (inside, g, h, q, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _sample_sigma(
                            (ol0 + t * dl0) / (3.0 * s0), (ol1 + t * dl1) / (3.0 * s1), (ol2 + t * dl2) / (3.0 * s2),
                            hit, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior, K, PREC)
                        tau += sigma * dt
                    raw = 1.0 - tl.exp(-tau)
                    alpha = tl.minimum(raw, amax)
                    used = hit & (alpha >= amin)
                    alpha = tl.where(used, alpha, 0.0)
                    # 3DGS back-to-front compositing gradient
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
                    la = tl.where(used, alpha, la)
                    lc0 = tl.where(used, c0, lc0); lc1 = tl.where(used, c1, lc1); lc2 = tl.where(used, c2, lc2)
                    # alpha = min(0.99, 1 - exp(-tau)): d alpha / d tau = 1 - raw when not clamped
                    dtau = tl.where(used & (raw < amax), dalpha * (1.0 - raw), 0.0)
                    # pass 2: per-sample gradients (eqs. B7-B1), accumulated over the tile's pixels
                    a_mu0 = tl.sum(tl.zeros((NP,), tl.float32)); a_mu1 = a_mu0; a_mu2 = a_mu0
                    a_R00 = a_mu0; a_R01 = a_mu0; a_R02 = a_mu0
                    a_R10 = a_mu0; a_R11 = a_mu0; a_R12 = a_mu0
                    a_R20 = a_mu0; a_R21 = a_mu0; a_R22 = a_mu0
                    a_s0 = a_mu0; a_s1 = a_mu0; a_s2 = a_mu0; a_rho = a_mu0
                    a_w1u = tl.zeros((H,), tl.float32); a_w1v = tl.zeros((H,), tl.float32)
                    a_b1 = tl.zeros((H,), tl.float32)
                    a_W2 = tl.zeros((H, D), tl.float32); a_b2 = tl.zeros((D,), tl.float32)
                    a_KG = tl.zeros((K, D), tl.float32)
                    KG = tl.trans(KGt)
                    W2t = tl.trans(W2)
                    for si in tl.static_range(S):
                        t = t0 + (t1 - t0) * ((si + 0.5 + jitter) / S)
                        hu = (ol0 + t * dl0) / (3.0 * s0)
                        hv = (ol1 + t * dl1) / (3.0 * s1)
                        hw = (ol2 + t * dl2) / (3.0 * s2)
                        (inside, g, h, q, P, a, sel0, sel1, P0, P1, p, cell, sigma) = _sample_sigma(
                            hu, hv, hw, used, s2, rho, w1u, w1v, b1, W2, b2, KGt, prior, K, PREC)
                        gsig = tl.where(inside, dtau * dt, 0.0)
                        a_rho += tl.sum(gsig * g * p / cell)
                        gg = gsig * rho * p / cell
                        gp = gsig * rho * g / cell
                        a_s2 += tl.sum(-gsig * sigma / s2)
                        gP = tl.where(sel0, (gp * (1.0 - a))[:, None], 0.0) + tl.where(sel1, (gp * a)[:, None], 0.0)
                        ghw = tl.where(tl.abs(hw) < 1.0, gp * (P1 - P0) * (0.5 * (K - 1)), 0.0)
                        gl = P * (gP - tl.sum(P * gP, 1)[:, None])
                        gq = tl.dot(gl, KG, input_precision=PREC)
                        a_KG += tl.dot(tl.trans(gl), q, input_precision=PREC)
                        a_W2 += tl.dot(tl.trans(h), gq, input_precision=PREC)
                        a_b2 += tl.sum(gq, 0)
                        gh = tl.dot(gq, W2t, input_precision=PREC)
                        gz = gh * (1.0 - h * h)
                        a_w1u += tl.sum(gz * hu[:, None], 0)
                        a_w1v += tl.sum(gz * hv[:, None], 0)
                        a_b1 += tl.sum(gz, 0)
                        ghu = tl.sum(gz * w1u[None, :], 1) - 9.0 * hu * g * gg
                        ghv = tl.sum(gz * w1v[None, :], 1) - 9.0 * hv * g * gg
                        gl0 = ghu / (3.0 * s0); gl1 = ghv / (3.0 * s1); gl2 = ghw / (3.0 * s2)
                        a_s0 += tl.sum(-ghu * hu / s0)
                        a_s1 += tl.sum(-ghv * hv / s1)
                        a_s2 += tl.sum(-ghw * hw / s2)
                        # sample point x = o + t d is a constant; d_a = x_a - mu_a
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
                    tl.atomic_add(gw2_ptr + pid * H * D + hh[:, None] * D + dd[None, :], a_W2)
                    tl.atomic_add(gb2_ptr + pid * D + dd, a_b2)
                    tl.atomic_add(gkg_ptr + pid * K * D + kk[:, None] * D + dd[None, :], a_KG)


PARAM_NAMES = ("mu", "R", "s", "rho", "w1", "b1", "w2", "b2", "kg", "color")


class _RenderTiles(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tile_prims, ranges, cam_args, bg, prior, samples, jitter, precision, *params):
        (cx, cy, cz, C, fx, fy, W, Hh, ntx, nty) = cam_args
        H, D, K = params[6].shape[1], params[6].shape[2], params[8].shape[1]
        p = [t.detach().float().contiguous() for t in params]
        out = torch.empty(3, Hh, W, device=bg.device)
        tfin = torch.empty(Hh, W, device=bg.device)
        last = torch.empty(Hh, W, device=bg.device, dtype=torch.int32)
        bgl = [float(x) for x in bg.tolist()]
        cargs = (cx, cy, cz, *[float(x) for x in C.reshape(-1).tolist()], fx, fy, W, Hh, ntx, *bgl, float(jitter),
                 float(ALPHA_MIN), float(ALPHA_MAX), float(T_MIN))
        _tile_fwd_kernel[(ntx * nty * (NPIX // PB_FWD),)](ranges, tile_prims, out, tfin, last, *p, prior, *cargs,
                                       S=samples, H=H, D=D, K=K, TILE_=TILE, PREC=precision, PB=PB_FWD,
                                       num_warps=4)
        ctx.save_for_backward(tile_prims, ranges, tfin, last, prior, *p)
        ctx.meta = (cargs, samples, precision, H, D, K, ntx * nty)
        return out

    @staticmethod
    def backward(ctx, gout):
        tile_prims, ranges, tfin, last, prior, *p = ctx.saved_tensors
        cargs, samples, precision, H, D, K, ntiles = ctx.meta
        grads = [torch.zeros_like(t) for t in p]
        _tile_bwd_kernel[(ntiles * (NPIX // PB_BWD),)](ranges, tile_prims, gout.contiguous().float(), tfin, last,
                                    *p, prior, *grads, *cargs, S=samples, H=H, D=D, K=K, TILE_=TILE,
                                    PREC=precision, PB=PB_BWD, num_warps=4)
        return (None,) * 8 + tuple(grads)


def render_tiles_triton(prim, tile_prims, ranges, tiles_xy, cam, bg, samples=8, jitter=0.0, precision="ieee"):
    """Fused stage-2 renderer. Same inputs and result as render_tiles_torch. Returns (3, H, W)."""
    if not T_MIN > 0:
        # The backward kernel recovers each layer's transmittance as T_final / prod(1 - alpha), as 3DGS
        # does; without the early stop T_final can underflow to 0 in float32 and the gradients break.
        raise ValueError("render_tiles_triton requires T_MIN > 0 (3DGS early stop)")
    ntx, nty = tiles_xy
    c = cam.center.tolist()
    cam_args = (c[0], c[1], c[2], cam.R, float(cam.fx), float(cam.fy), cam.W, cam.H, ntx, nty)
    prior = _prior(prim).contiguous()
    return _RenderTiles.apply(tile_prims, ranges, cam_args, bg, prior, samples, jitter, precision,
                              *(prim[k] for k in PARAM_NAMES))


def render_full(model, cam, bg, samples=8, jitter=0.0, backend="triton", precision="ieee"):
    """Convenience: prepare + render the whole image. Returns (3, H, W)."""
    prim, tile_prims, ranges, tiles_xy = prepare(model, cam)
    fn = render_tiles_triton if backend == "triton" else render_tiles_torch
    kw = dict(precision=precision) if backend == "triton" else {}
    return fn(prim, tile_prims, ranges, tiles_xy, cam, bg, samples, jitter, **kw)
