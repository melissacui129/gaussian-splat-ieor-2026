"""
Splat-style renderer for LocalFactorizedModel (v2), pure PyTorch.

Replaces the v1 ray marcher (every pixel x 64 samples x ALL primitives) with the 3DGS
pipeline structure:
  1. bound   - each primitive has a box |u|<=3su, |v|<=3sv, |w|<=3sw in its own frame
  2. project - the box's bounding sphere is projected to a screen rectangle
  3. bin     - primitives are assigned to the 16x16-pixel tiles their rectangle overlaps
  4. per pixel, only primitives binned to that pixel's tile are tested (exact ray-box test),
     sorted front-to-back by centre depth, and alpha-composited:
        alpha_i = 1 - exp(-integral of sigma_i along the ray inside its box)
        C = sum_i T_i alpha_i c_i + T_final * background
     The per-primitive integral uses a few stratified samples inside the box (our density has
     no closed form, unlike a Gaussian).
Cost per pixel: (#primitives touching the pixel) x samples, instead of N x 64.

`cull=False` skips steps 2-3 (every primitive is tested against every ray). It must give the
same image as the culled path and is used to verify the culling.
"""
import math
import torch
from utils.sh_utils import eval_sh

TILE = 16


class Cam:
    """Minimal pinhole camera in the 3DGS/COLMAP convention (x right, y down, z forward).
    R: camera-to-world rotation (3DGS stores it this way), T: world-to-camera translation."""
    def __init__(self, R, T, fovx, fovy, width, height, device="cuda"):
        self.W, self.H = int(width), int(height)
        self.fx = self.W / (2 * math.tan(fovx / 2))
        self.fy = self.H / (2 * math.tan(fovy / 2))
        self.R = torch.as_tensor(R, dtype=torch.float32, device=device)      # c2w rotation
        self.T = torch.as_tensor(T, dtype=torch.float32, device=device)      # w2c translation
        self.center = -(self.R @ self.T)

    def rays(self, px, py):
        """Unit world rays through pixel centres (px, py are integer pixel coords)."""
        d = torch.stack([(px.float() + 0.5 - self.W / 2) / self.fx,
                         (py.float() + 0.5 - self.H / 2) / self.fy,
                         torch.ones_like(px, dtype=torch.float32)], -1)
        d = d @ self.R.T
        return self.center.expand_as(d), d / d.norm(dim=-1, keepdim=True)


@torch.no_grad()
def _tile_rects(model, cam, near=0.01):
    """Screen-space tile rectangle of every primitive's box |u|,|v|,|w| <= 3s.
    The 8 box corners are projected and their pixel bounding box is taken: for a box entirely in front
    of the camera this is the exact (tightest) screen rectangle, since a projected box is the convex
    hull of its projected corners. A box crossing the near plane gets the whole screen (conservative);
    a box entirely behind it is invisible. (Before 2026-12-04 a projected bounding sphere was used,
    which is much looser for flat primitives.)"""
    signs = torch.tensor([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)],
                         dtype=torch.float32, device=model.p["xyz"].device)            # (8,3)
    half = 3.0 * model.scales()                                                         # (N,3)
    corners = model.p["xyz"][:, None, :] + torch.einsum(
        "nij,nkj->nki", model.rotmats(), signs[None, :, :] * half[:, None, :])          # (N,8,3)
    pc = corners @ cam.R + cam.T                                 # world -> camera: R^T x + T
    z = pc[..., 2]
    vis = (z > near).any(1)
    straddle = (z <= near).any(1)                                # crosses the near plane: whole screen
    zc = z.clamp_min(near)
    px = cam.fx * pc[..., 0] / zc + cam.W / 2
    py = cam.fy * pc[..., 1] / zc + cam.H / 2
    x0 = torch.where(straddle, torch.zeros_like(px[:, 0]), px.amin(1))
    x1 = torch.where(straddle, torch.full_like(px[:, 0], cam.W), px.amax(1))
    y0 = torch.where(straddle, torch.zeros_like(py[:, 0]), py.amin(1))
    y1 = torch.where(straddle, torch.full_like(py[:, 0], cam.H), py.amax(1))
    tx0 = (x0 / TILE).floor().clamp(min=-1, max=1e6).long()
    tx1 = (x1 / TILE).floor().clamp(min=-1, max=1e6).long()
    ty0 = (y0 / TILE).floor().clamp(min=-1, max=1e6).long()
    ty1 = (y1 / TILE).floor().clamp(min=-1, max=1e6).long()
    radius = torch.where(vis, 0.5 * torch.maximum(x1 - x0, y1 - y0), torch.zeros_like(x0))  # px, for pruning
    return vis, tx0, tx1, ty0, ty1, radius


@torch.no_grad()
def _candidates(model, cam, rect, cull=True):
    """
    (ray, primitive) candidate pairs for the pixels in tile rectangle rect=(tx0,tx1,ty0,ty1)
    (inclusive tile indices). Returns pixel coords of the block and pair index tensors.
    """
    dev = model.p["xyz"].device
    TX0, TX1, TY0, TY1 = rect
    px = torch.arange(TX0 * TILE, min((TX1 + 1) * TILE, cam.W), device=dev)
    py = torch.arange(TY0 * TILE, min((TY1 + 1) * TILE, cam.H), device=dev)
    gy, gx = torch.meshgrid(py, px, indexing="ij")
    gx, gy = gx.reshape(-1), gy.reshape(-1)                    # block pixels, row-major
    n_rays = gx.numel()
    if not cull:
        ray = torch.arange(n_rays, device=dev).repeat_interleave(model.N)
        prim = torch.arange(model.N, device=dev).repeat(n_rays)
        return gx, gy, ray, prim

    vis, tx0, tx1, ty0, ty1, _ = _tile_rects(model, cam)
    # clip each primitive's tile rect to the requested rect
    tx0, tx1 = tx0.clamp(min=TX0), tx1.clamp(max=TX1)
    ty0, ty1 = ty0.clamp(min=TY0), ty1.clamp(max=TY1)
    keep = vis & (tx0 <= tx1) & (ty0 <= ty1)
    pid = keep.nonzero().squeeze(-1)
    tx0, tx1, ty0, ty1 = tx0[pid], tx1[pid], ty0[pid], ty1[pid]
    w, h = tx1 - tx0 + 1, ty1 - ty0 + 1
    # enumerate (tile, primitive) pairs
    cnt = w * h
    tp = pid.repeat_interleave(cnt)
    k = torch.arange(int(cnt.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    ww = w.repeat_interleave(cnt)
    tx = tx0.repeat_interleave(cnt) + k % ww
    ty = ty0.repeat_interleave(cnt) + k // ww
    # expand each (tile, prim) to the pixels of that tile inside the block
    bw = px.numel()
    lx0 = (tx - TX0) * TILE
    ly0 = (ty - TY0) * TILE
    tw = (torch.clamp((tx + 1) * TILE, max=cam.W) - tx * TILE)
    th = (torch.clamp((ty + 1) * TILE, max=cam.H) - ty * TILE)
    npx = tw * th
    prim = tp.repeat_interleave(npx)
    j = torch.arange(int(npx.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(npx, 0) - npx, npx)
    tww = tw.repeat_interleave(npx)
    ray = (ly0.repeat_interleave(npx) + j // tww) * bw + lx0.repeat_interleave(npx) + j % tww
    return gx, gy, ray, prim


@torch.no_grad()
def _ray_box(model, o, d, prim, near=0.01):
    """Exact slab test of rays (P,3) against primitive boxes. Returns t0, t1, hit mask."""
    R = model.rotmats()[prim]
    ext = 3.0 * model.scales()[prim]
    ol = torch.bmm((o - model.p["xyz"][prim])[:, None, :], R).squeeze(1)
    dl = torch.bmm(d[:, None, :], R).squeeze(1)
    inv = 1.0 / torch.where(dl.abs() < 1e-9, torch.full_like(dl, 1e-9), dl)
    ta, tb = (-ext - ol) * inv, (ext - ol) * inv
    t0 = torch.minimum(ta, tb).amax(-1).clamp_min(near)
    t1 = torch.maximum(ta, tb).amin(-1)
    return t0, t1, t1 > t0


def render_block(model, cam, rect, bg, samples=8, max_hits=64, cull=True, train=False):
    """Render the pixels of tile rectangle `rect`. Returns (H_b, W_b, 3) image block and stats."""
    gx, gy, ray, prim = _candidates(model, cam, rect, cull)
    o, d = cam.rays(gx, gy)
    n_rays = gx.numel()
    stats = {"candidates": ray.numel(), "rays": n_rays}
    with torch.no_grad():
        t0, t1, hit = _ray_box(model, o[ray], d[ray], prim)
        ray, prim, t0, t1 = ray[hit], prim[hit], t0[hit], t1[hit]
        # front-to-back order per ray, by depth of the primitive centre along the ray
        tc = ((model.p["xyz"][prim] - o[ray]) * d[ray]).sum(-1)
        # stable sort, ties broken by primitive id, so culled and brute-force paths agree exactly
        order = torch.argsort(prim, stable=True)
        ray, prim, t0, t1, tc = ray[order], prim[order], t0[order], t1[order], tc[order]
        order = torch.argsort(ray.double() * 1e6 + tc.double().clamp(-1e5, 1e5), stable=True)
        ray, prim, t0, t1 = ray[order], prim[order], t0[order], t1[order]
        first = torch.ones_like(ray, dtype=torch.bool)
        first[1:] = ray[1:] != ray[:-1]
        start = torch.cummax(torch.where(first, torch.arange(ray.numel(), device=ray.device),
                                         torch.zeros_like(ray)), 0).values
        rank = torch.arange(ray.numel(), device=ray.device) - start
        keep = rank < max_hits
        stats["hits"] = ray.numel()
        stats["truncated"] = int((~keep).sum())
        ray, prim, t0, t1 = ray[keep], prim[keep], t0[keep], t1[keep]
        # stratified samples inside each primitive's box segment
        u = (torch.arange(samples, device=ray.device).float() + 0.5) / samples
        if train:
            u = u + (torch.rand(ray.numel(), samples, device=ray.device) - 0.5) / samples
        tt = t0[:, None] + (t1 - t0)[:, None] * u                       # (P,S)
        x = o[ray][:, None, :] + tt[..., None] * d[ray][:, None, :]     # (P,S,3)
        dt = (t1 - t0) / samples

    tau = model.optical_depth(prim, x, dt)                               # (P,) torch or fused Triton
    alpha = (1 - torch.exp(-tau)).clamp(max=0.999)                       # (P,)

    # view-dependent colour (spherical harmonics), as in 3DGS
    feats = torch.cat([model.p["f_dc"], model.p["f_rest"]], 1)[prim].transpose(1, 2)  # (P,3,16)
    dirs = model.p["xyz"][prim] - o[ray]
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    rgb = (eval_sh(model.active_sh_degree, feats, dirs) + 0.5).clamp_min(0)

    # front-to-back compositing within each ray's (already sorted) segment
    # The running sum spans every hit in the block, so it is kept in float64: in float32 the
    # subtraction of per-ray offsets from a sum over ~1e5 terms loses ~1e-3 of precision.
    log_t = torch.log1p(-alpha)
    log_t64 = log_t.double()
    cs = torch.cumsum(log_t64, 0) - log_t64                              # exclusive cumsum
    first = torch.ones_like(ray, dtype=torch.bool)
    if ray.numel() > 1:
        first[1:] = ray[1:] != ray[:-1]
    seg_off = torch.zeros(n_rays, device=ray.device, dtype=torch.float64).index_put((ray[first],), cs[first])
    T = torch.exp(cs - seg_off[ray]).float()
    w = T * alpha
    color = torch.zeros(n_rays, 3, device=ray.device).index_add(0, ray, w[:, None] * rgb)
    trans = torch.exp(torch.zeros(n_rays, device=ray.device).index_add(0, ray, log_t))
    color = color + trans[:, None] * bg[None, :]
    Hb = int(gy.max() - gy.min() + 1)
    Wb = int(gx.max() - gx.min() + 1)
    stats["hit_prims"] = prim
    if train:
        stats["radii"] = _tile_rects(model, cam)[5]          # screen half-size (px) of every primitive
    return color.reshape(Hb, Wb, 3), stats


def render_image(model, cam, bg, samples=8, max_hits=64, cull=True, rows_per_chunk=1):
    """Full image, rendered in horizontal strips of tiles to bound memory. Returns (3,H,W)."""
    ntx, nty = math.ceil(cam.W / TILE), math.ceil(cam.H / TILE)
    strips, tot = [], {"candidates": 0, "hits": 0, "truncated": 0, "rays": 0}
    for ty in range(0, nty, rows_per_chunk):
        blk, st = render_block(model, cam, (0, ntx - 1, ty, min(ty + rows_per_chunk, nty) - 1),
                               bg, samples, max_hits, cull, train=False)
        strips.append(blk)
        for k in tot:
            tot[k] += st[k]
    return torch.cat(strips, 0).permute(2, 0, 1), tot
