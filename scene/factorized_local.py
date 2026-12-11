"""
Local-frame factorized primitives (v2).

Each primitive i has its own 3D frame: centre mu_i, rotation R_i (quaternion) and
log-scales s_i = (s_u, s_v, s_w). A world point x has local coordinates
    (u, v, w) = R_i^T (x - mu_i)
and the primitive's density is the proposal's factorization, written in that frame:
    sigma_i(x) = rho_i * p2D_i(u, v) * pz_i(w | u, v)
    p2D_i(u, v)   = exp(-0.5 * ((u / su)^2 + (v / sv)^2))           (anisotropic 2D Gaussian)
    pz_i(w | u,v) ∝ exp(q_i(u, v)^T k_i(w))                          (continuous attention)
q_i : R^2 -> R^dQK and k_i : R -> R^dQK are tiny per-primitive MLPs (distinct weights per
primitive, as the proposal requires). pz is normalised over a fixed grid of K depths that
spans the primitive's own depth extent |w| <= 3 * sw, so it is view-independent and the
primitive has a bounded support box |u|<=3su, |v|<=3sv, |w|<=3sw (needed for culling).

rho_i = -log(1 - o_i): a ray hitting the primitive's centre perpendicularly accumulates
optical depth rho_i, i.e. opacity o_i (same meaning as 3DGS opacity).

Prior: the logits get a fixed extra term -0.5 * (w_hat / (1/3))^2. This equals the
proposal's form exp(q^T k) with one extra coordinate (q_extra = 1, k_extra(w) = prior(w)),
and makes every primitive start out as an ordinary 3D Gaussian; the attention learns how
to bend / layer it.

Colour: spherical harmonics (degree up to 3), evaluated per primitive at the viewing
direction, exactly as in 3DGS. Optional (color_uv=True, 2026-12-04): a colour that also varies across
the primitive's footprint, c_i(u, v) = SH_i(view) + h_i(u, v) @ Wc_i, where h_i is the hidden layer the
q-network already computes and Wc_i ("cw", H x 3) starts at zero. A ray's colour inside a primitive is
the density-weighted mean along its segment. Only the stage-2 tile renderer supports it.

Optional learnable 2D profile (profile=True, 2026-12-05, an extension beyond the proposal, whose p2D is a
regular 2D Gaussian): p2D_i = exp(-4.5 * r^beta_i) with r^2 = (u / 3su)^2 + (v / 3sv)^2 (r = 1 on the
support box edge) and a per-primitive shape exponent beta_i = 1 + 7 sigmoid(profile_i - log 6) in (1, 8),
2 at initialisation (the Gaussian). beta > 2 flattens the top and sharpens the edge (towards a disc),
beta < 2 makes it peakier. The value on the support edge, exp(-4.5), is the same for every beta, so
culling and the support box are unchanged. Only the CUDA tile renderer (and the PyTorch reference) support it.

Optional shared decoder (code_dim=C > 0, 2026-12-07, to shrink the primitive): instead of storing its own
network weights (q, k and colour head: 184 + 24 numbers at H = 8, D = 8, K = 16), each primitive stores a
code c_i of C numbers, and one linear decoder shared by the whole scene produces the weights:
    theta_i = b + c_i @ W          (b: T, W: C x T, T = all network weights of one primitive)
i.e. the N x T matrix of per-primitive weights is constrained to rank C (plus a shared mean). At the start,
codes are N(0, 1) and each block of W has std sigma_block / sqrt(C), so every primitive's weights have the
same distribution as with private weights (sigma: qw1 1, qw2 0.01, kw1 2, kb1 0.5, kw2 1/sqrt(H), rest 0).
The renderers receive the decoded weights, so the kernels are unchanged; gradients reach c_i, W and b
through PyTorch. Densification copies codes as it copied networks.

Optional shared view-dependent colour (code_sh=True, needs code_dim > 0, 2026-12-11, to shrink the primitive
further): the 45 higher-order SH coefficients (f_rest, degree 1-3) are no longer stored per primitive but
decoded from the same code by a second shared linear map, f_rest_i = sh_b + c_i @ sh_w (both start at zero, so
colour starts view-independent as with zero f_rest). The base colour f_dc stays per primitive. This takes the
primitive from 68 to 23 stored numbers (code_dim = 8, profile on); 3DGS stores 59.
"""
import math
import torch
import torch.nn as nn
from utils.sh_utils import RGB2SH

PER_PRIM = ["xyz", "rotation", "scaling", "opacity", "f_dc", "f_rest",
            "qw1", "qb1", "qw2", "qb2", "kw1", "kb1", "kw2", "kb2"]      # + "cw" when color_uv, "profile"
NETS = ["qw1", "qb1", "qw2", "qb2", "kw1", "kb1", "kw2", "kb2", "cw"]    # per-primitive network weights
BETA_MIN, BETA_MAX = 1.0, 8.0


def profile_beta(raw):
    """Shape exponent beta in (BETA_MIN, BETA_MAX) from the raw parameter; raw = 0 gives beta = 2."""
    return BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(raw - math.log((BETA_MAX - 2) / (2 - BETA_MIN)))


def profile_2d(hu, hv, beta=None):
    """p2D at normalised local coordinates (hu, hv) = (u / 3su, v / 3sv). beta None: the Gaussian
    exp(-4.5 r^2); else exp(-4.5 r^beta), beta broadcastable to hu."""
    r2 = hu * hu + hv * hv
    if beta is None:
        return torch.exp(-4.5 * r2)
    # r2 capped at 100 (10 box widths out, where p2D = exp(-4.5 * 10^beta) = 0 and the sample is outside the
    # box anyway): far out, r2^(beta/2) overflows to inf and its gradient would be 0 * inf = NaN (2026-12-07,
    # the same guard as in the CUDA kernel, worklog 2026-12-06 section 3)
    return torch.exp(-4.5 * r2.clamp(1e-12, 100.0) ** (0.5 * beta))


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N,4) quaternion (w,x,y,z) -> (N,3,3); columns are the local axes in world space."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


class LocalFactorizedModel(nn.Module):
    def __init__(self, sh_degree=3, d_qk=16, hidden=16, num_z_bins=32,
                 attention="exact", num_features=32, device="cuda", color_uv=False, profile=False,
                 code_dim=0, code_sh=False):
        super().__init__()
        assert not code_sh or code_dim > 0, "code_sh needs code_dim > 0"
        self.code_sh = code_sh
        self.color_uv = color_uv
        self.profile = profile
        self.code_dim = code_dim          # > 0: network weights decoded from per-primitive codes (see top)
        self.shared = {}                  # name -> nn.Parameter not indexed by primitive (the decoder)
        assert attention in ("exact", "performer")
        self.max_sh_degree = sh_degree
        self.active_sh_degree = 0
        self.d_qk, self.hidden, self.K = d_qk, hidden, num_z_bins
        self.attention = attention
        self.device = device
        self.backend = "torch"            # "torch" or "triton" (fused kernels), see optical_depth()
        self.kernel_precision = "ieee"    # "ieee" (fp32) or "tf32" matrix products in the kernels
        # Minimum scale (world units). Training can collapse primitives into sheets thinner than float32
        # can resolve at camera distance (e.g. 1e-6 at distance 4, where positions are only resolved to
        # ~5e-7), which makes the sampled optical depth numerically unstable. train_factorized.py sets
        # this to --min_scale_rel * scene extent (default 2e-4, ~1e-3 on Blender scenes: below one pixel's
        # footprint at 800x800). 0 = no floor (models trained before 2026-12-04).
        self.min_scale = 0.0
        self.p = {}                       # name -> nn.Parameter, all with leading dim N
        self.optimizer = None
        # depth grid in normalised units w_hat = w / (3 sw) in [-1, 1]
        self.register_buffer("w_grid", torch.linspace(-1, 1, num_z_bins, device=device))
        self.register_buffer("prior", -0.5 * (self.w_grid * 3.0) ** 2)
        if attention == "performer":
            self.register_buffer("omega", self._orthogonal_features(num_features, d_qk).to(device))
        self._reset_stats(0)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _orthogonal_features(r, d):
        blocks = []
        for _ in range(math.ceil(r / d)):
            q, _ = torch.linalg.qr(torch.randn(d, d))
            blocks.append(q * torch.randn(d, d).norm(dim=1, keepdim=True))
        return torch.cat(blocks, 0)[:r]

    @property
    def N(self):
        return self.p["xyz"].shape[0]

    def init_from_points(self, xyz: torch.Tensor, rgb: torch.Tensor, init_opacity=0.1):
        """xyz (N,3), rgb (N,3) in [0,1]. Scales from mean distance to 3 nearest neighbours."""
        dev, N, H, D = self.device, xyz.shape[0], self.hidden, self.d_qk
        xyz = xyz.to(dev).float()
        d2 = []
        for chunk in torch.split(xyz, 4096):                 # chunked kNN (no simple-knn on Windows)
            dist = torch.cdist(chunk, xyz)
            d2.append(dist.topk(4, largest=False).values[:, 1:].pow(2).mean(-1))
        dist = torch.cat(d2).clamp_min(1e-7).sqrt()
        n_sh = (self.max_sh_degree + 1) ** 2 - 1
        init = {
            "xyz": xyz,
            "rotation": torch.tensor([1.0, 0, 0, 0], device=dev).repeat(N, 1),
            "scaling": torch.log(dist)[:, None].repeat(1, 3),
            "opacity": torch.logit(torch.full((N, 1), init_opacity, device=dev)),
            "f_dc": RGB2SH(rgb.to(dev).float())[:, None, :],
            "f_rest": torch.zeros(N, n_sh, 3, device=dev),
            # q: R^2 -> R^D ; k: R -> R^D. Last layers start tiny so pz starts as the Gaussian prior.
            "qw1": torch.randn(N, 2, H, device=dev),
            "qb1": torch.zeros(N, H, device=dev),
            "qw2": torch.randn(N, H, D, device=dev) * 0.01,
            "qb2": torch.zeros(N, D, device=dev),
            "kw1": torch.randn(N, 1, H, device=dev) * 2.0,
            "kb1": torch.randn(N, H, device=dev) * 0.5,
            "kw2": torch.randn(N, H, D, device=dev) / math.sqrt(H),
            "kb2": torch.zeros(N, D, device=dev),
        }
        if self.color_uv:
            init["cw"] = torch.zeros(N, H, 3, device=dev)    # colour varies with (u, v); starts constant
        if self.profile:
            init["profile"] = torch.zeros(N, 1, device=dev)  # beta = 2: starts as the Gaussian
        if self.code_dim:                                    # shared decoder instead of private weights
            C = self.code_dim
            sigma = {"qw1": 1.0, "qw2": 0.01, "kw1": 2.0, "kb1": 0.5, "kw2": 1 / math.sqrt(H)}
            cols = [torch.full((math.prod(self._net_shapes()[n]),), sigma.get(n, 0.0), device=dev)
                    for n in self._net_names()]
            std = torch.cat(cols) / math.sqrt(C)
            for n in self._net_names():
                del init[n]
            init["code"] = torch.randn(N, C, device=dev)
            self.shared = {"dec_w": nn.Parameter(torch.randn(C, std.numel(), device=dev) * std),
                           "dec_b": nn.Parameter(torch.zeros(std.numel(), device=dev))}
            if self.code_sh:                                 # view-dependent colour decoded from the code too
                del init["f_rest"]
                self.shared["sh_w"] = nn.Parameter(torch.zeros(C, n_sh * 3, device=dev))
                self.shared["sh_b"] = nn.Parameter(torch.zeros(n_sh * 3, device=dev))
        self.p = {k: nn.Parameter(v.contiguous().requires_grad_(True)) for k, v in init.items()}
        self._reset_stats(N)

    def _net_names(self):
        return [n for n in NETS if n != "cw" or self.color_uv]

    def _net_shapes(self):
        H, D = self.hidden, self.d_qk
        return {"qw1": (2, H), "qb1": (H,), "qw2": (H, D), "qb2": (D,), "kw1": (1, H), "kb1": (H,),
                "kw2": (H, D), "kb2": (D,), "cw": (H, 3)}

    def nets(self):
        """Per-primitive network weights {name: (N, ...)}: the stored ones, or decoded from the codes."""
        if not self.code_dim:
            return {n: self.p[n] for n in self._net_names()}
        flat = torch.addmm(self.shared["dec_b"], self.p["code"], self.shared["dec_w"])      # (N, T)
        out, i, shapes = {}, 0, self._net_shapes()
        for n in self._net_names():
            k = math.prod(shapes[n])
            out[n] = flat[:, i:i + k].reshape((-1,) + shapes[n]).contiguous()
            i += k
        return out

    def sh_rest(self):
        """(N, n_sh, 3) higher-order SH coefficients: stored, or decoded from the codes (code_sh)."""
        if not self.code_sh:
            return self.p["f_rest"]
        return torch.addmm(self.shared["sh_b"], self.p["code"], self.shared["sh_w"]).reshape(self.N, -1, 3)

    # ------------------------------------------------------------ properties
    def scales(self):
        s = torch.exp(self.p["scaling"])
        return s.clamp_min(self.min_scale) if self.min_scale > 0 else s

    def opacities(self):
        return torch.sigmoid(self.p["opacity"])

    def betas(self):
        """(N,) 2D-profile exponents, or None for the Gaussian profile."""
        return profile_beta(self.p["profile"]).squeeze(-1) if self.profile else None

    def rotmats(self):
        return quat_to_rotmat(self.p["rotation"])

    def num_params(self):
        """All trainable numbers: per-primitive ones and the shared decoder (if any)."""
        return sum(v.numel() for v in self.p.values()) + sum(v.numel() for v in self.shared.values())

    def oneup_sh(self):
        self.active_sh_degree = min(self.active_sh_degree + 1, self.max_sh_degree)

    # ------------------------------------------------------------ attention
    def k_grid(self, nets=None):
        """k_i evaluated on the K-point depth grid for every primitive: (N, K, D)."""
        nt = self.nets() if nets is None else nets
        w = self.w_grid.view(1, self.K, 1)                                   # (1,K,1)
        h = torch.tanh(w * nt["kw1"] + nt["kb1"][:, None, :])                # (N,K,H)
        return torch.bmm(h, nt["kw2"]) + nt["kb2"][:, None, :]              # (N,K,D)

    def _q(self, idx, uv_hat):
        """uv_hat (P,S,2) local normalised coords for pairs whose primitive is idx (P,)."""
        nt = self.nets()
        h = torch.tanh(torch.bmm(uv_hat, nt["qw1"][idx]) + nt["qb1"][idx][:, None, :])
        return torch.bmm(h, nt["qw2"][idx]) + nt["qb2"][idx][:, None, :]   # (P,S,D)

    def _interp(self, w_hat):
        """Linear-interpolation indices/weights of w_hat (P,S) on the depth grid."""
        f = ((w_hat.clamp(-1, 1) + 1) * 0.5 * (self.K - 1))
        j0 = f.floor().clamp(0, self.K - 2).long()
        return j0, (f - j0.float())

    def _phi(self, v, stab_dims):
        """Positive random features (FAVOR+). Constant factors cancel in the ratio, so we
        subtract a max over `stab_dims` for numerical stability."""
        proj = v @ self.omega.T - 0.5 * (v * v).sum(-1, keepdim=True)
        return torch.exp(proj - proj.amax(dim=stab_dims, keepdim=True).detach())

    def depth_pmf(self, idx, uv_hat, w_hat, kg):
        """
        Returns pz as a probability mass per grid cell, linearly interpolated at w_hat:
        shape (P,S). Divide by the cell width to get a density.
        exact:     softmax_j(q.k_j + prior_j) interpolated at w_hat
        performer: phi(q).phi~(k)(w_hat) / phi(q).sum_j phi~(k_j),  phi~(k_j)=phi(k_j)e^{prior_j}
                   -> the normaliser sum_j phi~(k_j) is precomputed once per primitive,
                      so each point costs O(r) instead of O(K * dQK).
        """
        q = self._q(idx, uv_hat)                                             # (P,S,D)
        j0, a = self._interp(w_hat)
        if self.attention == "exact":
            logits = torch.einsum("psd,pkd->psk", q, kg[idx]) + self.prior
            pmf = torch.softmax(logits, dim=-1)                              # (P,S,K)
            p0 = pmf.gather(-1, j0[..., None]).squeeze(-1)
            p1 = pmf.gather(-1, (j0 + 1)[..., None]).squeeze(-1)
            return p0 * (1 - a) + p1 * a
        phik = self._phi(kg, stab_dims=(1, 2)) * torch.exp(self.prior)[None, :, None]  # (N,K,r)
        phiq = self._phi(q, stab_dims=(-1,))                                 # (P,S,r)
        denom = (phiq * phik.sum(1)[idx][:, None, :]).sum(-1)                # (P,S)
        pk = phik[idx]                                                       # (P,K,r)
        k0 = pk.gather(1, j0[..., None].expand(-1, -1, pk.shape[-1]))
        k1 = pk.gather(1, (j0 + 1)[..., None].expand(-1, -1, pk.shape[-1]))
        num = (phiq * (k0 * (1 - a)[..., None] + k1 * a[..., None])).sum(-1)
        return num / denom.clamp_min(1e-20)

    def optical_depth(self, prim, x, dt):
        """tau = dt * sum_s sigma(x_s) for each (ray, primitive) pair; x (P,S,3), dt (P,).
        backend "triton" uses the fused kernels in gaussian_renderer/factorized_kernels.py (exact attention
        only; see docs/kernels.md); "torch" uses density() below. Both give the same values and gradients."""
        if self.backend == "triton" and self.attention == "exact":
            from gaussian_renderer.factorized_kernels import optical_depth_triton
            rho = -torch.log1p(-self.opacities().clamp(max=0.999)).squeeze(-1)
            nt = self.nets()
            return optical_depth_triton(prim, x, dt, self.p["xyz"], self.rotmats(), self.scales(), rho,
                                        nt["qw1"], nt["qb1"], nt["qw2"], nt["qb2"],
                                        self.k_grid(nt), self.prior, precision=self.kernel_precision)
        return self.density(prim, x, self.k_grid()).sum(-1) * dt

    def density(self, idx, x_world, kg, R=None, s=None):
        """sigma for points x_world (P,S,3) belonging to primitives idx (P,)."""
        R = self.rotmats()[idx] if R is None else R[idx]                     # (P,3,3)
        s = self.scales()[idx] if s is None else s[idx]                      # (P,3)
        local = torch.bmm(x_world - self.p["xyz"][idx][:, None, :], R)       # (P,S,3) = R^T(x-mu)
        hat = local / (3.0 * s[:, None, :])                                  # in [-1,1]^3 inside box
        beta = self.betas()
        p2d = profile_2d(hat[..., 0], hat[..., 1], None if beta is None else beta[idx][:, None])
        pmf = self.depth_pmf(idx, hat[..., :2], hat[..., 2], kg)
        cell = (2.0 / (self.K - 1)) * 3.0 * s[:, 2:3]                        # grid cell width in w
        rho = -torch.log1p(-self.opacities()[idx].clamp(max=0.999))          # (P,1)
        inside = (hat.abs() <= 1).all(-1)
        return rho * p2d * (pmf / cell) * inside

    # --------------------------------------------- densification bookkeeping
    def _reset_stats(self, n):
        self.grad_accum = torch.zeros(n, device=self.device)
        self.hit_count = torch.zeros(n, device=self.device)
        self.max_radii = torch.zeros(n, device=self.device)   # max screen half-size seen (px), as 3DGS max_radii2D

    @torch.no_grad()
    def add_densification_stats(self, hit_idx, grad=None, radii=None):
        """Accumulate the densification statistic for primitives hit in this step.
        grad (N,): per-primitive gradient magnitude to accumulate (default: world-space |dL/dxyz|, the
        Nov-28 rule). train_factorized.py passes the 3DGS-equivalent screen-space gradient instead, see
        screen_space_grad(). radii (N,): screen half-size in pixels, for the 3DGS screen-size pruning."""
        if self.p["xyz"].grad is None:
            return
        g = self.p["xyz"].grad.norm(dim=-1) if grad is None else grad
        seen = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        seen[hit_idx] = True
        self.grad_accum[seen] += g[seen]
        self.hit_count[seen] += 1
        if radii is not None:
            self.max_radii[seen] = torch.maximum(self.max_radii[seen], radii[seen])

    @torch.no_grad()
    def screen_space_grad(self, cam, pixel_fraction):
        """3DGS-equivalent densification gradient: |dL/d(projected centre)| in NDC units, as the 3DGS
        rasterizer reports for means2D. Moving the centre by delta along the camera's x axis moves its
        pixel by fx*delta/z, so dL/dpix_x = (g . e_x) z / fx, and NDC = 2 pix / W gives dL/dndc_x =
        dL/dpix_x * W / 2 (same for y). `pixel_fraction` = loss pixels / full-image pixels: our loss is
        a mean over a patch, which makes gradients larger by 1/pixel_fraction than 3DGS's full-image mean,
        so they are scaled back to keep 3DGS's threshold (0.0002) meaningful."""
        g = self.p["xyz"].grad
        z = (self.p["xyz"] @ cam.R + cam.T)[:, 2].clamp_min(1e-6)
        gx = (g @ cam.R[:, 0]) * z / cam.fx * (cam.W / 2)
        gy = (g @ cam.R[:, 1]) * z / cam.fy * (cam.H / 2)
        return torch.sqrt(gx * gx + gy * gy) * pixel_fraction

    # ----------------------------------------------------------- optimizer
    def setup_optimizer(self, lrs: dict):
        groups = [{"params": [self.p[n]], "lr": lrs[n], "name": n} for n in self.p]
        groups += [{"params": [v], "lr": lrs[n], "name": n, "shared": True} for n, v in self.shared.items()]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)

    def _replace_params(self, new: dict, keep_mask=None):
        """Swap per-primitive tensors, carrying Adam moments over (zeros for new rows)."""
        for group in self.optimizer.param_groups:
            if group.get("shared"):
                continue                  # the decoder is not indexed by primitive
            name = group["name"]
            old = group["params"][0]
            state = self.optimizer.state.pop(old, None)
            param = nn.Parameter(new[name].contiguous().requires_grad_(True))
            if state is not None:
                for key in ("exp_avg", "exp_avg_sq"):
                    v = state[key]
                    if keep_mask is not None:
                        v = v[keep_mask]
                    extra = param.shape[0] - v.shape[0]
                    if extra > 0:
                        v = torch.cat([v, torch.zeros((extra,) + v.shape[1:], device=v.device)], 0)
                    state[key] = v
                self.optimizer.state[param] = state
            group["params"][0] = param
            self.p[name] = param

    @torch.no_grad()
    def densify_and_prune(self, frac, max_prims, scene_extent, percent_dense=0.01,
                          min_opacity=0.005, max_world_scale=None, grad_threshold=None,
                          max_screen_size=None, relocate_frac=0.0):
        """
        3DGS adaptive density control (GaussianModel.densify_and_prune in 3DGS), with a primitive budget:
        - candidates: average densification gradient >= grad_threshold (3DGS rule, used when
          grad_threshold is given), else the top `frac` by average gradient (Nov-28 rule)
        - clone small candidates (max scale <= percent_dense * extent), split large ones into 2 children
          sampled inside the parent with scales / 1.6; children copy the parent's attention networks
        - never exceed `max_prims`: if more candidates qualify than fit, the ones with the largest
          gradient are taken (the budget is the project's experimental variable, not part of 3DGS)
        - prune: opacity < min_opacity; and, when given, world size > max_world_scale or screen
          half-size > max_screen_size pixels (3DGS: 0.1 * extent and 20 px, after the first reset)
        - relocate_frac > 0 (2026-12-05, not in 3DGS): when the budget leaves no room for all candidates,
          remove up to relocate_frac * N of the lowest-opacity non-candidates to make room, so a full budget
          keeps moving primitives from where they contribute least to where the gradient is largest
        """
        avg = self.grad_accum / self.hit_count.clamp_min(1)
        avg[self.hit_count == 0] = 0
        room = max_prims - self.N
        if grad_threshold is not None:
            n_cand = int((avg >= grad_threshold).sum())
        else:
            n_cand = int(frac * self.N)
        drop = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if relocate_frac > 0 and n_cand > max(room, 0) and (avg > 0).any():
            n_drop = min(n_cand - max(room, 0), int(relocate_frac * self.N))
            if n_drop > 0:
                score = self.opacities().squeeze(-1).clone()
                score[avg.topk(min(n_cand, self.N)).indices] = float("inf")     # never drop a candidate
                # only non-candidates can be dropped: when nearly every primitive is a candidate, fewer than
                # n_drop remain, and dropping a candidate that is then split removed it twice in the count
                # below, so the budget was exceeded (by 1-4 primitives at 2%, ~10% at 10%; fixed 2026-12-11)
                n_drop = min(n_drop, int(torch.isfinite(score).sum()))
                if n_drop > 0:
                    drop[score.topk(n_drop, largest=False).indices] = True
                    room = max(room, 0) + n_drop
        if n_cand > 0 and room > 0 and (avg > 0).any():
            n_cand = min(n_cand, room)
            cand = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            cand[avg.topk(n_cand).indices] = True
            cand &= avg > 0
            big = self.scales().max(-1).values > percent_dense * scene_extent
            clone, split = cand & ~big, cand & big
            new = {}
            # clones: exact copies
            for n in self.p:
                new[n] = [self.p[n].detach(), self.p[n].detach()[clone]]
            # splits: two children sampled inside the parent, parent removed below
            if split.any():
                si = split.nonzero().squeeze(-1)
                s = self.scales()[si]
                R = self.rotmats()[si]
                for _ in range(2):
                    off = torch.bmm(R, (torch.randn_like(s) * s)[..., None]).squeeze(-1)
                    for n in self.p:
                        v = self.p[n].detach()[si]
                        if n == "xyz":
                            v = v + off
                        elif n == "scaling":
                            v = v - math.log(1.6)
                        new[n].append(v)
            cat = {n: torch.cat(v, 0) for n, v in new.items()}
            n_before = self.N
            keep = torch.cat([~split & ~drop, torch.ones(cat["xyz"].shape[0] - n_before, dtype=torch.bool,
                                                 device=self.device)])
            self._replace_params(cat)
            self._prune(keep)
        # pruning (max_radii was reset for new rows by _replace_params -> recomputed below)
        keep = (self.opacities().squeeze(-1) > min_opacity)
        if max_world_scale is not None:
            keep &= self.scales().max(-1).values < max_world_scale
        if max_screen_size is not None and self.max_radii.numel() == self.N:
            keep &= self.max_radii <= max_screen_size
        if keep.sum() < self.N and keep.any():
            self._prune(keep)
        if self.N > max_prims:            # hard guarantee of the budget: drop the most transparent extras
            keep = torch.ones(self.N, dtype=torch.bool, device=self.device)
            keep[self.opacities().squeeze(-1).topk(self.N - max_prims, largest=False).indices] = False
            self._prune(keep)
        self._reset_stats(self.N)

    @torch.no_grad()
    def _prune(self, keep):
        self._replace_params({n: self.p[n].detach()[keep] for n in self.p}, keep_mask=keep)

    @torch.no_grad()
    def reset_opacity(self, value=0.01):
        o = torch.minimum(self.opacities(), torch.full_like(self.opacities(), value))
        for group in self.optimizer.param_groups:
            if group["name"] == "opacity":
                old = group["params"][0]
                state = self.optimizer.state.pop(old, None)
                param = nn.Parameter(torch.logit(o).requires_grad_(True))
                if state is not None:
                    state["exp_avg"].zero_(); state["exp_avg_sq"].zero_()
                    self.optimizer.state[param] = state
                group["params"][0] = param
                self.p["opacity"] = param

    # ---------------------------------------------------------------- io
    def state(self):
        return {"p": {k: v.detach().cpu() for k, v in self.p.items()},
                "active_sh_degree": self.active_sh_degree,
                "min_scale": self.min_scale,
                "config": dict(sh_degree=self.max_sh_degree, d_qk=self.d_qk, hidden=self.hidden,
                               num_z_bins=self.K, attention=self.attention, color_uv=self.color_uv,
                               profile=self.profile, code_dim=self.code_dim,
                               code_sh=self.code_sh),
                "shared": {k: v.detach().cpu() for k, v in self.shared.items()},
                "omega": getattr(self, "omega", None)}

    @classmethod
    def from_state(cls, st, device="cuda"):
        m = cls(device=device, **st["config"])
        m.p = {k: nn.Parameter(v.to(device)) for k, v in st["p"].items()}
        m.shared = {k: nn.Parameter(v.to(device)) for k, v in st.get("shared", {}).items()}
        m.active_sh_degree = st["active_sh_degree"]
        m.min_scale = st.get("min_scale", 0.0)
        if st.get("omega") is not None:
            m.omega = st["omega"].to(device)
        m._reset_stats(m.N)
        return m
