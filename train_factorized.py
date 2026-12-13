"""
Train + evaluate the v2 local-frame factorized model with the splat-style renderer.

    python train_factorized.py -s data/nerf_synthetic/lego -m output/fact_lego -w -r 2 \
        --iterations 7000 --init_prims 2000 --max_prims 8000

Protocol matches the team's Kerbl baseline notebook so numbers are comparable:
  * Blender: train on all 100 train views, score all 200 held-out test views
    (COLMAP scenes: every 8th image held out, as in 3DGS)
  * ground truth = RGBA composited on the background at full resolution, then resized
  * renders are quantised to 8 bit before scoring; PSNR / SSIM / LPIPS(VGG) use the repo's
    own functions (same as metrics.py)
Outputs (in -m): metrics.json, per_view.csv, model.pt, renders/ (first test views), log.txt
"""
import argparse, csv, json, math, os, random, time
import numpy as np
import torch
from PIL import Image

import factorized_compat  # noqa: F401  (lets this run without Kerbl's compiled CUDA extensions)
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.factorized_local import LocalFactorizedModel
from gaussian_renderer.factorized_splat import Cam, render_block, render_image, TILE, _tile_rects
from gaussian_renderer.factorized_tiles import prepare as prepare_tiles, render_tiles_triton


def tile_renderer(backend):
    """Stage-2 tile renderer for --renderer tiles: hand-written CUDA kernels (--backend cuda) or Triton."""
    if backend == "cuda":
        from gaussian_renderer.factorized_tiles_cuda import render_tiles_cuda
        return render_tiles_cuda
    return render_tiles_triton
from utils.general_utils import get_expon_lr_func
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.sh_utils import SH2RGB


# ---------------------------------------------------------------- data
def read_blender(path):
    """NeRF-synthetic cameras with the same conventions as upstream readCamerasFromTransforms
    (which fails on Pillow >= 10 because it builds images from np.byte). Images are read later."""
    from types import SimpleNamespace
    from scene.dataset_readers import getNerfppNorm
    from utils.graphics_utils import focal2fov, fov2focal

    def cams(fname, is_test):
        with open(os.path.join(path, fname)) as f:
            meta = json.load(f)
        out = []
        for i, fr in enumerate(meta["frames"]):
            img_path = os.path.normpath(os.path.join(path, fr["file_path"] + ".png"))
            c2w = np.array(fr["transform_matrix"])
            c2w[:3, 1:3] *= -1                        # OpenGL/Blender -> COLMAP axes
            w2c = np.linalg.inv(c2w)
            W, H = Image.open(img_path).size
            fovx = meta["camera_angle_x"]
            out.append(SimpleNamespace(uid=i, R=np.transpose(w2c[:3, :3]), T=w2c[:3, 3], FovX=fovx,
                                       FovY=focal2fov(fov2focal(fovx, W), H), image_path=img_path,
                                       image_name=os.path.splitext(os.path.basename(img_path))[0],
                                       width=W, height=H, is_test=is_test))
        return out

    train, test = cams("transforms_train.json", False), cams("transforms_test.json", True)
    return SimpleNamespace(train_cameras=train, test_cameras=test, point_cloud=None,
                           nerf_normalization=getNerfppNorm(train))


def load_views(path, white_bg, res_div, device):
    path = os.path.abspath(path)   # upstream reader joins `path` twice; only safe for absolute paths
    blender = os.path.exists(os.path.join(path, "transforms_train.json"))
    if blender:
        info = read_blender(path)
    else:
        info = sceneLoadTypeCallbacks["Colmap"](path, "images", "", True, False)
    bg = np.array([1.0, 1.0, 1.0]) if white_bg else np.zeros(3)

    def load(ci):
        im = Image.open(ci.image_path)
        alpha = None
        if im.mode == "RGBA":                         # composite at full res (paper protocol)
            a = np.asarray(im, dtype=np.float32) / 255.0
            alpha = a[..., 3:4]
            rgb = a[..., :3] * alpha + bg * (1 - alpha)
            im = Image.fromarray((rgb * 255.0).astype(np.uint8), "RGB")
        W, H = round(im.size[0] / res_div), round(im.size[1] / res_div)
        img = torch.from_numpy(np.asarray(im.convert("RGB").resize((W, H)))).to(device)   # uint8 HxWx3
        mask = None
        if alpha is not None:
            m = Image.fromarray((alpha[..., 0] * 255).astype(np.uint8)).resize((W, H))
            mask = torch.from_numpy(np.asarray(m)).to(device).float() / 255.0
        cam = Cam(ci.R, ci.T, ci.FovX, ci.FovY, W, H, device)
        return {"cam": cam, "img": img, "mask": mask, "name": ci.image_name}

    train = [load(c) for c in info.train_cameras]
    test = [load(c) for c in info.test_cameras]
    return info, train, test, blender


@torch.no_grad()
def carve_init(train, n_init, bound=1.5, n_samples=400_000, device="cuda"):
    """Space carving from foreground masks (Blender scenes have alpha): keep random points that
    project inside the object mask in every view that sees them. Colour = mean pixel colour."""
    pts = (torch.rand(n_samples, 3, device=device) * 2 - 1) * bound
    ok = torch.ones(n_samples, dtype=torch.bool, device=device)
    col = torch.zeros(n_samples, 3, device=device)
    seen = torch.zeros(n_samples, device=device)
    for v in train:
        c = v["cam"]
        pc = pts @ c.R + c.T
        z = pc[:, 2].clamp_min(1e-6)
        x = (c.fx * pc[:, 0] / z + c.W / 2).long()
        y = (c.fy * pc[:, 1] / z + c.H / 2).long()
        inside = (pc[:, 2] > 0) & (x >= 0) & (x < c.W) & (y >= 0) & (y < c.H)
        xi, yi = x.clamp(0, c.W - 1), y.clamp(0, c.H - 1)
        fg = v["mask"][yi, xi] > 0.5
        ok &= ~inside | fg
        col += inside[:, None] * v["img"][yi, xi].float() / 255.0
        seen += inside
    keep = ok & (seen > 0.5 * len(train))
    pts, col = pts[keep], col[keep] / seen[keep, None]
    sel = torch.randperm(pts.shape[0], device=device)[:n_init]
    return pts[sel], col[sel]


# ---------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, views, bg, out_dir, samples, max_hits, n_save=5, renderer="patch", precision="ieee",
             backend="triton"):
    from lpipsPyTorch.modules.lpips import LPIPS
    from gaussian_renderer.factorized_tiles import prepare_static, prepare_fast
    from gaussian_renderer.factorized_prep_cuda import prepare_cuda
    lp = LPIPS("vgg", "0.1").to(bg.device).eval()
    os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)
    static = prepare_static(model) if renderer == "tiles" else None
    rows, times = [], []
    agg = {"candidates": 0, "hits": 0, "truncated": 0, "rays": 0}
    for i, v in enumerate(views):
        torch.cuda.synchronize(); t = time.perf_counter()
        if renderer == "tiles":
            prep = prepare_cuda(static, v["cam"]) if backend == "cuda" else prepare_fast(static, v["cam"])
            img = tile_renderer(backend)(*prep, v["cam"], bg, samples, 0.0, precision=precision)
            st = {"candidates": int(prep[2][-1]) * TILE * TILE, "hits": 0, "truncated": 0,
                  "rays": v["cam"].W * v["cam"].H}       # candidates = tile entries x pixels per tile
        else:
            img, st = render_image(model, v["cam"], bg, samples, max_hits)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
        for k in agg:
            agg[k] += st[k]
        pred = ((img.clamp(0, 1) * 255).round() / 255.0).contiguous()    # 8-bit, like saved PNGs
        gt = (v["img"].permute(2, 0, 1).float() / 255.0).contiguous()
        rows.append(dict(view=v["name"], PSNR=psnr(pred[None], gt[None]).item(),
                         SSIM=ssim(pred[None], gt[None]).item(), LPIPS=lp(pred[None], gt[None]).item(),
                         render_ms=times[-1] * 1000))
        if i < n_save:
            both = torch.cat([gt, pred], 2).permute(1, 2, 0).mul(255).byte().cpu().numpy()
            Image.fromarray(both).save(os.path.join(out_dir, "renders", f"{v['name']}_gt_vs_ours.png"))
    with open(os.path.join(out_dir, "per_view.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("PSNR", "SSIM", "LPIPS")}
    t_med = float(np.median(times[1:] if len(times) > 1 else times))
    mean.update(test_views=len(rows), render_ms_median=t_med * 1000, render_fps=1.0 / t_med,
                candidates_per_pixel=agg["candidates"] / agg["rays"],
                hits_per_pixel=agg["hits"] / agg["rays"],
                truncated_hit_fraction=agg["truncated"] / max(agg["hits"], 1))
    return mean


@torch.no_grad()
def verify_culling(model, view, bg, samples=8, max_hits=100000):
    """Culled tile renderer vs. brute force (every primitive vs. every ray) on one small view.
    They must agree up to float error; returns max abs pixel difference."""
    from gaussian_renderer.factorized_splat import render_block
    c = view["cam"]
    ntx, nty = math.ceil(c.W / TILE), math.ceil(c.H / TILE)
    rect = (ntx // 2 - 1, ntx // 2, nty // 2 - 1, nty // 2)           # central 32x32 pixels
    a, _ = render_block(model, c, rect, bg, samples, max_hits, cull=True)
    b, _ = render_block(model, c, rect, bg, samples, max_hits, cull=False)
    return (a - b).abs().max().item()


# ---------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source", required=True)
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("-w", "--white_background", action="store_true")
    ap.add_argument("-r", "--resolution", type=float, default=2)
    ap.add_argument("--iterations", type=int, default=7000)
    ap.add_argument("--init_prims", type=int, default=2000)
    ap.add_argument("--max_prims", type=int, default=8000, help="primitive budget")
    ap.add_argument("--attention", choices=["exact", "performer"], default="exact")
    ap.add_argument("--d_qk", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--z_bins", type=int, default=32)
    ap.add_argument("--rf_features", type=int, default=32, help="Performer random features")
    ap.add_argument("--sh_degree", type=int, default=3)
    ap.add_argument("--samples", type=int, default=8, help="samples per primitive segment")
    ap.add_argument("--backend", choices=["torch", "triton", "cuda"], default="torch",
                    help="optical depth: plain PyTorch or fused Triton kernels (docs/kernels.md); with "
                         "--renderer tiles: triton or cuda (hand-written CUDA kernels, same results)")
    ap.add_argument("--kernel_precision", choices=["ieee", "tf32"], default="ieee")
    ap.add_argument("--max_hits", type=int, default=64, help="max primitives composited per ray")
    ap.add_argument("--renderer", choices=["patch", "tiles"], default="patch",
                    help="patch: stage-1 renderer on a random patch per step; tiles: stage-2 fused tile "
                         "renderer on the full image per step, as 3DGS (docs/kernels.md section 7)")
    ap.add_argument("--patch_tiles", type=int, default=4, help="training patch = N x N tiles of 16px")
    ap.add_argument("--lambda_dssim", type=float, default=0.2)
    # Training recipe. Defaults follow the paper-era 3DGS code (arguments/__init__.py, train.py at 414b553)
    # unless noted; the Nov-28 v2 recipe is: --densify_rule topfrac --densify_interval 250
    # --densify_until 0.6 --init carve --opacity_lr 0.025 --opacity_reset_interval 0
    ap.add_argument("--densify_rule", choices=["threshold", "topfrac"], default="threshold",
                    help="threshold: 3DGS rule on the screen-space gradient; topfrac: Nov-28 rule")
    ap.add_argument("--densify_grad_threshold", type=float, default=0.0002)
    ap.add_argument("--densify_frac", type=float, default=0.05, help="topfrac rule only")
    ap.add_argument("--densify_from", type=int, default=500)
    ap.add_argument("--densify_until", type=float, default=0.5,
                    help="fraction of iterations (3DGS: 15K of 30K)")
    ap.add_argument("--densify_interval", type=int, default=100)
    ap.add_argument("--relocate_frac", type=float, default=0.0,
                    help="at a full budget, remove up to this fraction of the lowest-opacity primitives at each "
                         "densification step to make room for the highest-gradient candidates (not in 3DGS)")
    ap.add_argument("--relocate_max", type=int, default=0,
                    help="cap on the number of primitives relocated per densification step (0: no cap); "
                         "the fraction used is min(relocate fraction, relocate_max / N). 2026-12-12")
    ap.add_argument("--relocate_decay", choices=["none", "linear", "cosine"], default="none",
                    help="decay the relocation fraction over training from --relocate_frac (at densify_from) to "
                         "--relocate_frac_end (at the last iteration). 2026-12-12")
    ap.add_argument("--relocate_frac_end", type=float, default=0.0)
    ap.add_argument("--relocate_gap", type=int, default=0,
                    help="no relocation for this many iterations after an opacity reset (scaled by "
                         "--schedule_scale): right after a reset every opacity is ~0.01, so 'lowest opacity' "
                         "would pick nearly arbitrary primitives. 0: relocate at every densification step")
    ap.add_argument("--opacity_reset_interval", type=int, default=3000, help="0 disables")
    ap.add_argument("--max_screen_size", type=float, default=0,
                    help="prune primitives larger than this many pixels (half-size) after the first "
                         "opacity reset; 0 = off. 3DGS sets 20 but resets its screen-size statistic just "
                         "before pruning, so in 3DGS this rule never fires; off reproduces that")
    ap.add_argument("--init", choices=["random", "carve"], default="random",
                    help="Blender scenes: random points in [-1.3, 1.3]^3 as 3DGS, or space carving")
    ap.add_argument("--opacity_lr", type=float, default=0.05)
    ap.add_argument("--xyz_lr_scale", type=float, default=1.0,
                    help="multiplies the 3DGS position learning rate (1.6e-4 -> 1.6e-6 x extent); 2026-12-07")
    ap.add_argument("--xyz_lr_max_steps", type=int, default=0,
                    help="iterations over which the position learning rate decays from its initial to its final "
                         "value (0 = the run length, --iterations). 3DGS uses 30000 whatever the run length, so "
                         "a 7K 3DGS run ends at 34%% of the initial rate; 30000 reproduces that (scaled by "
                         "--schedule_scale). 2026-12-07")
    ap.add_argument("--scaling_lr", type=float, default=5e-3, help="log-scale learning rate (3DGS: 5e-3)")
    ap.add_argument("--min_scale_rel", type=float, default=2e-4,
                    help="floor on primitive scales, as a fraction of the scene extent (numerical stability "
                         "of very thin primitives; see LocalFactorizedModel.min_scale). 0 disables")
    ap.add_argument("--attn_lr", type=float, default=2e-3, help="q/k networks (no 3DGS equivalent)")
    ap.add_argument("--color_uv", action="store_true",
                    help="colour head: colour also varies across each primitive, SH + h(u,v) @ Wc "
                         "(LocalFactorizedModel); tiles renderer only")
    ap.add_argument("--color_lr", type=float, default=2.5e-3, help="colour head Wc (3DGS f_dc rate)")
    ap.add_argument("--profile", action="store_true",
                    help="learnable 2D profile exp(-4.5 r^beta) with a per-primitive exponent beta in (1, 8), "
                         "starting at the Gaussian (beta = 2); extension beyond the proposal's Gaussian p2D. "
                         "CUDA tiles backend only")
    ap.add_argument("--profile_lr", type=float, default=0.01, help="raw profile parameter (beta = 2 at 0)")
    ap.add_argument("--code_dim", type=int, default=0,
                    help="> 0: each primitive stores a code of this size and one shared linear decoder makes "
                         "its network weights (scene/factorized_local.py); 0: private weights")
    ap.add_argument("--code_lr", type=float, default=5e-3, help="per-primitive codes (--code_dim)")
    ap.add_argument("--code_sh", action="store_true",
                    help="decode the higher-order SH coefficients (view-dependent colour, 45 numbers) from the "
                         "per-primitive code with a shared linear map instead of storing them (needs --code_dim); "
                         "2026-12-11")
    ap.add_argument("--sh_dec_lr", type=float, default=2.5e-5,
                    help="shared SH decoder (--code_sh); one step moves every decoded coefficient by about "
                         "lr * |code|_1 ~ 6 lr, so 2.5e-5 is close to 3DGS's f_rest rate 1.25e-4")
    ap.add_argument("--noise_lr", type=float, default=0.0,
                    help="> 0: after every step, perturb positions as in 3DGS-MCMC (Kheradmand et al. 2024): "
                         "x += Sigma @ eps * noise_lr * position_lr * sigmoid(100 (0.005 - opacity)), eps ~ N(0, I), "
                         "Sigma = R S^2 R^T, so nearly transparent primitives explore and opaque ones stay; MCMC uses "
                         "5e5. Paused within --relocate_gap after an opacity reset (every opacity is low then). "
                         "2026-12-11")
    ap.add_argument("--opacity_reg", type=float, default=0.0,
                    help="loss += this * mean opacity (3DGS-MCMC: 0.01); 2026-12-11")
    ap.add_argument("--scale_reg", type=float, default=0.0,
                    help="loss += this * mean primitive scale (3DGS-MCMC: 0.01); 2026-12-11")
    ap.add_argument("--test_every", type=int, default=1, help="score every k-th test view")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--schedule_scale", type=float, default=1.0,
                    help="multiply the iteration-based schedule (densify_from, densify_interval, "
                         "opacity_reset_interval, SH degree step of 1000) by this factor; fast test runs use "
                         "--iterations 3000 --schedule_scale 0.4286 (= 3000/7000) to compress the 7K schedule")
    ap.add_argument("--checkpoint_every", type=int, default=500,
                    help="save <model_path>/checkpoint.pt every k iterations (0 = never); removed once the "
                         "run has finished and been evaluated")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <model_path>/checkpoint.pt if it exists (same arguments expected)")
    args = ap.parse_args()
    if args.schedule_scale != 1.0:   # compressed schedule for short runs (see --schedule_scale)
        args.densify_from = max(1, round(args.densify_from * args.schedule_scale))
        args.densify_interval = max(1, round(args.densify_interval * args.schedule_scale))
        if args.opacity_reset_interval:
            args.opacity_reset_interval = max(1, round(args.opacity_reset_interval * args.schedule_scale))
        args.relocate_gap = round(args.relocate_gap * args.schedule_scale)
        args.xyz_lr_max_steps = round(args.xyz_lr_max_steps * args.schedule_scale)

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    dev = "cuda"
    os.makedirs(args.model_path, exist_ok=True)
    ckpt_path = os.path.join(args.model_path, "checkpoint.pt")
    if args.resume and not os.path.exists(ckpt_path) and os.path.exists(os.path.join(args.model_path, "metrics.json")):
        print(f"--resume: {args.model_path} has already finished (metrics.json, no checkpoint); skipping")
        return
    ckpt = torch.load(ckpt_path, weights_only=False) if args.resume and os.path.exists(ckpt_path) else None
    logf = open(os.path.join(args.model_path, "log.txt"), "a" if ckpt is not None else "w")
    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    if ckpt is not None:
        log(f"=== resuming from {ckpt_path} at iteration {ckpt['iteration']} "
            f"({ckpt['train_seconds'] / 60:.1f} min of training so far) ===")
    log("args:", json.dumps(vars(args)))

    info, train, test, blender = load_views(args.source, args.white_background, args.resolution, dev)
    test = test[::args.test_every]
    extent = float(info.nerf_normalization["radius"])
    bg = torch.tensor([1.0, 1, 1] if args.white_background else [0.0, 0, 0], device=dev)
    log(f"train views {len(train)}, test views {len(test)}, {train[0]['cam'].W}x{train[0]['cam'].H}, extent {extent:.3f}")

    if args.backend == "cuda" and args.renderer != "tiles":
        raise SystemExit("--backend cuda needs --renderer tiles")
    if args.color_uv and (args.renderer != "tiles" or args.attention != "exact"):
        raise SystemExit("--color_uv needs --renderer tiles and exact attention")
    if args.profile and (args.renderer != "tiles" or args.backend == "triton" or args.attention != "exact"):
        raise SystemExit("--profile needs --renderer tiles, --backend cuda (or torch) and exact attention")
    model = LocalFactorizedModel(args.sh_degree, args.d_qk, args.hidden, args.z_bins,
                                 args.attention, args.rf_features, dev, color_uv=args.color_uv,
                                 profile=args.profile, code_dim=args.code_dim, code_sh=args.code_sh)
    model.backend, model.kernel_precision = args.backend, args.kernel_precision
    model.min_scale = args.min_scale_rel * extent
    if blender and args.init == "random":
        # as 3DGS readNerfSyntheticInfo: uniform points in [-1.3, 1.3]^3, near-grey colour (SH ~ 0)
        xyz = torch.rand(args.init_prims, 3) * 2.6 - 1.3
        rgb = SH2RGB(torch.rand(args.init_prims, 3) / 255.0)
        log(f"init: {xyz.shape[0]} random points (3DGS Blender init)")
    elif blender and train[0]["mask"] is not None:
        xyz, rgb = carve_init(train, args.init_prims, device=dev)
        log(f"init: {xyz.shape[0]} points from space carving")
    else:
        pc = info.point_cloud
        sel = np.random.permutation(len(pc.points))[:args.init_prims]
        xyz = torch.tensor(pc.points[sel], dtype=torch.float32)
        rgb = torch.tensor(pc.colors[sel], dtype=torch.float32)
        log(f"init: {xyz.shape[0]} SfM points")
    model.init_from_points(xyz, rgb)

    xyz_lr = get_expon_lr_func(1.6e-4 * extent * args.xyz_lr_scale, 1.6e-6 * extent * args.xyz_lr_scale,
                               max_steps=args.xyz_lr_max_steps or args.iterations)
    lrs = {"xyz": xyz_lr(0), "rotation": 1e-3, "scaling": args.scaling_lr, "opacity": args.opacity_lr,
           "f_dc": 2.5e-3, "f_rest": 2.5e-3 / 20}
    lrs.update({n: args.attn_lr for n in ("qw1", "qb1", "qw2", "qb2", "kw1", "kb1", "kw2", "kb2")})
    lrs["cw"] = args.color_lr
    lrs["profile"] = args.profile_lr
    lrs.update(code=args.code_lr, dec_w=args.attn_lr, dec_b=args.attn_lr)   # --code_dim only
    lrs.update(sh_w=args.sh_dec_lr, sh_b=args.sh_dec_lr)                     # --code_sh only

    start_it, ema, prior_seconds = 1, None, 0.0
    if ckpt is not None:
        # replace the freshly initialised model by the saved one; restore Adam moments, the densification
        # statistics and every random generator, so the run continues as if it had never stopped
        # (up to the non-deterministic order of float atomics in the tile kernels)
        model = LocalFactorizedModel.from_state(ckpt["model"], device=dev)
        model.backend, model.kernel_precision = args.backend, args.kernel_precision
        model.setup_optimizer(lrs)
        for g in model.optimizer.param_groups:
            st = ckpt["adam"].get(g["name"])
            if st is not None:
                model.optimizer.state[g["params"][0]] = {k: v.to(dev) if k != "step" else v for k, v in st.items()}
        for k in ("grad_accum", "hit_count", "max_radii"):
            setattr(model, k, ckpt["stats"][k].to(dev))
        random.setstate(ckpt["rng"]["python"]); np.random.set_state(ckpt["rng"]["numpy"])
        torch.set_rng_state(ckpt["rng"]["torch"]); torch.cuda.set_rng_state(ckpt["rng"]["cuda"])
        start_it, ema, prior_seconds = ckpt["iteration"] + 1, ckpt["ema"], ckpt["train_seconds"]
        del ckpt
    else:
        model.setup_optimizer(lrs)

    def save_checkpoint(it):
        """Everything needed to continue training after iteration `it` (written atomically)."""
        adam = {g["name"]: {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                            for k, v in model.optimizer.state.get(g["params"][0], {}).items()}
                for g in model.optimizer.param_groups}
        tmp = ckpt_path + ".tmp"
        torch.save({"iteration": it, "ema": ema, "train_seconds": time.perf_counter() - t_start,
                    "model": model.state(), "adam": adam,
                    "stats": {k: getattr(model, k).cpu() for k in ("grad_accum", "hit_count", "max_radii")},
                    "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
                    "args": vars(args)}, tmp)
        os.replace(tmp, ckpt_path)

    densify_until = int(args.densify_until * args.iterations)

    def relocate_frac_at(it):
        """Relocation fraction at the densification step of iteration `it`: --relocate_frac, decayed over
        training to --relocate_frac_end (--relocate_decay), then capped at --relocate_max primitives."""
        f = args.relocate_frac
        if args.relocate_decay != "none":
            p = min(max((it - args.densify_from) / max(args.iterations - args.densify_from, 1), 0.0), 1.0)
            w = 1.0 - p if args.relocate_decay == "linear" else 0.5 * (1.0 + math.cos(math.pi * p))
            f = args.relocate_frac_end + (args.relocate_frac - args.relocate_frac_end) * w
        if args.relocate_max:
            f = min(f, (args.relocate_max + 0.5) / max(model.N, 1))   # +0.5: int(f * N) == relocate_max
        return f

    def relocate_allowed(it):
        """False within --relocate_gap iterations after the last opacity reset before `it` (resets happen
        after the densification step of their iteration, at densify_from with a white background and at
        multiples of opacity_reset_interval)."""
        if not args.relocate_gap or not args.opacity_reset_interval:
            return True
        resets = [(it - 1) // args.opacity_reset_interval * args.opacity_reset_interval]
        if args.white_background and it > args.densify_from:
            resets.append(args.densify_from)
        last = max(r for r in resets)
        return last <= 0 or it - last >= args.relocate_gap
    sh_every = max(1, round(1000 * args.schedule_scale))      # 3DGS raises the SH degree every 1000 its
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter() - prior_seconds      # train_minutes counts time before a resume too
    for it in range(start_it, args.iterations + 1):
        for g in model.optimizer.param_groups:
            if g["name"] == "xyz":
                g["lr"] = xyz_lr(it)
        if it % sh_every == 0:
            model.oneup_sh()

        v = random.choice(train)
        c = v["cam"]
        if args.renderer == "tiles":
            # full image, as 3DGS; a random global offset of the 8 sample positions per step plays the
            # role of the stratified jitter of the patch renderer
            prep = prepare_tiles(model, c)
            out = tile_renderer(args.backend)(*prep, c, bg, args.samples, random.uniform(-0.5, 0.5),
                                              precision=args.kernel_precision)
            img = out.permute(1, 2, 0)
            gt = v["img"].float() / 255.0
            with torch.no_grad():
                st = {"hit_prims": torch.unique(prep[1]), "radii": prep[0]["radii"],
                      "hits": int(prep[2][-1]) * TILE * TILE, "rays": c.W * c.H}
        else:
            ntx, nty = math.ceil(c.W / TILE), math.ceil(c.H / TILE)
            p = min(args.patch_tiles, ntx, nty)
            tx, ty = random.randint(0, ntx - p), random.randint(0, nty - p)
            img, st = render_block(model, c, (tx, tx + p - 1, ty, ty + p - 1), bg,
                                   args.samples, args.max_hits, cull=True, train=True)
            gt = v["img"][ty * TILE: ty * TILE + img.shape[0], tx * TILE: tx * TILE + img.shape[1]].float() / 255.0
        pred, gtp = img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
        loss = (1 - args.lambda_dssim) * l1_loss(pred, gtp) + args.lambda_dssim * (1 - ssim(pred, gtp))
        if args.opacity_reg:
            loss = loss + args.opacity_reg * model.opacities().mean()
        if args.scale_reg:
            loss = loss + args.scale_reg * model.scales().mean()
        model.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if it < densify_until:
            if args.densify_rule == "threshold":
                # 3DGS statistic: screen-space gradient, rescaled from our patch-mean loss to a full-image mean
                frac = (img.shape[0] * img.shape[1]) / (c.W * c.H)
                model.add_densification_stats(st["hit_prims"], model.screen_space_grad(c, frac), st["radii"])
            else:
                model.add_densification_stats(st["hit_prims"], radii=st["radii"])
        model.optimizer.step()
        if args.noise_lr > 0 and relocate_allowed(it):
            with torch.no_grad():     # 3DGS-MCMC position noise (see --noise_lr)
                R, sc = model.rotmats(), model.scales()
                cov = R @ torch.diag_embed(sc * sc) @ R.transpose(1, 2)
                gate = torch.sigmoid(100.0 * (0.005 - model.opacities()))                 # (N,1)
                eps = torch.randn_like(model.p["xyz"]) * gate * (args.noise_lr * xyz_lr(it))
                model.p["xyz"].add_(torch.bmm(cov, eps[..., None]).squeeze(-1))

        # 3DGS schedule (train.py): densify every interval after densify_from, until densify_until;
        # world-size (and optional screen-size) pruning only after the first opacity reset
        if it < densify_until and it > args.densify_from and it % args.densify_interval == 0:
            n_before = model.N
            late = bool(args.opacity_reset_interval) and it > args.opacity_reset_interval
            model.densify_and_prune(args.densify_frac, args.max_prims, extent,
                                    max_world_scale=0.1 * extent if late else None,
                                    grad_threshold=args.densify_grad_threshold
                                    if args.densify_rule == "threshold" else None,
                                    max_screen_size=args.max_screen_size if (late and args.max_screen_size) else None,
                                    relocate_frac=relocate_frac_at(it) if relocate_allowed(it) else 0.0)
            if it % 500 == 0 or model.N != n_before:
                log(f"[{it}] densify/prune: {n_before} -> {model.N} primitives")
        if it < densify_until and args.opacity_reset_interval and (
                it % args.opacity_reset_interval == 0 or (args.white_background and it == args.densify_from)):
            model.reset_opacity()

        ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item()
        if it % 100 == 0 or it == 1:
            log(f"[{it}/{args.iterations}] loss {ema:.4f} | prims {model.N} | "
                f"{'cand' if args.renderer == 'tiles' else 'hits'}/px "
                f"{st['hits'] / st['rays']:.1f} | sh {model.active_sh_degree} | "
                f"{(time.perf_counter() - t_start) / 60:.1f} min")
        if args.checkpoint_every and (it % args.checkpoint_every == 0 or it == args.iterations):
            save_checkpoint(it)

    train_min = (time.perf_counter() - t_start) / 60
    peak_mib = torch.cuda.max_memory_allocated() / 2 ** 20
    torch.save(model.state(), os.path.join(args.model_path, "model.pt"))

    if args.renderer == "patch":
        diff = verify_culling(model, test[0], bg, args.samples)
        log(f"culling check: max |culled - brute force| = {diff:.2e}")
    else:
        diff = None      # the tile kernels are checked against their reference in tests/test_tiles.py

    res = evaluate(model, test, bg, args.model_path, args.samples, args.max_hits,
                   renderer=args.renderer, precision=args.kernel_precision, backend=args.backend)
    n_params = model.num_params()
    res.update(method=f"Factorized v2 ({args.attention}{', colour head' if args.color_uv else ''})",
               init=args.init, init_prims=args.init_prims, max_prims=args.max_prims, seed=args.seed, backend=args.backend, renderer=args.renderer, kernel_precision=args.kernel_precision, scene=os.path.basename(args.source.rstrip("/\\")),
               primitives=model.N, trainable_parameters=n_params,
               params_per_primitive=n_params / model.N, model_MiB=n_params * 4 / 2 ** 20,
               train_minutes=train_min, peak_train_MiB=peak_mib, iterations=args.iterations,
               width=test[0]["cam"].W, height=test[0]["cam"].H, culling_check_max_abs_diff=diff,
               gpu=torch.cuda.get_device_name(), hidden=args.hidden, d_qk=args.d_qk, z_bins=args.z_bins,
               samples=args.samples, code_dim=args.code_dim, code_sh=args.code_sh,
               relocate_frac=args.relocate_frac, relocate_max=args.relocate_max,
               relocate_decay=args.relocate_decay, relocate_frac_end=args.relocate_frac_end,
               shared_parameters=sum(v.numel() for v in model.shared.values()))
    if model.profile:                 # distribution of the learned 2D-profile exponents
        b = model.betas().detach()
        res.update(profile=True, beta_quantiles={f"q{int(100 * q)}": round(torch.quantile(b, q).item(), 3)
                                                 for q in (0.1, 0.25, 0.5, 0.75, 0.9)})
    with open(os.path.join(args.model_path, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    log(json.dumps(res, indent=2))
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)          # finished and evaluated: model.pt + metrics.json are the result


if __name__ == "__main__":
    main()
