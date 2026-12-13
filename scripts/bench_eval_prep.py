"""
Verify and benchmark inference-only static/CUDA tile preparation in evaluate():
compares per-view `prepare()` against `prepare_static() + prepare_cuda()` (or `prepare_fast()`)
on a saved `model.pt`.

Usage:
    python scripts/bench_eval_prep.py -s data/lego -m output/smoke_pr5 -w -r 2 --backend cuda
"""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import factorized_compat  # noqa: F401
from scene.factorized_local import LocalFactorizedModel
from train_factorized import load_views, tile_renderer
from gaussian_renderer.factorized_tiles import prepare as prepare_tiles, prepare_static, prepare_fast
from gaussian_renderer.factorized_prep_cuda import prepare_cuda
from utils.image_utils import psnr


@torch.no_grad()
def bench_path(views, bg, samples, precision, backend, prep_fn, render_fn, label):
    # Warmup 1 view so CUDA kernel compilation / caching isn't counted in timings
    prep0 = prep_fn(views[0]["cam"])
    _ = render_fn(*prep0, views[0]["cam"], bg, samples, 0.0, precision=precision)
    torch.cuda.synchronize()

    prep_ms, total_ms, psnrs, imgs = [], [], [], []
    for v in views:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prep = prep_fn(v["cam"])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        img = render_fn(*prep, v["cam"], bg, samples, 0.0, precision=precision)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        prep_ms.append((t1 - t0) * 1000.0)
        total_ms.append((t2 - t0) * 1000.0)
        pred = ((img.clamp(0, 1) * 255).round() / 255.0).contiguous()
        gt = (v["img"].permute(2, 0, 1).float() / 255.0).contiguous()
        psnrs.append(psnr(pred[None], gt[None]).item())
        imgs.append(pred)

    p_med = float(np.median(prep_ms))
    t_med = float(np.median(total_ms))
    print(f"[{label}] PSNR: {np.mean(psnrs):.4f} dB | "
          f"Prep median: {p_med:.2f} ms | Total frame median: {t_med:.2f} ms ({1000.0 / t_med:.1f} FPS)")
    return imgs, float(np.mean(psnrs)), p_med, t_med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source", required=True)
    ap.add_argument("-m", "--model_path", required=True, help="folder containing model.pt")
    ap.add_argument("-w", "--white_background", action="store_true")
    ap.add_argument("-r", "--resolution", type=float, default=2.0)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--backend", choices=["triton", "cuda"], default="cuda")
    ap.add_argument("--kernel_precision", choices=["ieee", "tf32"], default="ieee")
    ap.add_argument("--prep_mode", choices=["cuda", "fast"], default="cuda",
                    help="cuda: prepare_static + prepare_cuda; fast: prepare_static + prepare_fast")
    args = ap.parse_args()

    dev = "cuda"
    _, _, test, _ = load_views(args.source, args.white_background, args.resolution, dev)
    bg = torch.tensor([1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device=dev)

    ckpt = torch.load(os.path.join(args.model_path, "model.pt"), map_location=dev, weights_only=False)
    model = LocalFactorizedModel.from_state(ckpt, device=dev)
    render_fn = tile_renderer(args.backend)

    # 1. Current evaluate() path: full prepare() on every view
    imgs_old, psnr_old, p_old, t_old = bench_path(
        test, bg, args.samples, args.kernel_precision, args.backend,
        lambda cam: prepare_tiles(model, cam), render_fn, "Current (per-view prepare)"
    )

    # 2. Cached static + fast/CUDA per-view prep
    torch.cuda.synchronize()
    ts0 = time.perf_counter()
    static = prepare_static(model)
    torch.cuda.synchronize()
    static_ms = (time.perf_counter() - ts0) * 1000.0
    print(f"One-time prepare_static(model): {static_ms:.2f} ms")

    fast_fn = (lambda cam: prepare_cuda(static, cam)) if args.prep_mode == "cuda" else (lambda cam: prepare_fast(static, cam))
    imgs_new, psnr_new, p_new, t_new = bench_path(
        test, bg, args.samples, args.kernel_precision, args.backend,
        fast_fn, render_fn, f"Optimized (prepare_static + prepare_{args.prep_mode})"
    )

    max_diff = max((a - b).abs().max().item() for a, b in zip(imgs_old, imgs_new))
    print(f"\nVerification: max |img_old - img_new| = {max_diff:.2e} | PSNR diff = {abs(psnr_old - psnr_new):.6f} dB")
    print(f"Speedup: prep {p_old / max(p_new, 1e-6):.2f}x faster | total frame {t_old / max(t_new, 1e-6):.2f}x faster")


if __name__ == "__main__":
    main()