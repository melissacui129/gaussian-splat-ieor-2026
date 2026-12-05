"""
Speed of the stage-2 fused tile renderer: full-image training step (render + L1/SSIM loss + backward) and
full-image render, at 400x400 and 800x800, on a trained v2 model. --backend triton (factorized_tiles.py) or
cuda (factorized_tiles_cuda.py).

    python scripts/bench_tiles.py --model output/recipe3dgs_lego_r2_7k_carve/model.pt --scene data/nerf_synthetic/lego [--backend cuda]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import factorized_compat  # noqa: F401,E402
import train_factorized as tf  # noqa: E402
from gaussian_renderer.factorized_tiles import prepare, render_tiles_triton  # noqa: E402
from gaussian_renderer.factorized_tiles_cuda import render_tiles_cuda  # noqa: E402
from scene.factorized_local import LocalFactorizedModel  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402


def timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000, torch.cuda.max_memory_allocated() / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--precision", default="ieee")
    ap.add_argument("--backend", choices=["triton", "cuda"], default="triton")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    m = LocalFactorizedModel.from_state(torch.load(args.model, weights_only=False))
    m.min_scale = max(m.min_scale, 1e-3)
    for v in m.p.values():
        v.requires_grad_(True)
    bg = torch.ones(3, device="cuda")
    render_tiles = render_tiles_cuda if args.backend == "cuda" else render_tiles_triton
    res = {"gpu": torch.cuda.get_device_name(), "primitives": m.N, "precision": args.precision,
           "backend": args.backend}
    print(f"{res['gpu']} | {m.N} primitives | backend {args.backend} | precision {args.precision}")
    for rdiv, label in ((2, "400px"), (1, "800px")):
        _, _, tv, _ = tf.load_views(args.scene, True, rdiv, "cuda")
        v = tv[0]
        cam = v["cam"]
        gt = v["img"].permute(2, 0, 1).float() / 255.0

        def render():
            with torch.no_grad():
                return render_tiles(*prepare(m, cam), cam, bg, precision=args.precision)

        def step():
            img = render_tiles(*prepare(m, cam), cam, bg, precision=args.precision)
            loss = 0.8 * l1_loss(img, gt) + 0.2 * (1 - ssim(img[None], gt[None]))
            for p in m.p.values():
                p.grad = None
            loss.backward()

        prep = prepare(m, cam)
        entries = int(prep[2][-1])
        r_ms, r_mem = timed(render)
        s_ms, s_mem = timed(step)
        res[label] = dict(render_ms=r_ms, render_MiB=r_mem, train_step_ms=s_ms, train_step_MiB=s_mem,
                          tile_entries=entries)
        print(f"{label}: render {r_ms:.0f} ms ({r_mem:.0f} MiB) | full-image train step {s_ms:.0f} ms "
              f"({s_mem:.0f} MiB) | {entries:,} tile entries")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
