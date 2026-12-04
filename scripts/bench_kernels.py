"""
End-to-end check and speed benchmark of the fused Triton kernels against the PyTorch path, using a
trained v2 model. Run from the repo root:

    python scripts/bench_kernels.py --model output/v2_lego_r2_7k/model.pt --scene data/nerf_synthetic/lego

Reports (1) max pixel difference of a full test render, (2) relative gradient differences after one
training step, (3) time and peak memory of a training step (forward + backward) on a 64x64 patch and on
the full image at 400x400 and 800x800, and of a full-image render, for backend torch / triton (fp32) /
triton (tf32).
"""
import argparse
import json
import math
import os
import sys
import subprocess
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import factorized_compat  # noqa: F401,E402
import train_factorized as tf  # noqa: E402
from gaussian_renderer.factorized_splat import TILE, render_block, render_image  # noqa: E402
from scene.factorized_local import LocalFactorizedModel  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402

BACKENDS = [("torch", "ieee"), ("triton", "ieee"), ("triton", "tf32")]


def set_backend(m, b, prec):
    m.backend, m.kernel_precision = b, prec


def train_step(m, view, rect, bg):
    img, _ = render_block(m, view["cam"], rect, bg, 8, 64, cull=True, train=False)
    tx0, tx1, ty0, ty1 = rect
    gt = view["img"][ty0 * TILE: ty0 * TILE + img.shape[0], tx0 * TILE: tx0 * TILE + img.shape[1]].float() / 255
    pred, gtp = img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
    loss = 0.8 * l1_loss(pred, gtp) + 0.2 * (1 - ssim(pred, gtp))
    for v in m.p.values():
        v.grad = None
    loss.backward()
    return {k: v.grad.detach().clone() for k, v in m.p.items() if v.grad is not None}


def timed(fn, reps=3):
    fn()                                       # warm-up (and Triton compilation)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000, torch.cuda.max_memory_allocated() / 2 ** 20


def time_case(args, label, b, prec, case):
    torch.backends.cuda.matmul.allow_tf32 = False
    m = LocalFactorizedModel.from_state(torch.load(args.model, weights_only=False))
    for v in m.p.values():
        v.requires_grad_(True)
    set_backend(m, b, prec)
    bg = torch.ones(3, device="cuda")
    _, _, tv, _ = tf.load_views(args.scene, True, 2 if label == "400px" else 1, "cuda")
    v = tv[0]
    c = v["cam"]
    ntx, nty = math.ceil(c.W / TILE), math.ceil(c.H / TILE)
    try:
        if case == "render_full_image":
            with torch.no_grad():
                ms, mem = timed(lambda: render_image(m, c, bg), reps=2)
        else:
            rect = (0, ntx - 1, 0, nty - 1) if case == "train_step_full_image" else                 (ntx // 2 - 2, ntx // 2 + 1, nty // 2 - 2, nty // 2 + 1)
            ms, mem = timed(lambda: train_step(m, v, rect, bg))
        print(json.dumps({"ms": ms, "peak_MiB": mem}))
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" not in str(e):
            raise
        print(json.dumps({"error": "out of memory"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", default=None, help="write results as JSON here")
    ap.add_argument("--time_case", nargs=4, metavar=("RES", "BACKEND", "PREC", "CASE"),
                    help="internal: time one case in this process and print it as JSON")
    args = ap.parse_args()
    if args.time_case:
        return time_case(args, *args.time_case)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = LocalFactorizedModel.from_state(torch.load(args.model, weights_only=False))
    for v in m.p.values():
        v.requires_grad_(True)
    bg = torch.ones(3, device="cuda")
    res = {"gpu": torch.cuda.get_device_name(), "primitives": m.N, "checks": {}, "timing": {}}
    print(f"{res['gpu']} | {m.N} primitives")

    # (1) + (2) correctness on a trained model, 400x400
    _, _, test2, _ = tf.load_views(args.scene, True, 2, "cuda")
    view = test2[0]
    c = view["cam"]
    ntx, nty = math.ceil(c.W / TILE), math.ceil(c.H / TILE)
    imgs, grads = {}, {}
    for b, prec in BACKENDS:
        set_backend(m, b, prec)
        with torch.no_grad():
            imgs[(b, prec)], _ = render_image(m, c, bg)
        grads[(b, prec)] = train_step(m, view, (ntx // 2 - 2, ntx // 2 + 1, nty // 2 - 2, nty // 2 + 1), bg)
    ref_img, ref_g = imgs[("torch", "ieee")], grads[("torch", "ieee")]
    for key in BACKENDS[1:]:
        name = f"{key[0]}-{key[1]}"
        # Parameters whose true gradient is zero (kb2: softmax ignores a common shift of all logits)
        # carry only rounding noise, so they are left out of the relative comparison.
        scale = max(g.norm().item() for g in ref_g.values())
        gerr = {k: ((grads[key][k] - g).norm() / g.norm()).item() for k, g in ref_g.items()
                if g.norm().item() > 1e-5 * scale}
        res["checks"][name] = {"max_pixel_diff": (imgs[key] - ref_img).abs().max().item(),
                               "max_rel_grad_diff": max(gerr.values()),
                               "worst_param": max(gerr, key=gerr.get)}
        print(f"{name:13s} vs torch: max pixel diff {res['checks'][name]['max_pixel_diff']:.2e}, "
              f"max rel. grad diff {res['checks'][name]['max_rel_grad_diff']:.2e} "
              f"({res['checks'][name]['worst_param']})")

    # (3) timing: each case runs in its own process, because a CUDA out-of-memory error leaves the GPU
    # context unusable for the rest of the process.
    for label in ("400px", "800px"):
        for b, prec in BACKENDS:
            row = {}
            cases = (["train_step_patch64"] if label == "400px" else []) + ["train_step_full_image", "render_full_image"]
            for case in cases:
                cmd = [sys.executable, "-W", "ignore", os.path.abspath(__file__), "--model", args.model,
                       "--scene", args.scene, "--time_case", label, b, prec, case]
                out = subprocess.run(cmd, capture_output=True, text=True)
                last = (out.stdout.strip().splitlines() or ["{}"])[-1]
                try:
                    row[case] = json.loads(last)
                except json.JSONDecodeError:
                    row[case] = {"error": (out.stderr.strip().splitlines() or ["?"])[-1]}
            res["timing"][f"{label} {b}-{prec}"] = row
            print(f"{label} {b}-{prec}: " + ", ".join(
                f"{k} " + (f"{v['ms']:.0f} ms / {v['peak_MiB']:.0f} MiB" if "ms" in v else v.get("error", "?"))
                for k, v in row.items()), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
