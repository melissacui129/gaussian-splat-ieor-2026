"""Re-time rendering of trained factorized models under identical conditions (added 2026-12-11).

The render_ms_median that train_factorized.py writes is measured right after training, so it drifts with the
laptop GPU's temperature and clock state. This script loads several finished runs and times them back to back:
for each run, a warm-up pass, then `--passes` timed passes over all test views; it reports the median per-view
time of the whole render (tile preparation + CUDA kernels) and of the preparation alone.
--prep fast / cuda use the inference-only preparation: factorized_tiles.prepare_static once per model, then per
view prepare_fast (PyTorch) or factorized_prep_cuda.prepare_cuda (two CUDA kernels + one sort). --check compares
the chosen preparation with prepare() on every test view (tile lists and rendered image).

    python scripts/bench_render.py output/fast/w_reloc10/lego_1k_s0 output/fast/v_s4/lego_1k_s0 ...
    python scripts/bench_render.py --glob "output/fast/*/lego_1k_s0" --json output/bench_render_1211.json
Runs of the same scene share the loaded test views. Samples per segment come from each run's metrics.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_factorized import load_views, tile_renderer                      # noqa: E402
from gaussian_renderer.factorized_tiles import prepare as prepare_tiles, prepare_static, prepare_fast  # noqa: E402
from gaussian_renderer.factorized_prep_cuda import prepare_cuda                                   # noqa: E402
from scene.factorized_local import LocalFactorizedModel                    # noqa: E402


@torch.no_grad()
def bench(model, test, bg, samples, passes, precision="ieee", mode="torch"):
    render = tile_renderer("cuda")
    full, prep_t = [], []
    static = prepare_static(model) if mode != "torch" else None     # once per model, not counted per view
    fn = {"fast": prepare_fast, "cuda": prepare_cuda}.get(mode)
    for p in range(passes + 1):                          # pass 0 = warm-up
        for v in test:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            if static is not None:
                prep = fn(static, v["cam"])
            else:
                prep = prepare_tiles(model, v["cam"])
            torch.cuda.synchronize(); t1 = time.perf_counter()
            render(*prep, v["cam"], bg, samples, 0.0, precision=precision)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            if p:
                full.append(t2 - t0); prep_t.append(t1 - t0)
    return float(np.median(full)) * 1000, float(np.median(prep_t)) * 1000


@torch.no_grad()
def check(model, test, bg, samples, precision="ieee", mode="fast"):
    render = tile_renderer("cuda")
    static = prepare_static(model)
    fn = {"fast": prepare_fast, "cuda": prepare_cuda}[mode]
    worst, n_diff = 0.0, 0
    for v in test:
        a, b = prepare_tiles(model, v["cam"]), fn(static, v["cam"])
        n_diff += not (torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
        for k in a[0]:
            assert torch.allclose(a[0][k], b[0][k], atol=1e-6, rtol=1e-5), ("prim tensor differs", k, v["name"])
        worst = max(worst, (render(*a, v["cam"], bg, samples, 0.0, precision=precision) -
                            render(*b, v["cam"], bg, samples, 0.0, precision=precision)).abs().max().item())
    return worst, n_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--glob", action="append", default=[])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--json", default=None)
    ap.add_argument("--prep", choices=["torch", "fast", "cuda"], default="torch",
                    help="per-view preparation: prepare() as in training, or the inference-only fast / cuda paths")
    ap.add_argument("--check", action="store_true", help="verify prepare_fast against prepare on every view")
    args = ap.parse_args()
    runs = list(args.runs)
    for g in args.glob:
        runs += sorted(glob.glob(g))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "model.pt"))]
    dev = "cuda"
    bg = torch.tensor([1.0, 1, 1], device=dev)
    views, out = {}, []
    for r in runs:
        m = json.load(open(os.path.join(r, "metrics.json")))
        scene = m["scene"]
        if scene not in views:
            views.clear(); torch.cuda.empty_cache()
            views[scene] = load_views(os.path.join("data/nerf_synthetic", scene), True, 2, dev)[2]
        model = LocalFactorizedModel.from_state(torch.load(os.path.join(r, "model.pt"), weights_only=False),
                                                device=dev)
        model.backend, model.kernel_precision = "cuda", m.get("kernel_precision", "ieee")
        if args.check and args.prep != "torch":
            worst, n_diff = check(model, views[scene], bg, m.get("samples", 8), model.kernel_precision, args.prep)
            print(f"{r}: prepare_{args.prep} vs prepare on {len(views[scene])} views: tile lists differ in {n_diff}, "
                  f"max pixel diff {worst:.2e}", flush=True)
        ms, prep_ms = bench(model, views[scene], bg, m.get("samples", 8), args.passes, model.kernel_precision,
                            args.prep)
        row = dict(run=r.replace("\\", "/"), scene=scene, primitives=model.N, samples=m.get("samples", 8),
                   hidden=m.get("hidden"), z_bins=m.get("z_bins"), PSNR=m["PSNR"], render_ms=ms, prep_ms=prep_ms,
                   prep=args.prep)
        out.append(row)
        print(f"{row['run']:<45} N={model.N:<5} PSNR {m['PSNR']:.2f}  render {ms:6.2f} ms  (prepare {prep_ms:5.2f})",
              flush=True)
        del model
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
