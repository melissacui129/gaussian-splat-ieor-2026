"""
PSNR on training views vs test views, to measure overfitting (2026-12-07).

    python scripts/train_view_psnr.py output/full/combo_profile/lego_1k_s0 [...]      # our runs (model.pt)
    # 3DGS runs: run from the 3DGS checkout with its extensions on PYTHONPATH (see scripts/run_kerbl_local.sh)
    python scripts/train_view_psnr.py --kerbl output/kerbl_lego_melissa_1k [...]

Every 4th training view (25 of 100) at 400x400, white background, 8-bit quantised as in the test metrics.
Prints train PSNR, test PSNR (from metrics.json / results.json) and the gap.
"""
import argparse
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


def ours(run, every):
    sys.path.insert(0, REPO)
    import factorized_compat  # noqa: F401
    from train_factorized import load_views, tile_renderer
    from gaussian_renderer.factorized_tiles import prepare as prepare_tiles
    from scene.factorized_local import LocalFactorizedModel
    m = json.load(open(os.path.join(run, "metrics.json")))
    args = json.loads(open(os.path.join(run, "log.txt")).readline().split("args:", 1)[1])
    model = LocalFactorizedModel.from_state(torch.load(os.path.join(run, "model.pt"), weights_only=False))
    model.backend, model.kernel_precision = "cuda", "ieee"
    _, train, _, _ = load_views(os.path.join(REPO, args["source"]), True, args["resolution"], "cuda")
    bg = torch.ones(3, device="cuda")
    vals = []
    with torch.no_grad():
        for v in train[::every]:
            img = tile_renderer("cuda")(*prepare_tiles(model, v["cam"]), v["cam"], bg, args["samples"], 0.0)
            pred = (img.clamp(0, 1) * 255).round() / 255
            vals.append(psnr(pred, v["img"].permute(2, 0, 1).float() / 255))
    return sum(vals) / len(vals), m["PSNR"]


def kerbl(run, every):
    from argparse import Namespace
    sys.path.insert(0, os.getcwd())          # the 3DGS checkout (its gaussian_renderer / scene, not ours)
    from gaussian_renderer import render
    from scene import Scene, GaussianModel
    cfg = eval(open(os.path.join(run, "cfg_args")).read())
    cfg.model_path = run
    g = GaussianModel(cfg.sh_degree)
    scene = Scene(cfg, g, load_iteration=7000, shuffle=False)
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    bg = torch.ones(3, device="cuda")
    vals = []
    with torch.no_grad():
        for c in scene.getTrainCameras()[::every]:
            pred = (render(c, g, pipe, bg)["render"].clamp(0, 1) * 255).round() / 255
            vals.append(psnr(pred, c.original_image.cuda()))
    test = json.load(open(os.path.join(run, "results.json")))["ours_7000"]["PSNR"]
    return sum(vals) / len(vals), test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--kerbl", action="store_true")
    ap.add_argument("--every", type=int, default=4)
    a = ap.parse_args()
    for r in a.runs:
        tr, te = (kerbl if a.kerbl else ours)(os.path.abspath(r), a.every)
        print(f"{r}: train {tr:.2f}  test {te:.2f}  gap {tr - te:+.2f}", flush=True)


if __name__ == "__main__":
    main()
