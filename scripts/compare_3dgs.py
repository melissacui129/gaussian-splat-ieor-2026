"""
Our full 7K runs vs paper-era 3DGS on the same laptop, at equal primitive count and at equal parameter count.

    python scripts/compare_3dgs.py [--out results/<dir>/vs_3dgs.md] [--tag _xyz4]

Inputs (all 400x400, white background, 200 test views, 7,000 iterations):
  3DGS:  output/kerbl_<scene>_melissa_<N>k/ (capped at N thousand Gaussians) and _full/ (uncapped):
         results.json (PSNR / SSIM / LPIPS), stats.json (Gaussians, parameters, render ms), train_time.txt;
         with --tag T, the runs output/kerbl_<scene>_melissa_<N>k<T>/ instead (3DGS with changed settings,
         scripts/run_kerbl_local.sh TAG=..., e.g. the position learning-rate sweep of 2026-12-07)
  ours:  output/full/<variant>/<scene>_<N>k_s0/metrics.json, plus the Dec 4 8K runs of the baseline model in
         output/three_scenes/<scene>_rand_color_8k_s0/ (counted as variant "baseline")
Equal parameters: 3DGS PSNR at our run's total parameter count, interpolated linearly in log(parameters)
between the two nearest 3DGS runs (blank when outside the range of the 3DGS runs).
"""
import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

SCENES = ["lego", "chair", "ficus"]


def load_3dgs(tag=""):
    """3DGS runs with paper settings (tag ""), or with the extra settings of a tag such as "_xyz4"."""
    g = defaultdict(dict)                        # scene -> label -> dict
    for d in glob.glob("output/kerbl_*_melissa_*"):
        m = re.match(r"kerbl_(\w+?)_melissa_(\d+k|full)(_\w+)?$", os.path.basename(d))
        if not (m and (m.group(3) or "") == tag and os.path.exists(os.path.join(d, "stats.json"))):
            continue
        r = json.load(open(os.path.join(d, "results.json")))["ours_7000"]
        st = json.load(open(os.path.join(d, "stats.json")))
        t = os.path.join(d, "train_time.txt")
        secs = int(open(t).read().split()[1]) if os.path.exists(t) else None
        g[m.group(1)][m.group(2)] = dict(PSNR=r["PSNR"], SSIM=r["SSIM"], LPIPS=r["LPIPS"], prims=st["gaussians"],
                                         params=st["trainable_parameters"], render=st["render_ms_median"],
                                         train=secs / 60 if secs else None)
    return g


def load_ours(seed=0):
    o = defaultdict(dict)                        # variant -> (scene, k) -> metrics
    for f in glob.glob("output/full/*/*/metrics.json"):
        v = os.path.basename(os.path.dirname(os.path.dirname(f)))
        m = re.match(rf"(\w+?)_(\d+)k_s{seed}$", os.path.basename(os.path.dirname(f)))
        if m:
            o[v][m.group(1), int(m.group(2))] = json.load(open(f))
    for f in glob.glob(f"output/three_scenes/*_rand_color_8k_s{seed}/metrics.json"):
        s = os.path.basename(os.path.dirname(f)).split("_")[0]
        o["baseline"].setdefault((s, 8), json.load(open(f)))
    return o


def average_seeds(per_seed):
    """Mean PSNR / SSIM / LPIPS over seeds of the runs present for every seed (other fields from the first seed)."""
    out = defaultdict(dict)
    for a in per_seed[0]:
        for key, d in per_seed[0][a].items():
            ds = [ps[a].get(key) for ps in per_seed]
            if all(ds):
                out[a][key] = dict(d, **{m: sum(x[m] for x in ds) / len(ds) for m in ("PSNR", "SSIM", "LPIPS")})
    return out


def psnr_at_params(runs, p):
    pts = sorted((r["params"], r["PSNR"]) for r in runs.values())
    for (p0, y0), (p1, y1) in zip(pts, pts[1:]):
        if p0 <= p <= p1:
            w = (math.log(p) - math.log(p0)) / (math.log(p1) - math.log(p0))
            return y0 + w * (y1 - y0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="", help="compare against 3DGS runs with this tag (e.g. _xyz4) instead")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="average over these seeds (ours: <scene>_<N>k_s<seed>; 3DGS: tag _s<seed> for seed > 0, "
                         "scripts/full_queue_seed1_2026-12-07.sh); only runs present for every seed are shown")
    args = ap.parse_args()
    gs = [load_3dgs(args.tag + (f"_s{sd}" if sd else "")) for sd in args.seeds]
    os_ = [load_ours(sd) for sd in args.seeds]
    g, o = (gs[0], os_[0]) if len(args.seeds) == 1 else (average_seeds(gs), average_seeds(os_))
    variants = sorted(o, key=lambda v: (v != "combo_profile", v))
    L = ["## Equal primitive count (PSNR / SSIM / LPIPS; difference to capped 3DGS in PSNR)", ""]
    L += ["| scene | budget | 3DGS capped | " + " | ".join(variants) + " |", "|---|---|---|" + "---|" * len(variants)]
    wins = defaultdict(list)
    for s in SCENES:
        for k in (1, 2, 4, 8):
            ref = g[s].get(f"{k}k")
            cells = []
            for v in variants:
                d = o[v].get((s, k))
                if not d:
                    cells.append("")
                    continue
                txt = f"{d['PSNR']:.2f} / {d['SSIM']:.3f} / {d['LPIPS']:.3f}"
                if ref:
                    diff = d["PSNR"] - ref["PSNR"]
                    wins[v].append((diff, d["SSIM"] > ref["SSIM"], d["LPIPS"] < ref["LPIPS"]))
                    txt += f" ({diff:+.2f})"
                cells.append(txt)
            r = f"{ref['PSNR']:.2f} / {ref['SSIM']:.3f} / {ref['LPIPS']:.3f}" if ref else ""
            L.append(f"| {s} | {k}K | {r} | " + " | ".join(cells) + " |")
    L += ["", "| variant | pairs | mean PSNR diff | PSNR wins | SSIM wins | LPIPS wins |", "|---|---|---|---|---|---|"]
    for v in variants:
        w = wins[v]
        if w:
            L.append(f"| {v} | {len(w)} | {sum(x[0] for x in w) / len(w):+.2f} | {sum(x[0] > 0 for x in w)} | "
                     f"{sum(x[1] for x in w)} | {sum(x[2] for x in w)} |")
    if len(args.seeds) > 1:
        L += ["", f"## PSNR difference to capped 3DGS per seed (seeds {args.seeds}; ours seed n vs 3DGS seed n)", "",
              "| variant | scene | budget | " + " | ".join(f"seed {sd}" for sd in args.seeds) + " | mean |",
              "|---|---|---|" + "---|" * (len(args.seeds) + 1)]
        for v in variants:
            for (sc, k) in sorted(o[v]):
                diffs = [os_[i][v][sc, k]["PSNR"] - gs[i][sc][f"{k}k"]["PSNR"] for i in range(len(args.seeds))
                         if f"{k}k" in gs[i][sc]]
                if len(diffs) == len(args.seeds):
                    L.append(f"| {v} | {sc} | {k}K | " + " | ".join(f"{x:+.2f}" for x in diffs)
                             + f" | {sum(diffs) / len(diffs):+.2f} |")
    L += ["", "## Equal parameter count (our total parameters, 3DGS PSNR interpolated at that count)", "",
          "| variant | scene | budget | params | ours PSNR | 3DGS PSNR at same params | diff |", "|---|---|---|---|---|---|---|"]
    for v in variants:
        for (s, k), d in sorted(o[v].items()):
            p = d["trainable_parameters"]
            ref = psnr_at_params(g[s], p) if g[s] else None
            L.append(f"| {v} | {s} | {k}K | {p / 1e6:.2f}M | {d['PSNR']:.2f} | "
                     + (f"{ref:.2f} | {d['PSNR'] - ref:+.2f} |" if ref is not None else " | |"))
    L += ["", "## 3DGS runs (same laptop)", "", "| scene | run | Gaussians | params | PSNR | SSIM | LPIPS | train min | render ms |",
          "|---|---|---|---|---|---|---|---|---|"]
    order = lambda lab: 1e9 if lab == "full" else int(lab[:-1])
    for s in SCENES:
        for lab in sorted(g[s], key=order):
            r = g[s][lab]
            L.append(f"| {s} | {lab} | {r['prims']} | {r['params'] / 1e6:.2f}M | {r['PSNR']:.2f} | {r['SSIM']:.3f} | "
                     f"{r['LPIPS']:.3f} | {r['train'] or 0:.1f} | {r['render']:.1f} |")
    L += ["", "## Ours: cost", "", "| variant | scene | budget | params/prim | train min | render ms |", "|---|---|---|---|---|---|"]
    for v in variants:
        for (s, k), d in sorted(o[v].items()):
            L.append(f"| {v} | {s} | {k}K | {d['params_per_primitive']:.0f} | {d['train_minutes']:.1f} | "
                     f"{d['render_ms_median']:.1f} |")
    text = "\n".join(L)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
