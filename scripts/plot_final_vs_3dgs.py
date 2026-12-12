"""
Final model vs capped 3DGS, all budgets, 2-seed means (2026-12-12).

Top row: test PSNR against primitive count, one panel per scene; bottom row: LPIPS. Each point is the mean of
seeds 0 and 1; the thin vertical bar spans the two seeds. Series:
  - 3DGS capped at N Gaussians (paper settings): output/kerbl_<scene>_melissa_<N>k[_s1]/
  - ours before relocation tuning (code8 + position lr x4, Dec 7): output/full/code8_xyz4/  (1K-8K)
  - ours, final (cosine relocation from 20%): output/full/code8_xyz4_cos20/                  (1K-16K)

    python scripts/plot_final_vs_3dgs.py --out results/2026-12-12_final/psnr_lpips_vs_3dgs.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

SCENES = ["lego", "chair", "ficus"]
BUDGETS = [1, 2, 3, 4, 6, 8, 16]
# categorical slots of the reference palette (dataviz skill), same entity -> same colour as the Dec 7 charts
SERIES = [("3dgs", "3DGS, capped", "#257de0"),
          ("code8_xyz4", "ours, Dec 7 (code8 + position lr x4)", "#00b894"),
          ("code8_xyz4_cos20", "ours, final (+ cosine relocation)", "#f47230")]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"


def metrics(key, scene, k, seed):
    if key == "3dgs":
        p = f"output/kerbl_{scene}_melissa_{k}k" + ("_s1" if seed else "") + "/results.json"
        return json.load(open(p))["ours_7000"] if os.path.exists(p) else None
    p = f"output/full/{key}/{scene}_{k}k_s{seed}/metrics.json"
    return json.load(open(p)) if os.path.exists(p) else None


def points(key, scene, metric):
    out = []
    for k in BUDGETS:
        ms = [metrics(key, scene, k, z) for z in (0, 1)]
        if all(ms):
            v = [m[metric] for m in ms]
            out.append((k * 1000, sum(v) / 2, min(v), max(v)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                         "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for row, (metric, label) in enumerate((("PSNR", "test PSNR (dB), higher is better"),
                                           ("LPIPS", "test LPIPS, lower is better"))):
        for j, s in enumerate(SCENES):
            ax = axes[row, j]
            for key, name, color in SERIES:
                pts = points(key, s, metric)
                if not pts:
                    continue
                x = [p[0] for p in pts]
                ax.vlines(x, [p[2] for p in pts], [p[3] for p in pts], color=color, lw=1.2, alpha=0.6)
                ax.plot(x, [p[1] for p in pts], "-o", color=color, lw=2, ms=6, markeredgecolor="white",
                        markeredgewidth=1.5, label=name)
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xticks([b * 1000 for b in BUDGETS], [f"{b}K" for b in BUDGETS])
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_xlabel("primitives (log scale)")
            if j == 0:
                ax.set_ylabel(label)
            ax.set_title(f"{s.capitalize()}: {metric} vs primitives", loc="left", fontsize=11)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=len(lab), frameon=False)
    fig.text(0.5, -0.01, "Points: mean of 2 seeds; bars: seed range. Full 7K-iteration protocol, 400x400, same laptop.",
             ha="center", color=MUTED, fontsize=9)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
