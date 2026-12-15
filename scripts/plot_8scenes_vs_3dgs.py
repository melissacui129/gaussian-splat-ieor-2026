"""
Frozen model vs capped 3DGS on all 8 NeRF-Synthetic scenes, seed 0 (2026-12-14).

One panel per scene: test PSNR against primitive count (log scale), 1K-16K. Each panel has its own y-axis because the
scenes differ in difficulty. Series (same colours as results/2026-12-12_final):
  - 3DGS capped at N Gaussians (paper settings): output/kerbl_<scene>_melissa_<N>k/
  - ours, frozen model (main @ 61224ca):         output/full/code8_xyz4_cos20/<scene>_<N>k_s0/
Ship 16K was not run.

    python scripts/plot_8scenes_vs_3dgs.py --out results/2026-12-14_8scenes/psnr_vs_3dgs_8scenes.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

SCENES = ["lego", "chair", "ficus", "drums", "hotdog", "materials", "mic", "ship"]
NEW = {"drums", "hotdog", "materials", "mic", "ship"}
BUDGETS = [1, 2, 4, 8, 16]
SERIES = [("3dgs", "3DGS, capped", "#257de0"), ("ours", "ours (frozen model)", "#f47230")]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"


def psnr(key, scene, k):
    if key == "3dgs":
        p = f"output/kerbl_{scene}_melissa_{k}k/results.json"
        return json.load(open(p))["ours_7000"]["PSNR"] if os.path.exists(p) else None
    p = f"output/full/code8_xyz4_cos20/{scene}_{k}k_s0/metrics.json"
    return json.load(open(p))["PSNR"] if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                         "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), constrained_layout=True)
    for ax, s in zip(axes.flat, SCENES):
        for key, name, color in SERIES:
            pts = [(k * 1000, v) for k in BUDGETS if (v := psnr(key, s, k)) is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=color, lw=2, ms=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([b * 1000 for b in BUDGETS], [f"{b}K" for b in BUDGETS])
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(s.capitalize() + ("  (new scene)" if s in NEW else ""), loc="left", fontsize=11)
        if s in ("lego", "hotdog"):
            ax.set_ylabel("test PSNR (dB)")
        if s in ("hotdog", "materials", "mic", "ship"):
            ax.set_xlabel("primitives (log scale)")
    axes[1, 3].annotate("16K not run", xy=(0.97, 0.05), xycoords="axes fraction", ha="right", color=MUTED, fontsize=9)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=len(lab), frameon=False)
    fig.text(0.5, -0.03, "Seed 0, full 7K-iteration protocol, 400x400, all 200 test views, both methods on the same "
             "laptop GPU. Higher is better.", ha="center", color=MUTED, fontsize=9)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
