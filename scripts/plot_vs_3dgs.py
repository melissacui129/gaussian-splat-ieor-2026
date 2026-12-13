"""
PSNR of our full 7K runs vs capped 3DGS (same laptop), per scene: against primitive count (top row) and against
total trainable parameters (bottom row). Inputs as scripts/compare_3dgs.py.

    python scripts/plot_vs_3dgs.py --variants code8 code8_xyz4 --out results/<dir>/psnr_vs_3dgs.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_3dgs import SCENES, load_3dgs, load_ours  # noqa: E402

# categorical slots of the reference palette (dataviz skill); each series keeps its colour whatever is plotted
COLOR = {"3dgs": "#257de0", "code8": "#f47230", "code8_xyz4": "#00b894", "combo_profile": "#f2a600",
         "combo_profile_xyz4": "#ee7fac"}
TEXT, GRID = "#1f1f1f", "#e3e3e3"
LABELS = {"code8": "ours, code8", "code8_xyz4": "ours, code8 + position lr x4",
          "combo_profile": "ours, combo_profile", "combo_profile_xyz4": "ours, combo_profile + position lr x4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["code8", "code8_xyz4"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g, o = load_3dgs(), load_ours()
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                         "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for j, s in enumerate(SCENES):
        capped = sorted((r["prims"], r["params"], r["PSNR"]) for lab, r in g[s].items() if lab in ("1k", "2k", "4k", "8k"))
        series = [("3dgs", "3DGS capped (paper settings)", capped)]
        for v in a.variants:
            pts = sorted((k * 1000, d["trainable_parameters"], d["PSNR"]) for (sc, k), d in o.get(v, {}).items() if sc == s)
            series.append((v, LABELS.get(v, v), pts))
        for row, xi, xlabel in ((0, 0, "primitives"), (1, 1, "trainable parameters")):
            ax = axes[row, j]
            for key, name, pts in series:
                if pts:
                    ax.plot([p[xi] for p in pts], [p[2] for p in pts], "-o", color=COLOR.get(key, "#8a8a8a"), lw=2, ms=6,
                            markeredgecolor="white", markeredgewidth=1.5, label=name)
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            if row == 0:
                ax.set_xticks([1000, 2000, 4000, 8000], ["1K", "2K", "4K", "8K"])
            else:
                t = [5e4, 1e5, 2e5, 5e5, 1e6, 2e6]
                ax.set_xticks(t, ["50K", "100K", "200K", "500K", "1M", "2M"])
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_xlabel(xlabel + " (log scale)")
            if j == 0:
                ax.set_ylabel("test PSNR (dB)")
            ax.set_title(f"{s.capitalize()}: PSNR vs {xlabel}", loc="left", fontsize=11)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=len(lab), frameon=False)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
