"""Charts for the Dec 5-6 screening (no GPU). Run from the repo root:
    python results/2026-12-06_fast_screen/figures/make_charts.py
Data: results/2026-12-06_fast_screen/fast_table.md (fast protocol, 3,000 iterations) and the 7K results of
results/2026-12-04_three_scenes/README.md (copied below). Colours: one colour per entity across all charts
(our Dec 5 baseline blue, combo orange, combo_profile aqua; 3DGS in grays)."""
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(OUT, "..", "fast_table.md")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"baseline": "#257de0", "combo": "#f47230", "combo_profile": "#00b894"}
G8, G32, GFULL = "#4d4d4d", "#9a9a9a", "#4d4d4d"
NAME = {"baseline": "Dec 5 baseline", "combo": "combo", "combo_profile": "combo_profile"}
SCENES, BUDGETS = ["lego", "chair", "ficus"], [1000, 2000, 4000, 8000]

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titlecolor": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def load():
    rows = {}
    for line in open(TABLE, encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and re.fullmatch(r"\d+K", c[2] or ""):
            v, s, b = c[0], c[1], int(c[2][:-1]) * 1000
            rows[v, s, b] = dict(psnr=float(c[3]), params=int(c[6]), train=float(c[7]), render=float(c[8]))
    return rows


R = load()


def style(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# 1. PSNR vs budget, one panel per scene (small multiples, shared x)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, s in zip(axes, SCENES):
    for v in C:
        y = [R[v, s, b]["psnr"] for b in BUDGETS]
        ax.plot(range(4), y, color=C[v], lw=2, marker="o", ms=5, mec="white", mew=1.5, label=NAME[v], zorder=3)
    ax.set_xticks(range(4), ["1K", "2K", "4K", "8K"])
    ax.set_title(s.capitalize(), loc="left")
    style(ax)
axes[0].set_ylabel("PSNR (dB)")
axes[1].set_xlabel("primitive budget")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(os.path.join(OUT, "chart_psnr_vs_budget.png"))
plt.close(fig)

# 2. Mean PSNR change vs the Dec 5 baseline, per variant (diverging: blue = better, red = worse)
VAR = ["combo_profile", "reloc_gap", "profile_fix", "combo", "reloc", "h8_k16", "s4", "grow"]
LBL = {"combo_profile": "combo_profile (combo + profile)", "reloc_gap": "relocation with gap",
       "profile_fix": "learnable 2D profile", "combo": "combo (small nets + relocation)",
       "reloc": "relocation, no gap", "h8_k16": "smaller networks (H 8, K 16)", "s4": "4 samples per ray",
       "grow": "start from budget/4, grow"}
stats = []
for v in VAR:
    d = [R[v, s, b]["psnr"] - R["baseline", s, b]["psnr"] for s in SCENES for b in BUDGETS]
    stats.append((v, sum(d) / len(d), sum(x > 0 for x in d)))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, (v, m, w) in enumerate(stats):
    ax.barh(i, m, height=0.55, color="#257de0" if m > 0 else "#ec4647", zorder=3)
    ax.text(m + (0.015 if m > 0 else -0.015), i, f"{m:+.2f} dB, {w}/12 better", va="center",
            ha="left" if m > 0 else "right", color=TEXT, fontsize=9)
ax.set_yticks(range(len(stats)), [LBL[v] for v, _, _ in stats])
ax.invert_yaxis()
ax.axvline(0, color=TEXT2, lw=1)
ax.set_xlim(-1.1, 0.9)
ax.set_xlabel("mean PSNR change vs Dec 5 baseline over 12 scene-budget pairs (dB)")
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.spines["left"].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chart_variant_gains.png"))
plt.close(fig)

# 3. Cost: parameters per primitive, train time, render time (one panel per measure, one axis each)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
for ax, (key, title, fmt) in zip(axes, [("params", "Parameters per primitive", "{:.0f}"),
                                         ("train", "Train time (min, mean of 12)", "{:.1f}"),
                                         ("render", "Render time per view (ms, mean)", "{:.0f}")]):
    vals = [sum(R[v, s, b][key] for s in SCENES for b in BUDGETS) / 12 for v in C]
    ax.bar(range(3), vals, width=0.5, color=list(C.values()), zorder=3)
    for i, x in enumerate(vals):
        ax.text(i, x, fmt.format(x), ha="center", va="bottom", color=TEXT, fontsize=9)
    ax.set_xticks(range(3), [NAME[v] for v in C], fontsize=9)
    ax.set_title(title, loc="left")
    style(ax)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chart_cost.png"))
plt.close(fig)

# 4. Full 7K runs (Dec 4): ours (colour head = the Dec 5 baseline config) at 8K vs 3DGS
#    (results/2026-12-04_three_scenes/README.md). A dot plot: PSNR axes need not start at zero, bars would.
D7 = {"lego": (28.78, 29.17, 32.30, 34.00), "chair": (33.46, 33.35, 35.62, 36.28), "ficus": (30.26, 30.99, 31.47, 31.65)}
SER = [("ours, 8K primitives (Dec 4 model)", C["baseline"], "o"), ("3DGS capped at 8K", G8, "o"),
       ("3DGS capped at 32K", G32, "o"), ("3DGS uncapped (138K-221K)", G8, "D")]
fig, ax = plt.subplots(figsize=(8, 3.8))
off = [-0.3, -0.1, 0.1, 0.3]
for j, (lab, col, mk) in enumerate(SER):
    xs = [i + off[j] for i in range(3)]
    ys = [D7[s][j] for s in SCENES]
    ax.scatter(xs, ys, s=70, marker=mk, color=col if j < 3 else "white", edgecolors=col if j == 3 else "white",
               linewidths=1.8 if j == 3 else 1.5, label=lab, zorder=3)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.35, f"{y:.1f}", ha="center", va="bottom", color=TEXT, fontsize=8.5)
for i in range(3):
    ax.vlines([i + o for o in off], 27, [D7[SCENES[i]][j] for j in range(4)], color=GRID, lw=1, zorder=1)
ax.set_xticks(range(3), [s.capitalize() for s in SCENES])
ax.set_ylim(27, 37.8)
ax.set_xlim(-0.55, 2.55)
ax.set_ylabel("PSNR (dB)")
style(ax)
ax.legend(loc="upper center", frameon=False, ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.22))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chart_vs_3dgs_7k.png"))
plt.close(fig)
for v, m, wins in stats:
    print(f"{v:14s} {m:+.3f} {wins}/12")
print("cost", {v: [round(sum(R[v, s, b][k] for s in SCENES for b in BUDGETS) / 12, 1) for k in ("params", "train", "render")] for v in C})
