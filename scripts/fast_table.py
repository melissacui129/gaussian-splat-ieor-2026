"""
Table of the fast-test runs (scripts/run_fast.sh): PSNR / SSIM / LPIPS, training minutes, render ms,
parameters per primitive, per (variant, scene, budget), and for each variant its PSNR difference to the
baseline on every (scene, budget) pair with the number of pairs it wins.

    python scripts/fast_table.py [--base baseline] [--out results/<dir>/fast_table.md]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="output/fast")
    ap.add_argument("--base", default="baseline")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs = defaultdict(dict)                     # variant -> (scene, budget_k, seed) -> metrics
    for f in glob.glob(os.path.join(args.root, "*", "*", "metrics.json")):
        variant = os.path.basename(os.path.dirname(os.path.dirname(f)))
        m = re.match(r"(\w+?)_(\d+)k_s(\d+)$", os.path.basename(os.path.dirname(f)))
        if m:
            runs[variant][(m.group(1), int(m.group(2)), int(m.group(3)))] = json.load(open(f))
    lines = ["| variant | scene | budget | PSNR | SSIM | LPIPS | params/prim | train min | render ms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v in sorted(runs, key=lambda x: (x != args.base, x)):
        for (s, b, seed), d in sorted(runs[v].items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            lines.append(f"| {v} | {s} | {b}K | {d['PSNR']:.2f} | {d['SSIM']:.3f} | {d['LPIPS']:.3f} | "
                         f"{d.get('params_per_primitive', 0):.0f} | {d['train_minutes']:.1f} | "
                         f"{d['render_ms_median']:.1f} |")
    base = runs.get(args.base, {})
    if base:
        lines += ["", f"PSNR difference to `{args.base}` per (scene, budget); wins = pairs better by > 0:", "",
                  "| variant | " + " | ".join(f"{s} {b}K" for s, b, _ in sorted(base)) + " | mean | wins |",
                  "|---|" + "---|" * (len(base) + 2)]
        for v in sorted(runs):
            if v == args.base:
                continue
            diffs = [runs[v][k]["PSNR"] - base[k]["PSNR"] if k in runs[v] else None for k in sorted(base)]
            got = [x for x in diffs if x is not None]
            if not got:
                continue
            cells = " | ".join("" if x is None else f"{x:+.2f}" for x in diffs)
            lines.append(f"| {v} | {cells} | {sum(got) / len(got):+.2f} | {sum(x > 0 for x in got)}/{len(got)} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
