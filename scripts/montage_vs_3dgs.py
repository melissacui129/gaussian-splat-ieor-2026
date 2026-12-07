"""
Side-by-side test views: ground truth | capped 3DGS | ours, one row per scene, at one primitive budget (2026-12-07).

    python scripts/montage_vs_3dgs.py --variant code8_xyz4 --budget 2 --out results/<dir>/views_2k.png

For each scene the view shown is the one whose PSNR difference (ours - 3DGS) is the median over the test views
whose render we saved (train_factorized.py saves a few), so the picture is typical rather than picked. Inputs: our renders/r_<i>_gt_vs_ours.png (GT | ours) and
per_view.csv; 3DGS test/ours_7000/renders/<i>.png and per_view.json. The ground truth of the two is checked to
be the same image.
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENES = ["lego", "chair", "ficus"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="code8_xyz4")
    ap.add_argument("--budget", type=int, default=2, help="thousands of primitives")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    rows = []
    for s in SCENES:
        ours_dir = f"output/full/{a.variant}/{s}_{a.budget}k_s0"
        k_dir = f"output/kerbl_{s}_melissa_{a.budget}k"
        ours = {r["view"]: float(r["PSNR"]) for r in csv.DictReader(open(os.path.join(ours_dir, "per_view.csv")))}
        kpv = json.load(open(os.path.join(k_dir, "per_view.json")))["ours_7000"]["PSNR"]   # {"00000.png": psnr}
        saved = {int(f.split("_")[1]) for f in os.listdir(os.path.join(ours_dir, "renders"))}  # views with a saved render
        diffs = sorted((ours[f"r_{int(f[:5])}"] - p, int(f[:5])) for f, p in kpv.items() if int(f[:5]) in saved)
        d, i = diffs[len(diffs) // 2]
        pair = np.asarray(Image.open(os.path.join(ours_dir, "renders", f"r_{i}_gt_vs_ours.png")).convert("RGB"))
        w = pair.shape[1] // 2
        gt, mine = pair[:, :w], pair[:, w:]
        gt_k = np.asarray(Image.open(os.path.join(k_dir, "test/ours_7000/gt", f"{i:05d}.png")).convert("RGB"))
        assert np.abs(gt.astype(int) - gt_k.astype(int)).max() <= 1, f"{s}: ground truths differ for view {i}"
        theirs = np.asarray(Image.open(os.path.join(k_dir, "test/ours_7000/renders", f"{i:05d}.png")).convert("RGB"))
        rows.append((s, i, [(gt, "ground truth"), (theirs, f"3DGS capped {a.budget}K: {kpv[f'{i:05d}.png']:.2f} dB"),
                            (mine, f"ours {a.budget}K: {ours[f'r_{i}']:.2f} dB")]))
    H, W, top = 400, 400, 30
    canvas = Image.new("RGB", (3 * W, len(rows) * (H + top)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (s, i, cells) in enumerate(rows):
        for c, (img, label) in enumerate(cells):
            canvas.paste(Image.fromarray(img), (c * W, r * (H + top) + top))
            draw.text((c * W + 8, r * (H + top) + 6), f"{s} view {i}: {label}" if c == 0 else label,
                      fill="#1f1f1f", font=font)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    canvas.save(a.out)
    print("wrote", a.out, [(s, i) for s, i, _ in rows])


if __name__ == "__main__":
    main()
