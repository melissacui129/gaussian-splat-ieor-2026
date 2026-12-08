"""Side-by-side figures from saved renders (no GPU). Run from the repo root:
    python results/2026-12-06_fast_screen/figures/make_figures.py
Ours: output/<run>/renders/r_<v>_gt_vs_ours.png (left half GT, right half ours).
3DGS: output/kerbl_<scene>_melissa_<cap>/test/ours_7000/renders/<v:05d>.png (test views in the same order)."""
import csv, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.dirname(os.path.abspath(__file__))
try:
    FONT = ImageFont.truetype("arial.ttf", 22); SMALL = ImageFont.truetype("arial.ttf", 18)
except OSError:
    FONT = SMALL = ImageFont.load_default()


def ours(run, v):
    im = Image.open(f"output/{run}/renders/r_{v}_gt_vs_ours.png").convert("RGB")
    w = im.width // 2
    return im.crop((0, 0, w, im.height)), im.crop((w, 0, im.width, im.height))


def view_psnr(run, v):
    with open(f"output/{run}/per_view.csv") as f:
        for r in csv.DictReader(f):
            if r["view"] == f"r_{v}":
                return float(r["PSNR"])


def kerbl(scene, cap, v):
    """3DGS render of test view v and its PSNR against 3DGS's own saved ground truth."""
    d = f"output/kerbl_{scene}_melissa_{cap}/test/ours_7000"
    im = Image.open(f"{d}/renders/{v:05d}.png").convert("RGB")
    a, b = (np.asarray(x, dtype=np.float64) / 255 for x in (im, Image.open(f"{d}/gt/{v:05d}.png").convert("RGB")))
    return im, -10 * np.log10(((a - b) ** 2).mean())


def bbox(ims, margin=8):
    """Common bounding box of the non-white pixels of all images (to cut the white margins)."""
    m = np.zeros(np.asarray(ims[0]).shape[:2], bool)
    for im in ims:
        m |= (np.asarray(im.convert("RGB")) < 245).any(2)
    ys, xs = np.nonzero(m)
    h, w = m.shape
    return (max(xs.min() - margin, 0), max(ys.min() - margin, 0), min(xs.max() + margin, w), min(ys.max() + margin, h))


def grid(rows, col_titles, row_titles, path, crop=None, zoom=1):
    """rows: list of lists of (image, caption)."""
    if crop is None:                 # one crop per row (same for every column), to the object
        crops = [bbox([im for im, _ in r]) for r in rows]
        side = max(max(c[2] - c[0], c[3] - c[1]) for c in crops)
        W0, H0 = rows[0][0][0].size
        side = min(side, W0, H0)
        def square(c):               # square of that side around the box, moved inside the image
            x = min(max((c[0] + c[2] - side) // 2, 0), W0 - side)
            y = min(max((c[1] + c[3] - side) // 2, 0), H0 - side)
            return (x, y, x + side, y + side)
        crops = [square(c) for c in crops]
    else:
        crops = [crop] * len(rows)
    tiles = [[im.crop(crops[i]) for im, _ in r] for i, r in enumerate(rows)]
    tw, th = tiles[0][0].width * zoom, tiles[0][0].height * zoom
    left, top, cap_h, pad = (110 if row_titles else 0), 40, 26, 6
    W = left + len(col_titles) * (tw + pad); H = top + len(rows) * (th + cap_h + pad)
    can = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(can)
    for j, t in enumerate(col_titles):
        d.text((left + j * (tw + pad) + tw // 2, top // 2), t, fill="black", font=FONT, anchor="mm")
    for i, r in enumerate(rows):
        y = top + i * (th + cap_h + pad)
        if row_titles:
            d.text((left // 2, y + th // 2), row_titles[i], fill="black", font=FONT, anchor="mm")
        for j, (im, cap) in enumerate(r):
            x = left + j * (tw + pad)
            can.paste(tiles[i][j].resize((tw, th), Image.LANCZOS), (x, y))
            if cap:
                d.text((x + tw // 2, y + th + cap_h // 2), cap, fill="black", font=SMALL, anchor="mm")
    can.save(path); print(path, can.size)


V = {"lego": 0, "chair": 2, "ficus": 1}
B = [("1k", "1K"), ("2k", "2K"), ("4k", "4K"), ("8k", "8K")]

# 1. combo_profile across budgets (fast protocol, 3,000 iterations)
rows = []
for s, v in V.items():
    gt, _ = ours(f"fast/combo_profile/{s}_1k_s0", v)
    r = [(gt, "")]
    for b, _ in B:
        run = f"fast/combo_profile/{s}_{b}_s0"
        r.append((ours(run, v)[1], f"{view_psnr(run, v):.2f} dB"))
    rows.append(r)
grid(rows, ["ground truth"] + [f"{t} primitives" for _, t in B], list(V), f"{OUT}/1_budgets_combo_profile.png")

# 2. Dec 5 baseline vs combo_profile at small budgets, zoomed crop (fast protocol)
for s, v, crop in (("lego", 0, (100, 120, 300, 320)), ("ficus", 1, (110, 60, 290, 240))):
    rows = []
    for b, t in B[:3]:
        a, c = f"fast/baseline/{s}_{b}_s0", f"fast/combo_profile/{s}_{b}_s0"
        gt, _ = ours(a, v)
        rows.append([(gt, ""), (ours(a, v)[1], f"{view_psnr(a, v):.2f} dB"), (ours(c, v)[1], f"{view_psnr(c, v):.2f} dB")])
    grid(rows, ["ground truth", "Dec 5 baseline", "combo_profile"], [t for _, t in B[:3]],
         f"{OUT}/2_baseline_vs_combo_profile_{s}_crop.png", crop=crop, zoom=2)

# 3. vs 3DGS at 7,000 iterations (Dec 4 runs; combo_profile not run at 7K yet)
rows = []
for s, v in (("lego", 0), ("chair", 2)):
    run = f"three_scenes/{s}_rand_color_8k_s0"
    gt, o = ours(run, v)
    k8, p8 = kerbl(s, "8k", v); kf, pf = kerbl(s, "full", v)
    rows.append([(gt, ""), (o, f"{view_psnr(run, v):.2f} dB"), (k8, f"{p8:.2f} dB"), (kf, f"{pf:.2f} dB")])
grid(rows, ["ground truth", "ours 8K (Dec 4)", "3DGS capped 8K", "3DGS uncapped"], ["lego", "chair"],
     f"{OUT}/3_ours_vs_3dgs_7k.png")
lego_rows = [[(im, "") for im, _ in rows[0]]]
grid(lego_rows, ["ground truth", "ours 8K (Dec 4)", "3DGS capped 8K", "3DGS uncapped (221K)"], None,
     f"{OUT}/3b_ours_vs_3dgs_7k_lego_crop.png", crop=(100, 120, 300, 320), zoom=2)
