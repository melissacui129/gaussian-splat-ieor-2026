"""
Generate 3-way side-by-side renders (Ground Truth | Capped 3DGS | Factorized Ours)
and a full metrics comparison table from two finished run directories.

Expects:
  --ours_dir:  output directory from train_factorized.py (has metrics.json, per_view.csv, renders/)
  --kerbl_dir: output directory from capped 3DGS baseline (has metrics.json and renders/ or test renders)

Usage:
    python scripts/compare_vs_3dgs.py \
        --ours_dir output/fact_lego_4k \
        --kerbl_dir output/3dgs_lego_4k \
        --out_dir output/compare_lego_4k \
        --view r_2
"""
import argparse, csv, json, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_per_view(path):
    csv_path = os.path.join(path, "per_view.csv")
    if not os.path.exists(csv_path):
        return {}
    with open(csv_path) as f:
        return {row["view"]: row for row in csv.DictReader(f)}


def find_render_pair(folder, view_name=None):
    """Loads side-by-side *_gt_vs_*.png saved by train_factorized.py / baseline notebook
    and splits it into (gt_img, pred_img)."""
    rdir = os.path.join(folder, "renders")
    files = sorted(f for f in os.listdir(rdir) if f.endswith(".png"))
    if not files:
        raise FileNotFoundError(f"No PNG renders found in {rdir}")
    chosen = files[0]
    if view_name:
        matches = [f for f in files if f.startswith(view_name)]
        if matches:
            chosen = matches[0]
    im = Image.open(os.path.join(rdir, chosen)).convert("RGB")
    w, h = im.size
    # train_factorized.py saves [GT | PRED] horizontally concatenated (2*W x H)
    if w == 2 * h:
        return chosen.split("_gt_")[0], im.crop((0, 0, h, h)), im.crop((h, 0, w, h))
    return os.path.splitext(chosen)[0], None, im


def add_header(img, text, bar_h=28):
    w, h = img.size
    canvas = Image.new("RGB", (w, h + bar_h), (255, 255, 255))
    canvas.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), text, fill=(20, 20, 20))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours_dir", required=True)
    ap.add_argument("--kerbl_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--view", default=None, help="test view prefix, e.g. r_2 (default: first saved view)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    m_ours = load_json(os.path.join(args.ours_dir, "metrics.json"))
    m_kerbl = load_json(os.path.join(args.kerbl_dir, "metrics.json"))
    pv_ours = load_per_view(args.ours_dir)
    pv_kerbl = load_per_view(args.kerbl_dir)

    # 1. Build 3-way side-by-side image: Ground Truth | 3DGS (Kerbl) | Ours
    v_name, gt_img, ours_img = find_render_pair(args.ours_dir, args.view)
    _, gt_k, kerbl_img = find_render_pair(args.kerbl_dir, v_name)
    if gt_img is None:
        gt_img = gt_k
    if kerbl_img.size != ours_img.size:
        kerbl_img = kerbl_img.resize(ours_img.size, Image.Resampling.BILINEAR)

    k_psnr = f" ({float(pv_kerbl[v_name]['PSNR']):.2f} dB)" if v_name in pv_kerbl else ""
    o_psnr = f" ({float(pv_ours[v_name]['PSNR']):.2f} dB)" if v_name in pv_ours else ""

    p_gt = add_header(gt_img, f"Ground Truth ({v_name})")
    p_kb = add_header(kerbl_img, f"3DGS Capped{k_psnr}")
    p_ou = add_header(ours_img, f"Ours (Factorized){o_psnr}")

    gap = 8
    W, H = p_gt.size
    triptych = Image.new("RGB", (W * 3 + gap * 2, H), (240, 240, 240))
    triptych.paste(p_gt, (0, 0))
    triptych.paste(p_kb, (W + gap, 0))
    triptych.paste(p_ou, (2 * (W + gap), 0))
    img_out = os.path.join(args.out_dir, f"{v_name}_gt_vs_3dgs_vs_ours.png")
    triptych.save(img_out)

    # 2. Build full metrics comparison table
    def fmt(d, key, spec=".2f"):
        v = d.get(key)
        return "N/A" if v is None else format(float(v), spec)

    def diff_str(key, spec="+.2f", higher_better=True):
        a, b = m_ours.get(key), m_kerbl.get(key)
        if a is None or b is None:
            return "N/A"
        delta = float(a) - float(b)
        return format(delta, spec)

    rows = [
        ("Primitives", fmt(m_kerbl, "primitives", ".0f"), fmt(m_ours, "primitives", ".0f"), diff_str("primitives", "+.0f")),
        ("Params / Prim", fmt(m_kerbl, "params_per_primitive", ".1f"), fmt(m_ours, "params_per_primitive", ".1f"), diff_str("params_per_primitive", "+.1f")),
        ("Model Size (MiB)", fmt(m_kerbl, "model_MiB", ".2f"), fmt(m_ours, "model_MiB", ".2f"), diff_str("model_MiB", "+.2f")),
        ("PSNR (dB) ↑", fmt(m_kerbl, "PSNR", ".2f"), fmt(m_ours, "PSNR", ".2f"), diff_str("PSNR", "+.2f")),
        ("SSIM ↑", fmt(m_kerbl, "SSIM", ".4f"), fmt(m_ours, "SSIM", ".4f"), diff_str("SSIM", "+.4f")),
        ("LPIPS ↓", fmt(m_kerbl, "LPIPS", ".4f"), fmt(m_ours, "LPIPS", ".4f"), diff_str("LPIPS", "+.4f")),
        ("Render Time (ms) ↓", fmt(m_kerbl, "render_ms_median", ".2f"), fmt(m_ours, "render_ms_median", ".2f"), diff_str("render_ms_median", "+.2f")),
        ("Render FPS ↑", fmt(m_kerbl, "render_fps", ".1f"), fmt(m_ours, "render_fps", ".1f"), diff_str("render_fps", "+.1f")),
        ("Train Time (min) ↓", fmt(m_kerbl, "train_minutes", ".2f"), fmt(m_ours, "train_minutes", ".2f"), diff_str("train_minutes", "+.2f")),
    ]

    md_lines = [
        f"### Comparison: Factorized Primitives vs. Capped 3DGS ({m_ours.get('scene', 'scene')})\n",
        "| Metric | 3DGS (Capped) | Ours (Factorized) | Diff (Ours - 3DGS) |",
        "| :--- | :---: | :---: | :---: |",
    ] + [f"| {name} | {k_v} | {o_v} | {df} |" for name, k_v, o_v, df in rows]

    md_text = "\n".join(md_lines)
    print(md_text)
    with open(os.path.join(args.out_dir, "comparison.md"), "w") as f:
        f.write(md_text + "\n")
    print(f"\nSaved side-by-side image to: {img_out}")


if __name__ == "__main__":
    main()