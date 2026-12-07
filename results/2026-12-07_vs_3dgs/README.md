# 2026-12-07: ours vs capped 3DGS at 1K–8K primitives (same laptop)

Details and reasoning: `docs/worklog/2026-12-07_Shuorui(Ray)-Li.md`.

Protocol (both methods): NeRF-synthetic Lego / Chair / Ficus, 400×400, white background, 7,000 iterations,
random start with budget-many points, all 200 test views, RTX 4070 Laptop GPU. 3DGS = paper code (414b553) with
a primitive cap (`scripts/kerbl_capped.py`), paper settings. Ours = **code8_xyz4**: combo_profile
(`--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500 --profile`) + shared decoder
(`--code_dim 8`, 68 parameters per primitive + 1,872 shared; 3DGS 59) + position learning rate ×4
(`--xyz_lr_scale 4`).

## Headline (mean of seeds 0 and 1, PSNR difference to capped 3DGS in dB)

| | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| Lego | −1.69 | +0.04 | +0.63 | +0.27 |
| Chair | +0.15 | +0.42 | +0.30 | +0.07 |
| Ficus | −0.83 | +0.68 | +0.56 | +0.51 |

- **From 2K up we are ahead of capped 3DGS in all 9 pairs** (mean +0.39 dB; both seeds ahead in 6 of them;
  Lego 2K, Chair 8K and Ficus 4K split). Over all 12 pairs: mean +0.09 dB, PSNR and SSIM better in 10, **LPIPS better in 11
  (Ficus 8K equal)**.
- Behind at 1K on Lego and Ficus.
- Before the position-rate fix (code8, seed 0): −0.81 dB mean, 1 / 12 PSNR wins.
- Equal parameter count (3DGS PSNR interpolated at our parameter count): about level at 2K–4K, behind at 1K
  (see the tables).
- Cost: we train in 4–8 min (3DGS ~1.2 min) and render in 12–24 ms (3DGS < 1 ms).

## Files

| file | content |
|---|---|
| `vs_3dgs_2seeds.md` | `python scripts/compare_3dgs.py --seeds 0 1`: seed means, per-seed differences, equal-parameter table |
| `vs_3dgs_seed0.md` | `python scripts/compare_3dgs.py`: seed 0, all variants (combo_profile, code8, code8_xyz4, baseline), 3DGS runs incl. 32K / uncapped, cost |
| `fast_screens_vs_code8.md` | `python scripts/fast_table.py --base code8`: fast-protocol screens (3,000 iterations), incl. the optimisation screen at 1K / 2K and the position learning-rate sweep |
| `psnr_vs_3dgs_seed0.png` | PSNR vs primitives and vs parameters, seed 0 (`scripts/plot_vs_3dgs.py`) |
| `views_2k_seed0.png` | ground truth / 3DGS 2K / ours 2K, the median-difference view of the saved ones per scene (`scripts/montage_vs_3dgs.py`) |
