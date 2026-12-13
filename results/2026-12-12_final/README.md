# 2026-12-12: final model vs capped 3DGS at 1K–16K primitives (same laptop)

Details and reasoning: `docs/worklog/2026-12-12_Shuorui(Ray)-Li.md` (sections 4–8); earlier steps in the Dec 7 and
Dec 11 worklogs.

Protocol (both methods): NeRF-synthetic Lego / Chair / Ficus, 400×400, white background, 7,000 iterations, random
start with budget-many points, all 200 test views, seeds 0 and 1, RTX 4070 Laptop GPU. 3DGS = paper code (414b553)
with a primitive cap (`scripts/kerbl_capped.py`), paper settings.

Ours = **code8_xyz4_cos20** (`scripts/full_queue_cos20_2026-12-12.sh`):

```
python train_factorized.py -s data/nerf_synthetic/<scene> -w -r 2 --iterations 7000 --renderer tiles --backend cuda \
    --densify_until 2.143 --init random --init_prims N --max_prims N --color_uv --seed S \
    --hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4 \
    --relocate_frac 0.20 --relocate_decay cosine
```

That is the Dec 7 model (shared decoder `--code_dim 8`: 68 numbers per primitive + 1,872 shared, vs 59 for a 3DGS
Gaussian; position learning rate ×4) with a new relocation rule: every 500 steps move the weakest 20% of primitives,
with that fraction falling to 0 along a cosine over training. Its settings were picked on the 4K / 8K fast screen;
1K, 2K, 3K, 6K and 16K were not used to choose it.

## Headline (mean of seeds 0 and 1, PSNR difference to capped 3DGS in dB)

| | 1K | 2K | 3K | 4K | 6K | 8K | 16K |
|---|---|---|---|---|---|---|---|
| Lego | +0.83 | +1.19 | +1.03 | +0.97 | +0.86 | +0.58 | +0.21 |
| Chair | +1.33 | +0.79 | +0.61 | +0.43 | +0.14 | +0.25 | +0.31 |
| Ficus | +0.23 | +0.86 | +1.43 | +0.90 | +0.46 | +0.63 | +1.01 |

- **Ahead of capped 3DGS in all 21 (scene, budget) pairs on PSNR and SSIM, and in 18/21 on LPIPS**; mean +0.72 dB,
  smallest +0.14 dB (Chair 6K). Per seed, PSNR ahead in 39 of 42 runs.
- The three LPIPS losses are all Ficus at 6K, 8K and 16K (by 0.0007–0.0010).
- Dec 7 model (fixed 2% relocation): behind at 1K on Lego and Ficus, +0.39 dB mean from 2K to 8K.
- **Fewer primitives for the same quality:** at 2K–4K ours matches 3DGS PSNR and LPIPS with 21–46% fewer primitives on
  all three scenes; from 6K up 8–36% fewer by PSNR (Ficus 16K: 60% fewer). Ficus LPIPS from 6K up is the one case where
  ours needs more primitives than 3DGS. In stored numbers the saving is smaller (68 vs 59 per primitive).
- **Cost:** ours trains in 4.6–13.9 min (3DGS ~1.2 min) and renders in 2.9–16.8 ms per frame (3DGS 0.6–1.2 ms), i.e.
  4–21× slower to render, still 60–340 frames per second at 400×400.
- The start fraction does not need tuning: 10%, 20%, 30% and 40% are within 0.06 dB of each other on the fast screen.

## All metrics (mean of seeds 0 and 1)

| scene | budget | 3DGS capped PSNR / SSIM / LPIPS | ours PSNR / SSIM / LPIPS |
|---|---|---|---|
| Lego | 1K | 24.49 / 0.863 / 0.161 | 25.32 / 0.879 / 0.132 |
| Lego | 2K | 25.85 / 0.893 / 0.129 | 27.04 / 0.907 / 0.106 |
| Lego | 3K | 26.73 / 0.909 / 0.110 | 27.76 / 0.919 / 0.093 |
| Lego | 4K | 27.52 / 0.920 / 0.097 | 28.49 / 0.929 / 0.081 |
| Lego | 6K | 28.46 / 0.934 / 0.078 | 29.32 / 0.941 / 0.066 |
| Lego | 8K | 29.22 / 0.944 / 0.066 | 29.80 / 0.947 / 0.058 |
| Lego | 16K | 30.98 / 0.962 / 0.042 | 31.19 / 0.962 / 0.040 |
| Chair | 1K | 28.32 / 0.933 / 0.089 | 29.65 / 0.944 / 0.067 |
| Chair | 2K | 30.33 / 0.952 / 0.065 | 31.12 / 0.958 / 0.051 |
| Chair | 3K | 31.36 / 0.961 / 0.053 | 31.98 / 0.964 / 0.044 |
| Chair | 4K | 32.00 / 0.966 / 0.047 | 32.43 / 0.968 / 0.039 |
| Chair | 6K | 32.97 / 0.972 / 0.037 | 33.11 / 0.973 / 0.034 |
| Chair | 8K | 33.57 / 0.976 / 0.032 | 33.82 / 0.977 / 0.029 |
| Chair | 16K | 34.84 / 0.983 / 0.022 | 35.14 / 0.984 / 0.021 |
| Ficus | 1K | 25.34 / 0.936 / 0.073 | 25.57 / 0.942 / 0.058 |
| Ficus | 2K | 27.19 / 0.957 / 0.049 | 28.05 / 0.963 / 0.039 |
| Ficus | 3K | 28.31 / 0.966 / 0.037 | 29.74 / 0.972 / 0.029 |
| Ficus | 4K | 29.60 / 0.973 / 0.030 | 30.50 / 0.975 / 0.025 |
| Ficus | 6K | 30.69 / 0.978 / 0.022 | 31.16 / 0.978 / 0.023 |
| Ficus | 8K | 30.91 / 0.979 / 0.020 | 31.55 / 0.980 / 0.021 |
| Ficus | 16K | 31.25 / 0.982 / 0.017 | 32.25 / 0.982 / 0.018 |

## Caveats

- Three scenes only, and the model was developed on them. No held-out scene has been tried yet.
- The advantage is quality per primitive, not speed (see Cost above).

## Files

| file | content |
|---|---|
| `psnr_lpips_vs_3dgs.png` | PSNR and LPIPS vs primitive count per scene, 1K–16K, seed means with the seed range; capped 3DGS, ours on Dec 7, ours final (`scripts/plot_final_vs_3dgs.py`) |
| `views_1k_seed0.png`, `views_2k_seed0.png`, `views_16k_seed0.png` | ground truth / 3DGS / ours at 1K, 2K and 16K, seed 0, on the test view with the median PSNR difference among our saved renders, not picked by hand (`scripts/montage_vs_3dgs.py --variant code8_xyz4_cos20 --budget N`) |
