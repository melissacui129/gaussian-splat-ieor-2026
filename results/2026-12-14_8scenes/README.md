# Frozen model vs capped 3DGS on all 8 NeRF-Synthetic scenes (2026-12-14)

**Model (frozen):** `main` @ 61224ca (PR #5 model + PR #6 evaluation speed-up), flags of `results/2026-12-12_final`:
```
python train_factorized.py -s data/nerf_synthetic/<scene> -w -r 2 --iterations 7000 --renderer tiles --backend cuda \
    --densify_until 2.143 --init random --init_prims N --max_prims N --color_uv --seed 0 \
    --hidden 8 --d_qk 8 --z_bins 16 --relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4 \
    --relocate_frac 0.20 --relocate_decay cosine
```
**Baseline:** paper-era 3DGS capped at the same number of Gaussians (`scripts/kerbl_capped.py` via `scripts/run_kerbl_local.sh`).
**Protocol:** 400×400, white background, 7K iterations, all 200 test views, 8-bit renders; PSNR / SSIM / LPIPS-VGG.
Same laptop GPU (RTX 4070 Laptop) for both methods.

Drums, Hotdog, Materials, Mic and Ship were never used during development, so they are held-out scenes.
Lego, Chair and Ficus rows below are the seed-0 runs from `results/2026-12-12_final` (the published table there
averages seeds 0 and 1).

## PSNR difference, ours − capped 3DGS (dB, seed 0)

| scene | 1K | 2K | 4K | 8K | 16K |
|---|---|---|---|---|---|
| Lego | +0.89 | +1.26 | +0.96 | +0.64 | +0.09 |
| Chair | +1.30 | +0.77 | +0.69 | +0.60 | +0.41 |
| Ficus | -0.21 | +0.91 | +0.16 | +0.46 | +0.85 |
| Drums | +0.62 | +1.28 | +0.41 | +0.10 | -0.04 |
| Hotdog | +2.35 | +2.25 | +1.26 | +0.52 | +0.29 |
| Materials | +2.25 | +1.66 | +0.93 | +0.48 | +0.33 |
| Mic | +10.96 | +2.43 | +0.56 | -0.09 | -0.01 |
| Ship | +0.99 | +1.12 | +1.41 | +0.78 | not run |

![PSNR vs primitives, 8 scenes](psnr_vs_3dgs_8scenes.png)

## Summary

- **All 8 scenes, 39 pairs:** ahead on PSNR in 35, mean +1.09 dB (median +0.77). SSIM ahead in 29, LPIPS in 32.
- **5 held-out scenes, 24 pairs:** ahead on PSNR in 21, mean +1.37 dB (median +0.85). Without the Mic 1K outlier:
  +0.95 dB mean, 20/23 ahead.
- **By budget:** the advantage is largest at small budgets (1K: +2.39 mean, 2K: +1.46, 4K: +0.80) and shrinks to
  about +0.3 dB at 16K, where SSIM and LPIPS are roughly level (LPIPS better in only 2 of 7).
- **Behind:** Ficus 1K (−0.21), Mic 8K (−0.09), Drums 16K (−0.04), Mic 16K (−0.01).
- **Mic 1K (+10.96 dB) is an outlier:** capped 3DGS at 1,000 Gaussians loses most of the thin black cable (about
  4% of pixels badly wrong on a white background), ours keeps it. At 2K 3DGS recovers it (+2.43 dB for ours).

## Full metrics, held-out scenes (seed 0)

| scene | budget | 3DGS PSNR / SSIM / LPIPS | ours PSNR / SSIM / LPIPS | our train min |
|---|---|---|---|---|
| Drums | 1K | 21.20 / 0.878 / 0.149 | 21.82 / 0.895 / 0.113 | 4.6 |
| Drums | 2K | 22.25 / 0.905 / 0.115 | 23.52 / 0.917 / 0.084 | 5.6 |
| Drums | 4K | 24.69 / 0.932 / 0.076 | 25.11 / 0.935 / 0.060 | 6.7 |
| Drums | 8K | 25.53 / 0.943 / 0.056 | 25.63 / 0.943 / 0.052 | 9.3 |
| Drums | 16K | 25.94 / 0.949 / 0.046 | 25.90 / 0.947 / 0.047 | 20.5 |
| Hotdog | 1K | 30.33 / 0.952 / 0.075 | 32.68 / 0.966 / 0.051 | 5.9 |
| Hotdog | 2K | 31.80 / 0.962 / 0.060 | 34.05 / 0.973 / 0.040 | 6.7 |
| Hotdog | 4K | 33.79 / 0.972 / 0.043 | 35.05 / 0.977 / 0.034 | 7.8 |
| Hotdog | 8K | 35.38 / 0.979 / 0.030 | 35.91 / 0.981 / 0.028 | 10.8 |
| Hotdog | 16K | 36.30 / 0.984 / 0.022 | 36.59 / 0.984 / 0.023 | 17.2 |
| Materials | 1K | 22.74 / 0.870 / 0.130 | 25.00 / 0.911 / 0.081 | 5.1 |
| Materials | 2K | 24.38 / 0.904 / 0.093 | 26.03 / 0.925 / 0.066 | 5.5 |
| Materials | 4K | 25.87 / 0.930 / 0.065 | 26.79 / 0.936 / 0.056 | 6.9 |
| Materials | 8K | 26.97 / 0.945 / 0.047 | 27.45 / 0.944 / 0.047 | 9.7 |
| Materials | 16K | 27.80 / 0.954 / 0.037 | 28.13 / 0.952 / 0.038 | 21.1 |
| Mic | 1K | 21.13 / 0.938 / 0.088 | 32.09 / 0.973 / 0.031 | 4.5 |
| Mic | 2K | 30.35 / 0.972 / 0.041 | 32.78 / 0.976 / 0.027 | 5.4 |
| Mic | 4K | 32.78 / 0.979 / 0.025 | 33.34 / 0.979 / 0.023 | 6.9 |
| Mic | 8K | 33.65 / 0.982 / 0.020 | 33.56 / 0.980 / 0.021 | 12.7 |
| Mic | 16K | 33.84 / 0.983 / 0.018 | 33.83 / 0.981 / 0.020 | 20.2 |
| Ship | 1K | 24.23 / 0.812 / 0.229 | 25.21 / 0.826 / 0.204 | 6.9 |
| Ship | 2K | 25.87 / 0.834 / 0.194 | 26.99 / 0.847 / 0.179 | 8.1 |
| Ship | 4K | 26.98 / 0.856 / 0.165 | 28.39 / 0.869 / 0.151 | 9.5 |
| Ship | 8K | 28.31 / 0.877 / 0.137 | 29.09 / 0.880 / 0.135 | 27.4 |

## Caveats

- **One seed** for the 5 held-out scenes (time limit); seed-to-seed variation on the dev scenes was about 0.1 dB.
- **Ship 16K was not run** (Ship trains slowest, 27 min at 8K; it did not fit before the laptop deadline).
- Our training is slower on these scenes than on Lego (Ship 8K 27 min, Drums/Materials 16K ~21 min).
- Three capped-3DGS runs (Hotdog 1K, Materials 4K, Mic 1K) crashed in the metrics / stats step without a
  traceback; the step was re-run on the same renders and succeeded. Their 3DGS render times were measured while
  another job used the GPU and should not be used for speed comparisons.

## Files

- `psnr_vs_3dgs_8scenes.png`: PSNR against primitives for every scene (`scripts/plot_8scenes_vs_3dgs.py`).
- `scripts/full_queue_8scenes_2026-12-14.sh`, `scripts/full_queue_8scenes_v2_2026-12-14.sh`: the queues (v2 reordered
  at 10:41 so that every scene got 1K–8K before any 16K run).
- Runs: `output/full/code8_xyz4_cos20/<scene>_<N>k_s0`, `output/kerbl_<scene>_melissa_<N>k` (not in git).
