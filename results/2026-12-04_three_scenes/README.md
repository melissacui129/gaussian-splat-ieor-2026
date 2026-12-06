# Three Blender scenes at Melissa's settings (2026-12-04)

*Shuorui(Ray) Li.* Lego, Chair, Ficus; 400×400 (`-r 2`), 7,000 iterations, white background, all 200 test
views. Ours: 8K-primitive budget, seed 0, CUDA backend on the RTX 4070 Laptop
(`BACKEND=cuda SKIP_KERBL=1 BUDGETS=8000 bash scripts/run_three_scenes.sh`). 3DGS: paper-era code 414b553
on a cluster GPU (NVIDIA A6000): quality metrics compare directly, times are labelled by machine (same-machine timing: Lego on the laptop). Variants of ours:
`carve` = 2K space-carved start grown to 8K; `rand` = 8K random points in [-1.3, 1.3]³ (3DGS's Blender
start, equal to capped 3DGS); `rand_color` = `rand` + colour head (`--color_uv`).

PSNR / SSIM / LPIPS:

| | Lego | Chair | Ficus |
|---|---|---|---|
| ours carve 8K | 26.71 / 0.929 / 0.082 | 32.77 / 0.973 / 0.035 | 24.52 / 0.942 / 0.053 |
| ours rand 8K | 27.19 / 0.920 / 0.085 | 32.41 / 0.970 / 0.036 | 29.51 / 0.972 / 0.028 |
| **ours rand + colour head 8K** | 28.78 / 0.939 / 0.067 | **33.46 / 0.976 / 0.031** | 30.26 / 0.976 / 0.021 |
| 3DGS capped 8K | 29.17 / 0.943 / 0.067 | 33.35 / 0.975 / 0.033 | 30.99 / 0.980 / 0.020 |
| 3DGS capped 32K | 32.30 / 0.973 / 0.028 | 35.62 / 0.987 / 0.017 | 31.47 / 0.983 / 0.016 |
| 3DGS uncapped | 34.00 / 0.984 / 0.015 (221K) | 36.28 / 0.989 / 0.012 (138K) | 31.65 / 0.984 / 0.014 (152K) |

Size and time: ours 8K = 5.46M parameters (5.85M with the colour head), 21–22 MB, 12–23 min training,
45–65 ms render (laptop). 3DGS 8K = 0.47M parameters, 1.8 MB, 1–2.5 min training and 0.5–0.6 ms render
(A6000); on the laptop (Lego) 3.2 min and 0.9 ms. Single seeds: differences below ~0.7 dB are noise.
