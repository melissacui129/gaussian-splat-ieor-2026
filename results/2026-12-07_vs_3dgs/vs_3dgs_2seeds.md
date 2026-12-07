## Equal primitive count (PSNR / SSIM / LPIPS; difference to capped 3DGS in PSNR)

| scene | budget | 3DGS capped | code8_xyz4 |
|---|---|---|---|
| lego | 1K | 24.49 / 0.863 / 0.161 | 22.80 / 0.855 / 0.151 (-1.69) |
| lego | 2K | 25.85 / 0.893 / 0.129 | 25.89 / 0.898 / 0.113 (+0.04) |
| lego | 4K | 27.52 / 0.920 / 0.097 | 28.15 / 0.928 / 0.082 (+0.63) |
| lego | 8K | 29.22 / 0.944 / 0.066 | 29.49 / 0.946 / 0.059 (+0.27) |
| chair | 1K | 28.32 / 0.933 / 0.089 | 28.47 / 0.935 / 0.074 (+0.15) |
| chair | 2K | 30.33 / 0.952 / 0.065 | 30.75 / 0.955 / 0.053 (+0.42) |
| chair | 4K | 32.00 / 0.966 / 0.047 | 32.29 / 0.968 / 0.040 (+0.30) |
| chair | 8K | 33.57 / 0.976 / 0.032 | 33.65 / 0.977 / 0.029 (+0.07) |
| ficus | 1K | 25.34 / 0.936 / 0.073 | 24.51 / 0.933 / 0.065 (-0.83) |
| ficus | 2K | 27.19 / 0.957 / 0.049 | 27.87 / 0.961 / 0.041 (+0.68) |
| ficus | 4K | 29.60 / 0.973 / 0.030 | 30.15 / 0.974 / 0.026 (+0.56) |
| ficus | 8K | 30.91 / 0.979 / 0.020 | 31.42 / 0.980 / 0.020 (+0.51) |

| variant | pairs | mean PSNR diff | PSNR wins | SSIM wins | LPIPS wins |
|---|---|---|---|---|---|
| code8_xyz4 | 12 | +0.09 | 10 | 10 | 11 |

## PSNR difference to capped 3DGS per seed (seeds [0, 1]; ours seed n vs 3DGS seed n)

| variant | scene | budget | seed 0 | seed 1 | mean |
|---|---|---|---|---|---|
| code8_xyz4 | chair | 1K | +0.17 | +0.13 | +0.15 |
| code8_xyz4 | chair | 2K | +0.61 | +0.23 | +0.42 |
| code8_xyz4 | chair | 4K | +0.45 | +0.14 | +0.30 |
| code8_xyz4 | chair | 8K | +0.37 | -0.22 | +0.07 |
| code8_xyz4 | ficus | 1K | -0.93 | -0.73 | -0.83 |
| code8_xyz4 | ficus | 2K | +0.63 | +0.74 | +0.68 |
| code8_xyz4 | ficus | 4K | -0.01 | +1.12 | +0.56 |
| code8_xyz4 | ficus | 8K | +0.49 | +0.52 | +0.51 |
| code8_xyz4 | lego | 1K | -1.03 | -2.36 | -1.69 |
| code8_xyz4 | lego | 2K | +0.50 | -0.41 | +0.04 |
| code8_xyz4 | lego | 4K | +0.64 | +0.62 | +0.63 |
| code8_xyz4 | lego | 8K | +0.22 | +0.31 | +0.27 |

## Equal parameter count (our total parameters, 3DGS PSNR interpolated at that count)

| variant | scene | budget | params | ours PSNR | 3DGS PSNR at same params | diff |
|---|---|---|---|---|---|---|
| code8_xyz4 | chair | 1K | 0.07M | 28.47 | 28.80 | -0.34 |
| code8_xyz4 | chair | 2K | 0.14M | 30.75 | 30.70 | +0.05 |
| code8_xyz4 | chair | 4K | 0.27M | 32.29 | 32.33 | -0.04 |
| code8_xyz4 | chair | 8K | 0.55M | 33.65 |  | |
| code8_xyz4 | ficus | 1K | 0.07M | 24.51 | 25.79 | -1.28 |
| code8_xyz4 | ficus | 2K | 0.14M | 27.87 | 27.73 | +0.14 |
| code8_xyz4 | ficus | 4K | 0.27M | 30.15 | 29.88 | +0.27 |
| code8_xyz4 | ficus | 8K | 0.55M | 31.42 |  | |
| code8_xyz4 | lego | 1K | 0.07M | 22.80 | 24.82 | -2.03 |
| code8_xyz4 | lego | 2K | 0.14M | 25.89 | 26.22 | -0.33 |
| code8_xyz4 | lego | 4K | 0.27M | 28.15 | 27.88 | +0.27 |
| code8_xyz4 | lego | 8K | 0.55M | 29.49 |  | |

## 3DGS runs (same laptop)

| scene | run | Gaussians | params | PSNR | SSIM | LPIPS | train min | render ms |
|---|---|---|---|---|---|---|---|---|
| lego | 1k | 1000 | 0.06M | 24.49 | 0.863 | 0.161 | 1.3 | 0.9 |
| lego | 2k | 2000 | 0.12M | 25.85 | 0.893 | 0.129 | 1.2 | 0.7 |
| lego | 4k | 4000 | 0.24M | 27.52 | 0.920 | 0.097 | 1.2 | 0.7 |
| lego | 8k | 8000 | 0.47M | 29.22 | 0.944 | 0.066 | 3.2 | 0.9 |
| chair | 1k | 1000 | 0.06M | 28.32 | 0.933 | 0.089 | 1.1 | 0.7 |
| chair | 2k | 2000 | 0.12M | 30.33 | 0.952 | 0.065 | 1.2 | 0.7 |
| chair | 4k | 4000 | 0.24M | 32.00 | 0.966 | 0.047 | 1.2 | 0.8 |
| chair | 8k | 7998 | 0.47M | 33.57 | 0.976 | 0.032 | 1.2 | 0.8 |
| ficus | 1k | 1000 | 0.06M | 25.34 | 0.936 | 0.073 | 1.1 | 0.7 |
| ficus | 2k | 2000 | 0.12M | 27.19 | 0.957 | 0.049 | 1.1 | 0.6 |
| ficus | 4k | 3999 | 0.24M | 29.60 | 0.973 | 0.030 | 1.1 | 0.7 |
| ficus | 8k | 7997 | 0.47M | 30.91 | 0.979 | 0.020 | 1.2 | 0.8 |

## Ours: cost

| variant | scene | budget | params/prim | train min | render ms |
|---|---|---|---|---|---|
| code8_xyz4 | chair | 1K | 70 | 4.1 | 11.7 |
| code8_xyz4 | chair | 2K | 69 | 5.3 | 13.1 |
| code8_xyz4 | chair | 4K | 68 | 6.1 | 15.7 |
| code8_xyz4 | chair | 8K | 68 | 8.2 | 20.6 |
| code8_xyz4 | ficus | 1K | 70 | 4.5 | 12.2 |
| code8_xyz4 | ficus | 2K | 69 | 4.9 | 13.9 |
| code8_xyz4 | ficus | 4K | 68 | 6.0 | 18.6 |
| code8_xyz4 | ficus | 8K | 68 | 7.2 | 23.7 |
| code8_xyz4 | lego | 1K | 70 | 4.8 | 13.1 |
| code8_xyz4 | lego | 2K | 69 | 5.5 | 13.5 |
| code8_xyz4 | lego | 4K | 68 | 6.6 | 15.7 |
| code8_xyz4 | lego | 8K | 68 | 8.2 | 17.3 |
