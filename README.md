# IEOR 4540 Term Project: More Efficient Gaussian Splats
Melissa Cui, Aditi Das, Shuorui (Ray) Li

Note: The original repository documentation, including a link to the original paper by Kerbl et al., is included in `README_kerbl.md`.

## Overview

This repository implements **local-frame factorized primitives** (`LocalFactorizedModel`) that replace standard isotropic depth profiles in 3D Gaussian Splatting (3DGS) with learned, input-dependent depth distributions and lateral color variation, enabling higher reconstruction quality under tight primitive budgets (1K–16K primitives).

Key components:
- **Factorized Density & Appearance (`scene/factorized_local.py`):** Each primitive parameterizes a learned 2D radial profile exponent, a conditional depth distribution via query/key networks over $K$ normalized depth bins, and a lateral color offset head (`--color_uv`).
- **Shared Scene-Level Decoder (`--code_dim`):** Each primitive stores a compact 8D latent code mapped to per-primitive network weights by a shared linear decoder.
- **Stage-2 Tile Renderer (`gaussian_renderer/factorized_tiles.py`, `factorized_tiles_cuda.py`, `factorized_prep_cuda.py`):** 16×16 screen-tile culling, depth sorting, and custom CUDA/Triton forward and backward kernels with static/CUDA inference preparation.
- **Budget-Constrained Density Control (`train_factorized.py`):** Adaptive densification and pruning under a hard primitive cap (`--max_prims`), using cosine-annealed opacity relocation (`--relocate_decay cosine`) and scaled position learning rates (`--xyz_lr_scale 4.0`).

## Repository Structure

- `train_factorized.py` — Main training and evaluation entrypoint for factorized primitives.
- `scene/factorized_local.py` — `LocalFactorizedModel`, shared decoder, profile functions, and budget-constrained densification/relocation.
- `gaussian_renderer/factorized_tiles.py` — Tile preparation (`prepare`, `prepare_static`, `prepare_fast`) and Triton stage-2 tile kernels.
- `gaussian_renderer/factorized_tiles_cuda.py` & `gaussian_renderer/cuda/` — Custom CUDA tile rasterization and tile-preparation extensions.
- `gaussian_renderer/factorized_splat.py` — Pure-PyTorch stage-1 reference renderer and camera utilities.
- `scripts/` — Benchmarking and verification utilities (including `bench_render.py` and `bench_eval_prep.py`).
- `results/` & `docs/` — Logged experiment tables, figures, and worklogs.

## Standard Evaluation Protocol

All main comparisons use the NeRF Synthetic benchmark (`lego`, `chair`, `ficus`) at **400×400** resolution (`-r 2`) on a white background (`-w`), trained on all 100 training views for 7,000 iterations and evaluated on all 200 held-out test views using 8-bit quantized renders (PSNR, SSIM, and VGG LPIPS) across capped primitive budgets.

## Quickstart

### Train & Evaluate Factorized Model (4K Budget Example)

This is the configuration behind `results/2026-12-12_final/` (Lego, Chair, Ficus; budgets 1K–16K; seeds 0 and 1). For another budget, set `--init_prims` and `--max_prims` both to that budget.

```bash
python train_factorized.py -s data/nerf_synthetic/lego -m output/fact_lego_4k -w -r 2 \
    --renderer tiles --backend cuda --iterations 7000 \
    --init random --init_prims 4000 --max_prims 4000 --densify_until 2.143 --seed 0 \
    --hidden 8 --d_qk 8 --z_bins 16 \
    --color_uv --profile --code_dim 8 --xyz_lr_scale 4 \
    --relocate_frac 0.20 --relocate_decay cosine --relocate_gap 500
```
