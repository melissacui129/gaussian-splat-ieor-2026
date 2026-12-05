# Worklog 2026-12-05 — Shuorui (Ray) Li

Decisions from the discussion today:
- All our runs use the hand-written CUDA backend (`--backend cuda`); Triton stays as a reference only.
- Every comparison runs all methods on the same machine (here: the RTX 4070 Laptop GPU).
- Insomnia is on hold.
- Before going back to full 7K runs and the 3DGS paper comparison, model changes are screened with a
  faster protocol (section 1).

## 1. Fast test protocol

`scripts/run_fast.sh` (table: `scripts/fast_table.py`):

| setting | fast protocol | full runs (Dec 4) |
|---|---|---|
| scenes | Lego, Chair, Ficus | same |
| primitive budgets | 1K, 2K, 4K, 8K | 8K (and 32K / full for 3DGS) |
| seeds | 0 | 0 |
| iterations | 3,000, with the 7K schedule compressed by 3/7 (`--schedule_scale`) | 7,000 |
| resolution | 400×400 (`-r 2`), white background, all 200 test views | same |
| init | random, budget-many points (as capped 3DGS) | same |
| model | colour head on (current best) | same |

`--schedule_scale s` multiplies densify_from (500 → 214), densify_interval (100 → 43), the opacity
reset interval (3000 → 1286) and the SH-degree step (every 1000 → 429). Densification stops at
2,143 (`--densify_until 2.143`, i.e. 5000 × 3/7).

Why not a lower resolution: at 200×200 a run is only 1.2–1.4× faster, because the tile renderer's work
scales with primitive–tile overlaps, which do not shrink much. Running two jobs at once on the laptop
gives no speed-up either (the GPU is the bottleneck), and the GPU throttles at 85–87 °C, so times vary
by about ±30%.

Rule of thumb for reading the table: with one seed, a single (scene, budget) difference below ~0.7 dB is
noise; a change counts as an improvement only if it wins on most of the 12 pairs.

## 2. Kernels for any network size

The CUDA kernels had the hidden width (16) and the number of depth bins (32) built in. They are now
compile-time constants `HD`, `KB`; `gaussian_renderer/factorized_tiles_cuda.py` builds one extension
per (H, K) (`-DHD=.. -DKB=..`, both multiples of 4) and picks it from the shape of `A`. The register-
tiled reduction in `pgrad_kernel` loops over as many 2×4 blocks per thread as the size needs.
`tests/test_tiles.py` now also checks (H, K) = (8, 16), (4, 8), (12, 20) against the PyTorch reference
(CUDA only; the Triton reference kernels stay at 16 / 32): max pixel difference ≤ 4e-6, gradients ≤ 5e-5
relative. The default size is unchanged (≤ 9e-6 / 1.1e-5).

## 3. Learnable 2D profile (extension beyond the proposal)

The proposal fixes p2D as a regular 2D anisotropic Gaussian. As an ablation, `--profile` gives each
primitive a learnable exponent: p2D = exp(-4.5 r^β), r² = (u/3s_u)² + (v/3s_v)² (r = 1 on the support box
edge), β = 1 + 7 sigmoid(raw − log 6) ∈ (1, 8), β = 2 (the Gaussian) at the start. β > 2 flattens the
top and sharpens the edge (towards a disc), β < 2 makes it peakier. Every β gives the same value on the
box edge, so culling is unchanged. Implemented in the model, the PyTorch reference and the CUDA kernels
(not Triton). Results below are reported as an extension, separate from the proposal's model.
Tests (random scenes with β spread over 1.03–7.4, with and without the colour head): CUDA vs reference
max pixel difference ≤ 1.1e-5, gradients (β included) ≤ 5e-4 relative.

## 3b. Densification for a fixed budget: relocation (`--relocate_frac`)

With the fast protocol the run starts with as many primitives as the budget allows, so 3DGS-style
densification only refills what pruning removed. `--relocate_frac f` (not in 3DGS; similar in spirit to
the relocation in 3DGS-MCMC) lets a full budget keep adapting: at each densification step, if more
candidates pass the gradient threshold than there is room for, up to f·N of the lowest-opacity
non-candidates are removed and the candidates are cloned / split into their place. Checked on a toy
model: 100 primitives, f = 0.05 → the 5 lowest-opacity removed, 5 candidates split, N stays 100,
Adam state consistent. A second variant, "grow", instead starts from budget / 4 random points and lets
densification grow to the budget (the 3DGS way, with a cap).

## 3c. Variants screened (scripts/fast_queue_2026-12-05.sh)

| name | change |
|---|---|
| baseline | colour head, H = 16, d_qk = 16, K = 32, 8 samples per ray (731 parameters per primitive) |
| h8_k16 | `--hidden 8 --d_qk 8 --z_bins 16` |
| profile | `--profile` (learnable 2D profile, extension) |
| reloc | `--relocate_frac 0.02` |
| s4 | `--samples 4` |
| grow | `--init_prims budget/4` |

## 4. Results

(filled in as the runs finish)
