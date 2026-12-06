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
reset interval (3000 → 1286) and the SH-degree step (every 1000 → 429). `--densify_until` is a fraction of
the iterations: 2.143 (= 15000 / 7000, as in the full 7K runs and in 3DGS at 7K, whose densification would
stop at 15K) means densification and opacity resets (at 214, 1286, 2572) continue to the end of the run.

Why not a lower resolution: at 200×200 a run is only 1.2–1.4× faster, because the tile renderer's work
scales with primitive–tile overlaps, which do not shrink much. Running two jobs at once on the laptop
gives no speed-up either (the GPU is the bottleneck), and the GPU throttles at 85–87 °C, so times vary
by about ±30%.

Never run two trainings on the laptop GPU at the same time: on Dec 5 a diagnostic run next to the queue
filled the 8 GB of GPU memory and both slowed down by ~70× (reloc chair 1K took 564 min instead of ~8;
its PSNR is fine, its train time is not usable).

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
| reloc_gap | `--relocate_frac 0.02 --relocate_gap 500` |

## 4. Results

Full per-run table: `python scripts/fast_table.py` (outputs in `output/fast/<variant>/`).

### 4a. Smaller networks (h8_k16) vs baseline

| | baseline | h8_k16 |
|---|---|---|
| parameters per primitive | 731 | 267 (2.7× fewer) |
| mean PSNR difference over 12 pairs | – | +0.05 dB (8/12 better) |
| largest differences | – | lego 4K +0.47, ficus 4K −0.38 (both within the ~0.7 dB noise) |
| train time per run | 4.7–13.8 min | 2.4–6.4 min |
| render time per view | 25–88 ms | 13–50 ms |

Same quality with 2.7× fewer parameters per primitive and about 2× faster training and rendering.
Caveat on the times: part of the baseline grid ran while the CUDA tests were compiling and running on
the same GPU, so its times are inflated somewhat. The PSNR is not affected.

### 4b. Learnable 2D profile (provisional)

Mean +0.11 dB over the 12 pairs, 9/12 better (largest: lego 4K +0.82, ficus 4K −0.51); +1 parameter per
primitive. Median β ends between 2.0 and 3.3 (flatter than a Gaussian), 10th percentile ~1.5.
**Bug found:** 6 of the 12 runs end with 1–4 primitives whose position, rotation, in-plane scales,
higher SH coefficients and β are NaN (none in any baseline or h8_k16 run). NaN primitives do not render, so
the PSNRs stand, but the result is provisional until the cause is fixed and the grid re-run. Ruled out: an
overflow of r^β on rays that miss the box (only composited pairs reach the gradient kernel; a test scene
built for that case gives finite gradients). Next: a run that stops at the first non-finite gradient.
**Update (Dec 6):** cause found and fixed (padding rows of `pgrad_kernel`, 0·inf); see worklog 2026-12-06,
section 3. The grid is re-run as `profile_fix`.

### 4c. Relocation (`--relocate_frac 0.02`)

| | chair | ficus | lego |
|---|---|---|---|
| 1K | −0.85 | −0.15 | −2.18 |
| 2K | +0.82 | +0.46 | +0.08 |
| 4K | +0.38 | +0.44 | +0.94 |
| 8K | +0.35 | +0.41 | +0.42 |

(PSNR difference to baseline.) At 2K–8K all 9 pairs are better (mean +0.48 dB); at 1K all 3 are worse.
Likely cause: relocation removes the lowest-opacity primitives, but right after an opacity reset (214, 1286,
2572) every opacity is ~0.01, so the choice is arbitrary; with 1K primitives, 20 arbitrary removals per step
hurt most (lego 1K: the loss rises after the reset at 2572, while the baseline's keeps falling).
`--relocate_gap 500` (214 at the fast schedule) suspends relocation after each reset; variant `reloc_gap`.

### Status at the pause (Dec 5, 18:40)

The laptop was needed for other work, so the queue was stopped (the user chose to resume on the laptop
rather than move to Insomnia, which would need a baseline re-run there to keep timings same-hardware).
Done: baseline, h8_k16, profile, reloc (12/12 each), s4 11/12. Left: s4 ficus 8K, grow (12), the NaN
diagnostic for --profile, reloc_gap (12), about 3.5 h. Two runs (s4 ficus 8K, grow lego 1K) had failed
just before the pause because Windows' `vswhere.exe` crashed at start-up (0xC0000142, a transient system
error, not our code); they re-run on resume. Resume: `scripts/fast_resume_2026-12-05.sh`.
