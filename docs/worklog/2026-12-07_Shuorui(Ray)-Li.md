# Worklog 2026-12-07 — Shuorui (Ray) Li

Continues `2026-12-06_Shuorui(Ray)-Li.md`. Question for this round: is our model better than 3DGS in at
least one respect? So far we only compared at 8K primitives (Dec 4: about parity in PSNR), with 12× more
parameters per primitive and far slower rendering. Two open angles:
- **Small budgets (1K–4K):** the project goal is fewer primitives at high quality, and we had no 3DGS
  numbers below 8K. Full 7K runs of our best model against 3DGS capped at 1K, 2K, 4K, 8K, same laptop.
- **Parameters:** a primitive of ours carries 268 numbers (combo_profile) against 59 for a 3D Gaussian.
  At equal memory, 3DGS gets 4.5× more primitives. Section 1 shrinks our primitive to 68 numbers.

## 1. Shared decoder for the primitive networks (`--code_dim C`, extension)

Each primitive's networks (query MLP, key MLP, colour head) had their own weights: 208 numbers at
H = 8, d_qk = 8, K = 16, the bulk of the 268. With `--code_dim C` a primitive stores a code c_i of C numbers
instead, and one linear decoder shared by the scene produces its weights: θ_i = b + c_i W (W: C × 208,
b: 208). The N × 208 weight matrix is then constrained to rank C plus a shared mean.

| | per primitive | shared |
|---|---|---|
| combo_profile | 268 | 0 |
| combo_profile + `--code_dim 8` | 68 (59 as 3DGS + 1 profile exponent + 8 code) | 1,872 |
| combo_profile + `--code_dim 16` | 76 | 3,536 |
| 3DGS | 59 | 0 |

- Initialisation: codes N(0, 1); each block of W has std σ_block / √C, so every primitive's decoded weights
  start with the same distribution as before (σ = 1 for qw1, 0.01 for qw2, 2 for kw1, 0.5 for kb1, 1/√H for
  kw2, 0 for the rest, b = 0).
- The renderers receive the decoded weights, so the CUDA kernels are unchanged. Gradients reach c_i, W and b
  through PyTorch (one addmm). Densification, pruning and relocation copy and remove codes like any other
  per-primitive tensor; the decoder is not indexed by primitive and keeps its Adam state.
- Learning rates: codes `--code_lr` (5e-3), decoder the network rate `--attn_lr`.
- Checkpoints and `model.pt` store the decoder; `metrics.json` reports `shared_parameters`, and
  `params_per_primitive` counts the decoder too (68 + 1,872 / N).
- Files: `scene/factorized_local.py` (`nets()`, `shared`), `gaussian_renderer/factorized_tiles.py`
  (`prepare` uses `nets()`), `train_factorized.py` (`--code_dim`, `--code_lr`).

**Tests.** `tests/test_tiles.py` adds random scenes with `code_dim 8, H 8, K 16, profile` (seeds 0 and 2,
strict and 3DGS rules); decoder perturbed so the primitives differ. CUDA vs PyTorch reference: pixels
≤ 2.2e-5, gradients ≤ 7.4e-4 relative (the largest on a few rotation entries; ≤ 6.3e-6 on seed 2).
Whole suite passes. Toy check of densify + relocation (100 primitives, grad threshold, relocate 5%):
codes follow the primitives, decoder Adam state intact, everything finite, checkpoint round trip exact.

**Reference fix found by the new test.** The PyTorch reference's colour-head average along a segment
divided by the density sum `den` whenever `den > 0`; for `den` around 1e-30 the backward pass forms
den² = 0 in float32 and gives NaN gradients (CUDA was fine). The reference now treats `den ≤ 1e-20` as 0
(the segment's opacity is then ~1e-20, so its colour does not matter). Only the reference changed.

## 2. Overnight queue (`scripts/full_queue_2026-12-07.sh`)

All on the laptop (RTX 4070 Laptop GPU), one training at a time, 400×400, white background, 200 test views,
7,000 iterations:
1. 3DGS (paper code 414b553) capped at 1K, 2K, 4K, 8K, 32K and uncapped, Lego / Chair / Ficus
   (`scripts/run_kerbl_local.sh` now accepts any `<N>k`). The Dec 4 Chair and Ficus 3DGS runs were on
   another machine, so they are re-run here for timings on the same hardware.
2. combo_profile at 1K–8K, full 7K runs.
3. Fast screens (3,000 iterations) of combo_profile + `--code_dim 8` and `16`.
4. combo (no profile) at 1K–8K and the Dec 4 baseline model at 1K–4K, full 7K runs.

Comparison table: `python scripts/compare_3dgs.py` (equal primitive count, and equal parameter count with
the 3DGS PSNR interpolated in log(parameters) between the nearest 3DGS runs).

Incident (04:10): to move the code screens ahead of step 4, I edited the queue script while it ran and then
stopped it. Two lessons for the laptop: bash reads a running script from its byte offset, so a running
script must never be edited (stop first, then edit); and stopping the background task does not stop the
Git Bash children on Windows (the 3DGS loop went on into Chair). The leftover processes were stopped by PID
and the queue restarted; the interrupted runs (3DGS Lego 2K, Chair 1K) re-ran from scratch, nothing else
was affected.

Second reorder (07:45): after the code screen, full runs of code8 were moved ahead of combo / baseline
(stop, edit, restart; finished runs skipped). Third (09:03): the small-budget screen of section 4 runs
before combo / baseline (`scripts/screen_small_budget_2026-12-07.sh`, then the queue resumes).
Fourth (10:31): the queue was stopped again after the screen to follow up its one positive result (position
learning rate, section 4); the follow-up screens and then full 7K runs with the new setting
(`scripts/full_queue_xyz_2026-12-07.sh`: code8 and combo_profile with `--xyz_lr_scale 4`) replaced the
remaining combo and baseline runs, which were only ablations of the old setting (combo Lego 1K was stopped
mid-run and is not used).

## 3. Results

### 3a. Shared decoder, fast protocol (vs combo_profile, output/fast/)

| | chair 1K | 2K | 4K | 8K | ficus 1K | 2K | 4K | 8K | lego 1K | 2K | 4K | 8K | mean | wins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code8 | +0.80 | −0.12 | −0.23 | −0.19 | +0.17 | +0.15 | −0.20 | −0.71 | −0.07 | −0.74 | −0.15 | −0.26 | −0.13 | 3/12 |
| code16 | −0.66 | −0.04 | −0.07 | −0.23 | +0.03 | −0.15 | −0.19 | −0.12 | +0.02 | +0.01 | −0.04 | −0.28 | −0.14 | 3/12 |

Both within the single-seed noise of combo_profile, at 68 / 76 instead of 268 parameters per primitive.
code8 kept (smaller); code16 brings nothing over it.

### 3b. Full 7K runs vs 3DGS capped at the same primitive count (same laptop)

PSNR / SSIM / LPIPS; PSNR difference to 3DGS in brackets. Full table: `scripts/compare_3dgs.py`.

| scene | budget | 3DGS capped | combo_profile (268 / prim) | code8 (68 / prim) |
|---|---|---|---|---|
| lego | 1K | 24.44 / 0.861 / 0.162 | 22.53 / 0.843 / 0.160 (−1.91) | 22.99 / 0.846 / 0.159 (−1.45) |
| lego | 2K | 25.80 / 0.893 / 0.129 | 25.24 / 0.889 / 0.120 (−0.57) | 24.52 / 0.878 / 0.130 (−1.29) |
| lego | 4K | 27.50 / 0.919 / 0.097 | 27.65 / 0.922 / 0.086 (+0.14) | 27.25 / 0.916 / 0.092 (−0.25) |
| lego | 8K | 29.22 / 0.944 / 0.065 | 29.16 / 0.943 / 0.062 (−0.06) | 28.95 / 0.939 / 0.066 (−0.27) |
| chair | 1K | 28.37 / 0.933 / 0.088 | 27.10 / 0.923 / 0.085 (−1.27) | 27.11 / 0.923 / 0.085 (−1.26) |
| chair | 2K | 30.34 / 0.951 / 0.064 | 30.54 / 0.954 / 0.055 (+0.21) | 30.25 / 0.952 / 0.057 (−0.09) |
| chair | 4K | 31.91 / 0.965 / 0.047 | 31.92 / 0.966 / 0.041 (+0.01) | 31.79 / 0.965 / 0.044 (−0.12) |
| chair | 8K | 33.35 / 0.975 / 0.033 | 33.43 / 0.976 / 0.031 (+0.08) | 33.38 / 0.975 / 0.031 (+0.03) |
| ficus | 1K | 25.61 / 0.940 / 0.069 | 23.31 / 0.917 / 0.076 (−2.29) | 24.08 / 0.924 / 0.072 (−1.53) |
| ficus | 2K | 27.17 / 0.957 / 0.050 | 25.75 / 0.947 / 0.051 (−1.41) | 26.47 / 0.950 / 0.048 (−0.70) |
| ficus | 4K | 29.95 / 0.974 / 0.028 | 28.02 / 0.964 / 0.034 (−1.94) | 27.79 / 0.962 / 0.037 (−2.16) |
| ficus | 8K | 30.96 / 0.980 / 0.020 | 29.75 / 0.974 / 0.025 (−1.21) | 30.37 / 0.975 / 0.024 (−0.59) |

| | mean PSNR diff | PSNR wins | SSIM wins | LPIPS wins |
|---|---|---|---|---|
| combo_profile | −0.85 | 4/12 | 4/12 | 8/12 (all 8 Lego / Chair pairs) |
| code8 | −0.81 | 1/12 | 2/12 | 7/12 |

Reading:
- **Lego and Chair at 2K–8K: parity in PSNR** (combo_profile within ±0.6 dB, mostly ±0.2), and **lower
  (better) LPIPS than 3DGS in all 8 Lego / Chair pairs** for combo_profile. This is the one respect in which
  we are ahead at equal primitive count: perceptual quality. It matches the pictures (our edges are sharper,
  3DGS is blurrier at small budgets).
- **1K on every scene and Ficus at every budget: behind** by 0.6–2.3 dB.
- code8 is as good as combo_profile on average (−0.81 vs −0.85) with 4× fewer parameters (2.1 MB instead of
  8.2 MB at 8K; 3DGS 1.8 MB). It is better on Ficus, worse on Lego 2K; one seed, so noise.
- **Equal parameters** (code8 has 15% more numbers per primitive than 3DGS, plus 1,872 shared): 3DGS ahead
  by 0.2–0.6 dB at 8K, 0.4–2.4 dB below. With combo_profile (4.5× more parameters) it was 1.7–6.8 dB.
- 3DGS on Ficus is near its 7K ceiling already at 8K (30.96; 32K 31.46; uncapped 31.64).

Cost (mean over the 12 runs): combo_profile 6.0 min training, 15.6 ms render; code8 5.9 min, 14.6 ms;
3DGS 1.1–1.3 min (including ~0.5 min scene loading), 0.6–0.9 ms. Peak training memory 5.0 GB (ours).

### 3c. Underfitting, not overfitting, at 1K (`scripts/train_view_psnr.py`)

PSNR on 25 training views vs the 200 test views:

| run | ours train / test (gap) | 3DGS train / test (gap) |
|---|---|---|
| lego 1K | 23.12 / 22.53 (+0.59) | 24.87 / 24.44 (+0.43) |
| chair 1K | 27.99 / 27.10 (+0.89) | 28.93 / 28.37 (+0.56) |
| ficus 1K | 24.26 / 23.31 (+0.95) | 26.39 / 25.61 (+0.78) |
| lego 8K | 30.52 / 29.16 (+1.36) | 30.40 / 29.22 (+1.18) |
| ficus 8K | 31.14 / 29.75 (+1.39) | 32.33 / 30.96 (+1.37) |

(ours = combo_profile.) At 1K our model fits even the training views worse than 3DGS does the test
views; the train–test gaps are similar (ours 0.1–0.3 dB larger). So the 1K and Ficus losses are an
optimisation problem (the primitives do not reach a good configuration), not view-dependent
overfitting of the richer primitive. Hence the screen of section 4: optimisation settings only.

## 4. Optimisation screen at small budgets (fast protocol, 1K / 2K)

`scripts/screen_small_budget_2026-12-07.sh`: code8 plus one change at a time, 3,000 iterations, Lego / Chair /
Ficus at 1K and 2K. PSNR difference to code8 (output/fast/code8); single seed, so |diff| < ~0.7 dB is noise.

| variant | change | chair 1K | 2K | ficus 1K | 2K | lego 1K | 2K | mean |
|---|---|---|---|---|---|---|---|---|
| s_noreset | no opacity resets | −0.90 | −0.96 | −0.74 | −1.23 | −0.77 | −0.36 | −0.83 |
| s_attn5 | network / decoder lr 2e-3 → 5e-3 | −1.12 | −0.60 | +0.06 | −0.34 | −0.49 | +0.54 | −0.32 |
| s_thr1 | densify grad threshold 2e-4 → 1e-4 | −1.09 | +0.36 | −0.13 | +0.04 | −0.87 | +0.11 | −0.26 |
| s_scal2 | scaling lr 5e-3 → 1e-2 | +0.01 | +0.39 | −0.23 | −0.29 | −0.21 | +0.56 | +0.04 |
| s_xyz2 | position lr ×2 (`--xyz_lr_scale 2`) | −0.04 | +0.57 | +0.49 | +0.37 | +0.96 | +1.47 | **+0.64** |
| s_noreloc | no relocation (follow-up) | −0.51 | −0.31 | +0.09 | −0.47 | +0.59 | −0.05 | −0.11 |
| s_xyz4 | position lr ×4 (follow-up) | +0.96 | +0.67 | +1.46 | +2.44 | +1.10 | +1.85 | **+1.41** |

- Opacity resets matter (all 6 worse without them); the network learning rate, the densification threshold and
  the scaling learning rate are at or near their best.
- Relocation neither helps nor hurts at 1K / 2K (s_noreloc −0.11, noise); kept.
- **The position learning rate is the one setting that matters**: ×2 better in 5 of 6 pairs (+0.64 dB), ×4 in all 6
  (+1.41 dB; Ficus 2K +2.44), and ×4 is better in SSIM and LPIPS too in every pair. With few primitives each one has to travel
  further.
- **Why, in part: our position schedule was not the 3DGS one.** Both decay the position rate exponentially from
  1.6e-4 to 1.6e-6 (× scene extent), but 3DGS spreads the decay over 30,000 steps whatever the run length
  (`position_lr_max_steps`), so a 7K 3DGS run ends at 34% of the initial rate; ours decayed over the run itself
  (`max_steps = iterations`) and ended at 1%. Over 7K iterations our mean position rate was 2.85× lower than
  that of 3DGS (same ratio for the compressed 3K schedule). New flag `--xyz_lr_max_steps 30000` reproduces the
  3DGS schedule (scaled by `--schedule_scale`); default unchanged so earlier runs stay reproducible.
- Two runs died at start-up (s_noreloc Lego 1K at 09:03, right after the queue was killed; s_xyz2 Chair 2K
  at 09:39). stderr had been discarded, so the cause is unknown; both re-ran without problems in the
  follow-up (`scripts/screen_followup_2026-12-07.sh`, which keeps stderr and retries once).

### 4b. Position learning-rate sweep (`scripts/screen_xyz_lr_2026-12-07.sh`)

Same protocol, PSNR difference to code8:

| variant | position rate | chair 1K | 2K | ficus 1K | 2K | lego 1K | 2K | mean |
|---|---|---|---|---|---|---|---|---|
| s_xyz2 | ×2, decay over the run | −0.04 | +0.57 | +0.49 | +0.37 | +0.96 | +1.47 | +0.64 |
| s_xyz4 | ×4, decay over the run | +0.96 | +0.67 | +1.46 | +2.44 | +1.10 | +1.85 | +1.41 |
| s_xyz8 | ×8, decay over the run | +0.95 | +0.87 | +1.41 | +2.32 | +1.58 | +1.83 | +1.49 |
| s_xyz16 | ×16, decay over the run | +0.75 | +0.69 | +1.08 | +1.87 | +1.38 | +1.43 | +1.20 |
| s_xyz1_30k | ×1, 3DGS schedule (decay over 30K) | +0.85 | +0.92 | +0.77 | +1.08 | +1.67 | +1.50 | +1.13 |
| s_xyz4_30k | ×4, 3DGS schedule | +0.26 | −0.22 | +0.90 | +1.37 | +1.56 | +0.95 | +0.80 |

- Using the 3DGS schedule alone (×1) gives +1.13 dB, so most of the gain is the schedule fix. A higher start that
  still decays to a low final rate is better again (×4–×8, +1.4–1.5); keeping the rate high to the end (×4 with
  the 3DGS schedule) is worse than either; ×16 is past the optimum.
- Chosen: **×4, decay over the run** (`--xyz_lr_scale 4`), the lower end of the plateau (larger budgets need
  less travel).
- **Fairness check: capped 3DGS with its own position rate ×4** (`TAG=_xyz4`, full 7K protocol). It gets worse,
  so the paper settings stay the 3DGS baseline:

| 3DGS PSNR | lego 1K | 2K | chair 1K | 2K | ficus 1K | 2K |
|---|---|---|---|---|---|---|
| paper settings | 24.44 | 25.80 | 28.37 | 30.34 | 25.61 | 27.17 |
| position rate ×4 | 23.95 | 25.28 | 27.79 | 29.19 | 25.60 | 27.19 |

  (×8 for 3DGS was planned but dropped: ×4 already hurts it on two scenes and leaves the third unchanged.)
- Another silent start-up death (s_xyz1_30k Lego 1K try 1, 11:52: no Python error, empty stderr, died before the
  first checkpoint), so these are native exits at start-up (three today, out of over a hundred runs); the retry
  handles them.

## 5. Full 7K runs with position learning rate ×4 vs 3DGS (`scripts/full_queue_xyz_2026-12-07.sh`)

code8_xyz4 = code8 + `--xyz_lr_scale 4` (68 parameters per primitive + 1,872 shared), seed 0, same protocol and
laptop as section 3b. PSNR / SSIM / LPIPS, PSNR difference to 3DGS in brackets:

| scene | budget | 3DGS capped | code8 | code8_xyz4 |
|---|---|---|---|---|
| lego | 1K | 24.44 / 0.861 / 0.162 | 22.99 / 0.846 / 0.159 (−1.45) | 23.41 / 0.860 / 0.146 (−1.03) |
| lego | 2K | 25.80 / 0.893 / 0.129 | 24.52 / 0.878 / 0.130 (−1.29) | **26.30 / 0.900 / 0.111 (+0.50)** |
| lego | 4K | 27.50 / 0.919 / 0.097 | 27.25 / 0.916 / 0.092 (−0.25) | **28.14 / 0.928 / 0.082 (+0.64)** |
| lego | 8K | 29.22 / 0.944 / 0.065 | 28.95 / 0.939 / 0.066 (−0.27) | **29.45 / 0.945 / 0.060 (+0.22)** |
| chair | 1K | 28.37 / 0.933 / 0.088 | 27.11 / 0.923 / 0.085 (−1.26) | **28.54 / 0.937 / 0.073 (+0.17)** |
| chair | 2K | 30.34 / 0.951 / 0.064 | 30.25 / 0.952 / 0.057 (−0.09) | **30.94 / 0.957 / 0.053 (+0.61)** |
| chair | 4K | 31.91 / 0.965 / 0.047 | 31.79 / 0.965 / 0.044 (−0.12) | **32.36 / 0.969 / 0.039 (+0.45)** |
| chair | 8K | 33.35 / 0.975 / 0.033 | 33.38 / 0.975 / 0.031 (+0.03) | **33.71 / 0.978 / 0.028 (+0.37)** |
| ficus | 1K | 25.61 / 0.940 / 0.069 | 24.08 / 0.924 / 0.072 (−1.53) | 24.68 / 0.933 / 0.065 (−0.93) |
| ficus | 2K | 27.17 / 0.957 / 0.050 | 26.47 / 0.950 / 0.048 (−0.70) | **27.79 / 0.961 / 0.041 (+0.63)** |
| ficus | 4K | 29.95 / 0.974 / 0.028 | 27.79 / 0.962 / 0.037 (−2.16) | 29.94 / 0.973 / 0.026 (−0.01) |
| ficus | 8K | 30.96 / 0.980 / 0.020 | 30.37 / 0.975 / 0.024 (−0.59) | **31.45 / 0.980 / 0.020 (+0.49)** |

| | mean PSNR diff | PSNR wins | SSIM wins | LPIPS wins |
|---|---|---|---|---|
| code8 | −0.81 | 1/12 | 2/12 | 7/12 |
| **code8_xyz4** | **+0.18** | **9/12** | **9/12** | **12/12** |

- **At equal primitive count, ahead of capped 3DGS on all three scenes from 2K up** (+0.2 to +0.6 dB; Ficus 4K
  level), and on Chair already at 1K. **LPIPS better in all 12 pairs.** Behind only at 1K on Lego and Ficus
  (−1.0 / −0.9 dB, half the earlier gap).
- One position-rate change moved code8 by +1.0 dB on average (from −0.81 to +0.18 vs 3DGS), the same size as in
  the fast screen.
- **Equal parameter count** (3DGS PSNR interpolated at our parameter count, `compare_3dgs.py`): Lego 2K / 4K / 8K
  +0.12 / +0.27 / −0.10, Chair 2K / 4K / 8K +0.25 / +0.14 / +0.13, Ficus 2K / 4K / 8K 0.00 / −0.23 / +0.44
  (mean +0.11 dB over 2K–8K); at 1K −0.30 / −1.36 / −1.31 (Chair / Lego / Ficus). So from 2K up we match 3DGS at the
  same memory too, with 68 numbers per primitive against 59.
- Cost unchanged in kind: training 4.1–8.2 min (3DGS 1.1–1.3), render 12–24 ms (3DGS 0.6–0.9).
- One seed here; section 6 adds a second seed for both methods.

## 6. Second seed (`scripts/full_queue_seed1_2026-12-07.sh`)

Seed 1 for both methods at 1K–8K: capped 3DGS with `KERBL_SEED=1` (output/kerbl_<scene>_melissa_<N>k_s1) and
code8_xyz4 with `--seed 1`. 3DGS varies little between seeds (Lego: ≤ 0.1 dB); ours more (Lego 1K −1.03 / −2.36,
Lego 2K +0.50 / −0.41). PSNR difference to capped 3DGS, ours seed n against 3DGS seed n
(`python scripts/compare_3dgs.py --seeds 0 1`):

| scene | budget | seed 0 | seed 1 | mean |
|---|---|---|---|---|
| lego | 1K | −1.03 | −2.36 | −1.69 |
| lego | 2K | +0.50 | −0.41 | +0.04 |
| lego | 4K | +0.64 | +0.62 | +0.63 |
| lego | 8K | +0.22 | +0.31 | +0.27 |
| chair | 1K | +0.17 | +0.13 | +0.15 |
| chair | 2K | +0.61 | +0.23 | +0.42 |
| chair | 4K | +0.45 | +0.14 | +0.30 |
| chair | 8K | +0.37 | −0.22 | +0.07 |
| ficus | 1K | −0.93 | −0.73 | −0.83 |
| ficus | 2K | +0.63 | +0.74 | +0.68 |
| ficus | 4K | −0.01 | +1.12 | +0.56 |
| ficus | 8K | +0.49 | +0.52 | +0.51 |

Seed means over the 12 pairs: +0.09 dB, PSNR and SSIM better than 3DGS in 10, LPIPS better in 11 (Ficus 8K equal:
+0.0001). Equal parameter count (2-seed means; 8K has no 3DGS seed-1 run above it to interpolate with): Chair
2K / 4K +0.05 / −0.04, Ficus +0.14 / +0.27, Lego −0.33 / +0.27; 1K −0.3 to −2.0.

The queue then went on to combo_profile with position lr ×4 (`scripts/full_queue_xyz_2026-12-07.sh`); stopped
at 16:26 before its first run, to hand the laptop back. Not needed for the conclusions below.

## 7. Conclusions

1. **Yes, now better than 3DGS in one respect, and in more than one.** At equal primitive count, from 2K up, code8
   with position learning rate ×4 is ahead of capped 3DGS in all 9 (scene, budget) pairs on the 2-seed mean
   (+0.39 dB mean, +0.04 to +0.68; both seeds ahead in 6, split on Lego 2K, Chair 8K, Ficus 4K), and its LPIPS
   is better in 11 of 12 pairs. The
   pictures agree: at 2K ours is visibly sharper (`results/2026-12-07_vs_3dgs/views_2k_seed0.png`). This is the
   project's question (fewer distributions at high quality) answered positively for 2K–8K primitives.
2. **At equal memory we are about level** (68 numbers per primitive + 1,872 shared, against 59), no longer
   1.7–6.8 dB behind as with 268 per primitive.
3. **1K is still lost** on Lego and Ficus (−1.7 / −0.8 dB), and Lego 1K is also where the seed spread is largest.
4. **The gain came from optimisation, not from the primitive**: the train-view check (section 3c) showed
   underfitting, a one-change-at-a-time screen pointed at the position rate, and the cause was a schedule
   mismatch with 3DGS (decay over the run instead of over 30K steps). The same change hurts 3DGS, so the
   comparison stays fair with 3DGS at its paper settings.
5. **Cost is unchanged and is our weak side**: 4–8 min training (3DGS ~1.2), 12–24 ms per frame (3DGS < 1).

Next, if there is time: a third seed at 1K / 2K (largest spread); combo_profile with ×4 (is the shared decoder
still free once optimisation is fixed?); the 1K gap (maybe a position rate tuned per budget); render speed.
