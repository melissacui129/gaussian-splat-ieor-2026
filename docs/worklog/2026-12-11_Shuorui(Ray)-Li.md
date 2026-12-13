# Worklog 2026-12-11 — Shuorui (Ray) Li

Continues `2026-12-07_Shuorui(Ray)-Li.md`. Overnight, laptop only (RTX 4070 Laptop GPU, one run at a time).
Starting point: code8 + position learning rate ×4 (`--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02
--relocate_gap 500 --profile --code_dim 8 --xyz_lr_scale 4`) is ahead of capped 3DGS from 2K primitives up, but
only by +0.39 dB on average, is behind at 1K, and is about level at equal parameter count. Goal for the night:
find a larger, clearer advantage. Method: screen changes cheaply at small budgets (fast protocol,
`scripts/run_fast.sh`: 3,000 iterations with the 7K schedule compressed, Lego / Chair / Ficus × 1K / 2K,
seed 0), then scale the winners to 4K / 8K and the full 7K protocol against 3DGS.

Noise level: with one seed, a single (scene, budget) difference below ~0.5 dB means little; a change counts if it
wins on (nearly) all 6 pairs. The base run's Lego 1K (23.58) looks like a low draw and its Ficus 2K (27.56) like a
high one: almost every variant is up on the first and down on the second.

## 1. Bug fix: relocation could exceed the primitive budget

While watching the first run with `--relocate_frac 0.10`, its primitive count rose to 1,115 at a budget of 1,000.
Cause (`LocalFactorizedModel.densify_and_prune`): when nearly every primitive is a densification candidate, fewer
than `n_drop` non-candidates are left, so the lowest-opacity selection also picked candidates; a candidate that
was then split was removed once but counted as removed twice, so more primitives were added than the room made.
Fix: drop only non-candidates (`n_drop = min(n_drop, number of non-candidates)`), plus a hard guarantee at the end
of every densification step (if N > budget, the most transparent extras are pruned).

Effect on earlier results: of 258 finished runs, 10 ended 1–3 primitives over budget (≤ 0.3%), all with the
default 2% relocation, e.g. `output/full/code8_xyz4/lego_1k_s0` (1,001 at 1,000). Negligible; earlier numbers
stand. The first 10% run was discarded and rerun after the fix (all wave runs below hold their budget exactly).

## 2. New options (all off by default; earlier runs unchanged)

- `--code_sh` (+ `--sh_dec_lr`): the 45 higher-order SH coefficients (view-dependent colour) are decoded from the
  per-primitive code by a second shared linear map (`sh_b + c_i @ sh_w`, both zero at the start) instead of being
  stored. A primitive then stores 23 numbers (xyz 3, rotation 4, scale 3, opacity 1, base colour 3, code 8,
  profile 1) instead of 68; 3DGS stores 59.
- `--noise_lr`, `--opacity_reg`, `--scale_reg`: the 3DGS-MCMC ingredients (Kheradmand et al. 2024). After each
  step, positions get noise `Σ ε · noise_lr · position_lr · sigmoid(100 (0.005 − opacity))` (Σ = R S² Rᵀ), so
  nearly transparent primitives explore and opaque ones stay; the noise pauses within `--relocate_gap` after an
  opacity reset, when every opacity is low. L1 penalties on opacity and scale as in MCMC (0.01 each there).

## 3. Wave 1 (`scripts/screen_wave1_2026-12-11.sh`), vs code8 + position lr ×4 (`output/fast/s_xyz4`)

PSNR difference per pair, mean, pairs won, mean SSIM / LPIPS difference, stored numbers per primitive (incl. the
shared decoder spread over the primitives), train minutes and render ms (means):

| variant | flags | chair 1K | chair 2K | ficus 1K | ficus 2K | lego 1K | lego 2K | mean | wins | ΔSSIM | ΔLPIPS | numbers / prim | train min | render ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (s_xyz4) | | 28.63 | 29.84 | 24.87 | 27.56 | 23.58 | 25.99 | | | | | 69 | 2.3 | 13.0 |
| **w_reloc10** | `--relocate_frac 0.10` | +0.44 | +0.42 | +0.20 | +0.31 | +0.92 | +0.29 | **+0.43** | **6/6** | +0.0045 | −0.0039 | 69 | 2.5 | 14.0 |
| w_reloc5 | `--relocate_frac 0.05` | +0.17 | +0.44 | +0.10 | +0.13 | +0.91 | +0.12 | +0.31 | 6/6 | +0.0034 | −0.0032 | 69 | 2.6 | 12.5 |
| w_s16 | `--samples 16` | +0.09 | +0.24 | +0.16 | −0.16 | +1.23 | +0.03 | +0.27 | 5/6 | +0.0029 | −0.0023 | 69 | 3.8 | 17.8 |
| w_codelr4 | `--code_lr 0.02` | +0.02 | +0.15 | −0.14 | −0.96 | +0.64 | −0.03 | −0.05 | 3/6 | +0.0011 | −0.0010 | 69 | 2.9 | 14.0 |
| w_nets16 | `--hidden 16 --d_qk 16 --z_bins 32` | −0.26 | +0.31 | −0.22 | −1.34 | +0.86 | −0.05 | −0.12 | 2/6 | +0.0005 | −0.0002 | 73 | 4.1 | 23.3 |
| w_prof4 | `--profile_lr 0.04` | +0.07 | +0.23 | −0.29 | −1.01 | +0.53 | −0.28 | −0.12 | 3/6 | −0.0007 | +0.0010 | 69 | 2.7 | 15.8 |
| w_sh1 | `--sh_degree 1` | −0.55 | −0.52 | −0.54 | −0.77 | +0.85 | −0.29 | −0.30 | 1/6 | −0.0010 | −0.0001 | 33 | 2.6 | 12.7 |
| w_codesh4 | `--code_sh --sh_dec_lr 1e-4` | −0.52 | −0.59 | −0.64 | −0.98 | +0.74 | −0.49 | −0.42 | 1/6 | −0.0027 | +0.0016 | 25 | 2.7 | 15.4 |
| w_codesh | `--code_sh` (decoder rate 2.5e-5) | −1.15 | −1.16 | −0.21 | −0.97 | +0.45 | −0.51 | −0.59 | 1/6 | −0.0040 | +0.0030 | 25 | 2.7 | 14.2 |

- **Relocation is the lever**: 2% → 5% → 10% of the primitives per densification step gives +0.31 → +0.43 dB, every
  pair improved. At a full budget the model keeps moving its least useful (most transparent) primitives to where
  the gradient is largest; at small budgets that matters more than any network or rate change. Wave 2 goes further.
- 16 samples per segment: +0.27 dB (driven by Lego 1K) at 1.3× render and 1.5× train cost. Held back.
- Larger networks (free in stored numbers thanks to the shared decoder), code rate ×4, profile rate ×4: no gain.
- Smaller primitives: dropping view-dependent colour to degree 1 (33 numbers) or decoding it from the code (25
  numbers) costs 0.3–0.4 dB at equal primitive count, i.e. far less than the factor 2–2.8 in size would buy back at
  equal memory. Kept for the memory comparison (section 5), with the fairness check that 3DGS can shrink its
  colour the same way (SH degree 0 / 1).

## 4. Wave 2 (`scripts/screen_wave2_2026-12-11.sh`), vs w_reloc10 — interrupted

| variant | flags (on top of reloc 10%) | chair 1K | chair 2K | ficus 1K | ficus 2K | lego 1K | lego 2K | mean | wins |
|---|---|---|---|---|---|---|---|---|---|
| base (w_reloc10) | | 29.07 | 30.26 | 25.08 | 27.88 | 24.50 | 26.28 | | |
| x_reloc30 | `--relocate_frac 0.30` | +0.06 | +0.03 | +0.14 | +0.13 | +0.17 | +0.05 | +0.10 | 6/6 |
| x_reloc20 | `--relocate_frac 0.20` | | | | | | | +0.04 | 3/6 |
| x_noise | `--noise_lr 5e5` | −1.75 | −0.06 | −2.66 | −4.04 | −0.30 | −0.07 | −1.48 | 0/6 |
| x_reg | `--opacity_reg 0.01 --scale_reg 0.01` | −1.54 | (lost) | (lost) | (lost) | +0.10 | (lost) | | |

- Relocation saturates between 10% and 30% (+0.04 / +0.10 dB): 10% stays the setting.
- MCMC position noise and the L1 penalties at MCMC's strengths hurt clearly; not pursued.
- **The queue died at about 06:30** during x_reg: Git Bash could no longer fork new processes ("Resource temporarily
  unavailable"), most likely too many processes alive at once (the queue plus my progress-watching `tail -f`
  processes). Lost: rest of x_reg, x_gap0, x_noisereg, x_codesh4 / x_codesh16, the 3DGS SH degree 0 / 1 runs and
  the full-protocol queue (`scripts/full_queue_2026-12-11.sh`, not started). Since then: one queue at a time, no
  long-lived watcher processes.

### Indicative comparison with capped 3DGS (fast runs, 3K iterations, vs 3DGS full 7K, 2 seeds)

| PSNR | 3DGS capped | ours before (7K, 2 seeds) | ours + reloc 10% (fast, 1 seed) |
|---|---|---|---|
| Lego 1K | 24.49 | 22.80 | 24.50 |
| Chair 1K | 28.32 | 28.47 | 29.07 |
| Ficus 1K | 25.34 | 24.51 | 25.08 |
| Lego 2K | 25.85 | 25.89 | 26.28 |
| Chair 2K | 30.33 | 30.75 | 30.26 |
| Ficus 2K | 27.19 | 27.87 | 27.88 |

Different iteration counts and seeds, so only indicative; the 1K gap to 3DGS mostly closes. Needs the full queue.

## 5. Speed (afternoon)

### 5.1 Where the render time goes

`scripts/bench_render.py` (new) reloads finished runs and times them back to back on an idle GPU (warm-up pass +
2 timed passes over the 200 test views, median per view), because the render time that training writes drifts with
the laptop GPU's state. It reports the whole frame and the per-view preparation (`prepare()`) separately.
On the w_reloc10 models: **10.6 ms per frame, of which 7.8 ms is preparation** and 2.8 ms the CUDA render kernel.
The preparation is ~60 small PyTorch operations (networks, k-grid, SH colour, screen rectangles, two sorts) whose
cost is launch overhead, not arithmetic. So fewer samples or smaller networks could at most save the 2.8 ms.

### 5.2 Inference-only preparation (no change to training or to any image)

- `factorized_tiles.prepare_static(model)`: everything that does not depend on the view (opacity → density,
  rotations, scales, decoded per-primitive networks, k-grid, folded A / c, profile exponents, box-corner offsets,
  SH coefficients), once per trained model.
- `factorized_tiles.prepare_fast(static, cam)`: the per-view rest in PyTorch, one sort of (tile, depth-rank) keys
  instead of two stable sorts. Identical tile lists and images (checked on 400 views).
- `factorized_prep_cuda.prepare_cuda(static, cam)` + `cuda/factorized_prep.cu`: the per-view work as in the 3DGS
  rasterizer: one thread per primitive for colour, screen rectangle, tile count (`k_pre`); one for writing the
  (tile, depth-rank) keys (`k_dup`); one key sort. `bench_render.py --check --prep cuda`: identical tile lists on all
  600 checked views (Lego 1K, Chair 1K, Ficus 2K), max pixel difference 2.4e-7. (A first version computed the centre
  depth in the kernel; two near-tied centres then swapped order in 2 Lego views — the depth for the order is now
  computed as in `prepare()`.)

### 5.3 Speed screen (`scripts/screen_speed_2026-12-11.sh`), vs w_reloc10; render ms from bench_render

| variant | flags | Δ PSNR mean | wins | ΔSSIM | ΔLPIPS | render ms, old prep | **render ms, CUDA prep** | train min |
|---|---|---|---|---|---|---|---|---|
| w_reloc10 (base) | | | | | | 10.57 | **3.27** | 2.5 |
| v_tf32 | `--kernel_precision tf32` (ignored by the CUDA kernels: a rerun of the base) | +0.03 | 4/6 | +0.0006 | −0.0002 | 10.56 | 3.33 | 2.1 |
| v_s4 | `--samples 4` | −0.18 | 2/6 | −0.0012 | +0.0013 | 9.90 | **2.28** | 1.9 |
| v_s2 | `--samples 2` | −0.95 | 0/6 | −0.0112 | +0.0103 | 9.39 | 1.82 | 1.8 |
| v_h4 | `--hidden 4 --d_qk 4` | −0.15 | 1/6 | −0.0006 | +0.0011 | 10.45 | 2.90 | 2.2 |
| v_z8 | `--z_bins 8` | −0.12 | 2/6 | −0.0008 | +0.0019 | 10.11 | 2.64 | 2.1 |
| v_lite | `--samples 4 --hidden 4 --d_qk 4 --z_bins 8` | −0.19 | 3/6 | −0.0009 | +0.0017 | 9.44 | **1.82** | 1.7 |

Per pair (chair 1K / 2K, ficus 1K / 2K, lego 1K / 2K): v_s4 −0.15 −0.03 −0.48 −0.75 +0.26 +0.06; v_lite −0.27 +0.01
−0.05 −1.23 +0.37 +0.02; v_tf32 (= noise) −0.23 −0.13 +0.13 +0.38 +0.03 +0.03.

- The **CUDA preparation is the big speed win: 3.2× faster frames (10.6 → 3.3 ms) at identical output.**
- Then 4 samples −30% (2.3 ms), all three reductions together −44% (1.8 ms), each for ~0.1–0.2 dB, most of it on
  Ficus 2K, the noisiest pair (the base's own rerun v_tf32 differs by +0.38 dB there). 2
  samples is too coarse (−0.95 dB).
- Capped 3DGS renders the same scenes in 0.65–0.9 ms (its own CUDA rasterizer, same laptop). Gap: ~15× before
  → ~3.5–4× (full quality) / ~2.5× (v_lite).
- The remaining ~0.9 ms preparation is mostly fixed overhead (a host sync for the entry count, sort, a few
  launches); the render kernel's per-call overhead (camera `.tolist()` syncs, allocations) is the next target.

## 6. Wave B (`scripts/screen_waveB_2026-12-11.sh`), quality follow-ups vs w_reloc10 — nothing adopted

| variant | flags | chair 1K | chair 2K | ficus 1K | ficus 2K | lego 1K | lego 2K | mean | wins |
|---|---|---|---|---|---|---|---|---|---|
| v_tf32 (= rerun of the base) | | −0.23 | −0.13 | +0.13 | +0.38 | +0.03 | +0.03 | +0.03 | 4/6 |
| b_from200 | `--densify_from 200` | +0.07 | +0.09 | +0.14 | −1.13 | +0.09 | +0.05 | −0.11 | 5/6 |
| b_gap0 | `--relocate_gap 0` | −0.56 | −0.10 | +0.12 | −0.31 | −0.10 | −0.03 | −0.16 | 1/6 |
| b_scale2 | `--scaling_lr 0.01` | +0.01 | +0.13 | −0.19 | −1.29 | +0.45 | −0.12 | −0.17 | 3/6 |
| b_grad1 | `--densify_grad_threshold 1e-4` | −0.40 | −0.21 | +0.22 | −0.92 | +0.22 | −0.35 | −0.24 | 2/6 |
| b_noreset | `--opacity_reset_interval 0` | −0.34 | +0.29 | −0.93 | −0.63 | −0.06 | −0.15 | −0.30 | 1/6 |
| b_codesh4 | `--code_sh --sh_dec_lr 1e-4` (25 numbers / prim) | −0.99 | −0.87 | −0.40 | −1.19 | −0.37 | −0.35 | −0.70 | 0/6 |

- Ficus 2K is the noisiest pair (the base and its rerun differ by 0.38 dB) and every variant loses 0.3–1.3 dB
  there, so the 3DGS schedule settings seem to matter most for that pair; on the other five columns
  earlier densification (b_from200) is the only candidate (+0.05–0.14 on each),
  i.e. within the ±0.4 dB noise of one seed. Not adopted without a second seed.
- Opacity resets, the gradient threshold and the post-reset pause all matter in the expected direction (removing them
  hurts); the 3DGS schedule stays.
- Colour from the code (25 numbers per primitive) costs 0.7 dB at 10% relocation — more than at 2% (0.42): the
  smaller primitive does not benefit as much from relocation. The memory story stays with the 69-number primitive.

## 7. State at the end of the day

- Best model: code8 + position lr ×4 + **relocate 10%** (fast-protocol gain +0.43 dB, 6/6). Full 7K runs vs 3DGS with
  it (`scripts/full_queue_2026-12-11.sh`) not yet run.
- Rendering: inference-only CUDA preparation, 3.2× faster frames at identical output (3.3 ms vs 3DGS 0.65–0.9 ms);
  optional 4 samples / smaller networks down to 1.8 ms for ~0.2 dB.

## 8. Night: full 7K runs with 10% relocation vs capped 3DGS (`scripts/full_queue_2026-12-11.sh`)

(The queue was launched at ~17:55 but its first run only started at 22:01 — the laptop appears to have been in
standby in between; the runs themselves took the usual 4–8 minutes. Step 2, colour from the code, was dropped after
wave B.) 2-seed means (seeds 0, 1) for every model; 3DGS = paper code capped at N Gaussians (2026-12-07 runs).

| PSNR | 3DGS capped | ours before (code8_xyz4, 2% reloc) | **ours, 10% reloc (code8_xyz4_r10)** | vs 3DGS | SSIM 3DGS / ours | LPIPS 3DGS / ours |
|---|---|---|---|---|---|---|
| Lego 1K | 24.49 | 22.80 | **25.32** | **+0.82** | 0.8632 / 0.8800 | 0.1613 / 0.1330 |
| Chair 1K | 28.32 | 28.47 | **29.28** | **+0.96** | 0.9331 / 0.9417 | 0.0889 / 0.0679 |
| Ficus 1K | 25.34 | 24.51 | 25.15 | −0.20 | 0.9364 / 0.9410 | 0.0733 / 0.0578 |
| Lego 2K | 25.85 | 25.89 | **26.94** | **+1.10** | 0.8932 / 0.9064 | 0.1295 / 0.1067 |
| Chair 2K | 30.33 | 30.75 | **31.02** | **+0.69** | 0.9517 / 0.9569 | 0.0646 / 0.0519 |
| Ficus 2K | 27.19 | 27.87 | **27.89** | **+0.70** | 0.9569 / 0.9617 | 0.0492 / 0.0392 |
| Lego 4K | 27.52 | 28.15 | 28.31 | +0.79 | 0.9197 / 0.9284 | 0.0968 / 0.0811 |
| Chair 4K | 32.00 | 32.29 | 31.89 | −0.11 | 0.9660 / 0.9669 | 0.0466 / 0.0404 |
| Ficus 4K | 29.60 | 30.15 | 30.06 | +0.46 | 0.9727 / 0.9733 | 0.0296 / 0.0274 |
| Lego 8K | 29.22 | 29.49 | 29.24 | +0.02 | 0.9436 / 0.9443 | 0.0657 / 0.0594 |
| Chair 8K | 33.57 | 33.65 | 32.63 | −0.94 | 0.9762 / 0.9736 | 0.0324 / 0.0320 |
| Ficus 8K | 30.91 | 31.42 | 30.97 | +0.05 | 0.9794 / 0.9779 | 0.0199 / 0.0217 |

- **Ours beats capped 3DGS in PSNR 9/12, SSIM 10/12, LPIPS 11/12.** At 1K–2K by 0.7–1.1 dB in 5 of 6 pairs, and in
  SSIM and LPIPS in all 6 (e.g. LPIPS −18% to −24% relative at 1K). Lego 1K went from −1.69 dB to +0.82 dB.
- At 8K, 10% relocation is worse than 2% (Chair −1.0, Ficus −0.45 dB): moving 800 primitives per step at 8K is too
  much churn. Hypothesis: the number moved per step (100–200) is what matters → `scripts/full_queue_reloc_count_2026-12-12.sh`
  (4K at 5%, 8K at 2.5%, i.e. ~200 per step; seeds 0 and 1).
- Fast-protocol second seed for earlier densification (b_from200 vs w_reloc10): seed 0 −0.11 (5/6), seed 1 +0.24
  (4/6), mean of 12 pairs +0.07 dB, 9/12 wins — likely a small real gain, too small to adopt now.

## 9. After midnight (Dec 12): relocate ~200 per step at 4K / 8K (`scripts/full_queue_reloc_count_2026-12-12.sh`)

4K at 5%, 8K at 2.5% relocation (≈200 primitives per densification step), seeds 0 and 1, full 7K protocol
(`output/full/code8_xyz4_rcount`). Together with the 10% runs at 1K / 2K (100 / 200 per step) this is one rule:
**relocate 10% of the budget per step, at most ~200 primitives.** 2-seed means; in brackets ours − 3DGS per seed.

| PSNR | 3DGS capped | ours before (2% reloc) | **ours, rule** | vs 3DGS (s0 / s1) | SSIM 3DGS / ours | LPIPS 3DGS / ours |
|---|---|---|---|---|---|---|
| Lego 1K | 24.49 | 22.80 | **25.32** | +0.82 (+0.89 / +0.76) | 0.8632 / 0.8800 | 0.1613 / 0.1330 |
| Chair 1K | 28.32 | 28.47 | **29.28** | +0.96 (+0.75 / +1.17) | 0.9331 / 0.9417 | 0.0889 / 0.0679 |
| Ficus 1K | 25.34 | 24.51 | 25.15 | −0.20 (−0.32 / −0.07) | 0.9364 / 0.9410 | 0.0733 / 0.0578 |
| Lego 2K | 25.85 | 25.89 | **26.94** | +1.10 (+1.20 / +0.99) | 0.8932 / 0.9064 | 0.1295 / 0.1067 |
| Chair 2K | 30.33 | 30.75 | **31.02** | +0.69 (+0.72 / +0.67) | 0.9517 / 0.9569 | 0.0646 / 0.0519 |
| Ficus 2K | 27.19 | 27.87 | **27.89** | +0.70 (+0.79 / +0.61) | 0.9569 / 0.9617 | 0.0492 / 0.0392 |
| Lego 4K | 27.52 | 28.15 | **28.31** | +0.79 (+0.73 / +0.86) | 0.9197 / 0.9289 | 0.0968 / 0.0808 |
| Chair 4K | 32.00 | 32.29 | 31.99 | −0.01 (+0.27 / −0.29) | 0.9660 / 0.9666 | 0.0466 / 0.0404 |
| Ficus 4K | 29.60 | 30.15 | **30.74** | +1.14 (+0.58 / +1.70) | 0.9727 / 0.9758 | 0.0296 / 0.0243 |
| Lego 8K | 29.22 | 29.49 | **29.49** | +0.27 (+0.25 / +0.29) | 0.9436 / 0.9464 | 0.0657 / 0.0585 |
| Chair 8K | 33.57 | 33.65 | **33.69** | +0.12 (+0.39 / −0.15) | 0.9762 / 0.9774 | 0.0324 / 0.0288 |
| Ficus 8K | 30.91 | 31.42 | **31.33** | +0.42 (+0.31 / +0.53) | 0.9794 / 0.9796 | 0.0199 / 0.0201 |

- **Ours beats capped 3DGS at equal primitive count in PSNR 10/12, SSIM 12/12, LPIPS 11/12** (the misses: Chair 4K
  −0.01 dB, a tie; Ficus 1K −0.20 dB; LPIPS Ficus 8K 0.0201 vs 0.0199). Mean PSNR gain +0.57 dB.
- The ~200 cap removes the 8K loss of 10% relocation (Chair 8K 32.63 → 33.69, Ficus 8K 30.97 → 31.33) and adds
  +0.6 dB at Ficus 4K. vs the old 2% model it is about level at 8K (−0.09 to +0.04) and better at 1K–4K.
- Caveat: the cap (~200) was chosen after seeing the 10% runs on these same three scenes, so it is a tuned
  hyperparameter, not an independent test. A held-out scene (e.g. Drums / Materials / Ship) would confirm it.
- Our primitive stores 69 numbers vs 59 for a 3DGS Gaussian (+17%); at equal primitive count ours still uses more
  memory, so the claim is "better quality at equal primitive count", not at equal bytes.

### Render time, same laptop, back to back (seed-0 models, 200 test views, median ms per frame)

| | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| 3DGS capped (`kerbl_stats.py`, re-measured; old stats kept in stats_20261207.json) | 0.59–0.74 | 0.76–0.87 | 0.72–0.84 | 0.70–0.85 |
| ours, CUDA preparation (`bench_render.py --prep cuda`) | 2.7–3.4 | 3.8–4.2 | 5.8–6.3 | 8.9–10.2 |
| ours, original preparation | 10.8–13.1 | 10.8–14.3 | 13.2–14.8 | 16.5–19.7 |

The CUDA preparation makes our frames 2–4× faster, but we stay 4–13× slower than 3DGS, increasingly so with
more primitives (the per-sample network evaluation grows with the candidates per pixel). Speed is not where we win;
quality per primitive is.
