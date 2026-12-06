# Worklog 2026-12-06 — Shuorui (Ray) Li

Continues `2026-12-05_Shuorui(Ray)-Li.md` (fast test protocol, variants, first results). The queue was
resumed on the laptop (`scripts/fast_resume_2026-12-05.sh`, one training at a time) after the pause.
PSNR differences are to the `baseline` variant (colour head, H = 16, d_qk = 16, K = 32, 8 samples), same
scene and budget, seed 0; below ~0.7 dB a single pair is noise.

## 1. Fewer samples per ray (s4: `--samples 4`) — rejected

| | chair | ficus | lego |
|---|---|---|---|
| 1K | −0.21 | −0.04 | +0.29 |
| 2K | +0.06 | −0.06 | −0.21 |
| 4K | −0.28 | −0.66 | +0.22 |
| 8K | −0.40 | −0.55 | −0.21 |

Mean −0.17 dB, 3/12 better, and the loss grows with the budget (all six 4K/8K pairs but lego 4K are worse).
Training is 1.5–2× faster, but h8_k16 already gives that speed-up without a quality loss. Keep 8 samples.

## 2. Start small and grow (grow: `--init_prims budget/4`) — rejected

Starts from budget/4 random points; densification fills the budget by iteration ~600 in every run
(checked: 250 → 982–996 at 600 → 1000 at 1K), so the cap works as intended.

| | chair | ficus | lego |
|---|---|---|---|
| 1K | −1.55 | −0.77 | −0.01 |
| 2K | −0.71 | −0.60 | −0.07 |
| 4K | −0.41 | −0.88 | +0.07 |
| 8K | −0.13 | −0.56 | −0.34 |

Mean −0.50 dB, 1/12 better. Starting with the full budget of random points (the same start as capped
3DGS) is better, most of all at small budgets and on Ficus.

## 3. NaN primitives with `--profile`: found and fixed

**Diagnostic.** A Lego 2K `--profile` run under a wrapper that stops at the first non-finite gradient and
saves the renderer inputs and gradients (scratch script, not in the repo) stopped at step 1132: one
primitive (β = 4.92, ordinary scales and opacity) had NaN gradients for position, rotation, scales and β,
while its opacity, colour and network gradients were finite. Replaying that render and backward pass from
the saved inputs reproduces the NaN on the same primitive; a debug build of the kernel printed the sample.

**Cause.** `pgrad_kernel` processes the (pixel, primitive) rows in chunks of NT threads; in the last chunk
of a primitive the padding threads (`rv = false`) still run the per-sample math, with the ray of pixel
(0, 0) and `used = false`. Their contribution is zero (gsig = 0, so g·gg = 0), but the intermediate values
are not guarded. For this primitive that ray misses the box and is almost parallel to one of its axes
(local direction component 7e-8), so the slab test gives t0 = 1.2e7 and the sample lies ~1.6e8 box widths
out: r² = 2.4e16 and e = r^β = (r²)^(β/2) overflows to inf. Then g = 0, gg = 0 and
`-4.5 g gg (β/2) e / r²` = 0·inf = NaN, which goes into dL/du, dL/dv (→ centre, rotation, scales) and dL/dβ.
The Gaussian path computes `-9 hu g gg` (finite · 0 = 0), so it never overflows: that is why no baseline or
h8_k16 run had NaNs. The earlier hypothesis (miss rays of real rows) was close, but real rows always hit
the box; it is the padding rows.

**Fix** (`gaussian_renderer/cuda/factorized_tiles.cu`, profile branch of `pgrad_kernel`): compute the
profile gradient only when `g * gg != 0` (otherwise it is exactly zero). Inside the box |u|, |v| ≤ 1, so
r² ≤ 2 and e cannot overflow where the weight is nonzero. Checked on the saved step: no non-finite
gradient, and every other primitive's gradients equal the old kernel's to ≤ 3e-5 absolute (≤ 1e-8
relative; atomic-add order). The `--profile` grid of Dec 5 is re-run with the fix (section 5).

New tests: `tests/test_tiles.py` checks every CUDA gradient for finiteness and has a regression scene for
the NaN (a primitive with its u axis perpendicular to the pixel (0, 0) ray, β ≈ 8): the old kernel fails it
with NaN in exactly xyz / rotation / scaling / profile, the fixed one passes; all other cases unchanged.

## 4. Relocation with a gap after opacity resets (reloc_gap)

`--relocate_frac 0.02 --relocate_gap 500` (214 iterations at the fast schedule): no relocation in the
214 iterations after each opacity reset, when all opacities are ~0.01 and "lowest opacity" picks primitives
arbitrarily (worklog 2026-12-05, section 4c).

| | chair | ficus | lego |
|---|---|---|---|
| 1K | −0.44 (reloc −0.85) | +0.25 (−0.15) | −0.43 (−2.18) |
| 2K | +0.59 (+0.82) | +0.47 (+0.46) | +0.12 (+0.08) |
| 4K | +0.45 (+0.38) | +0.33 (+0.44) | +0.79 (+0.94) |
| 8K | +0.34 (+0.35) | +0.37 (+0.41) | +0.40 (+0.42) |

(PSNR difference to baseline; plain `reloc` in brackets.) Mean +0.27 dB, 10/12 better (reloc: +0.09,
9/12). At 2K–8K the gain is kept (+0.43 vs +0.48 dB, the same within noise); at 1K the loss shrinks from
−1.06 to −0.21 dB on average, which supports the explanation. Train times are normal (4.7–9.8 min; the
564-min reloc chair 1K was GPU contention). **Accepted**: relocation with the gap is part of the next
candidate baseline.

## 4b. Combined candidate (combo)

`--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500`: the two accepted changes
(smaller networks, relocation with gap) together. Queue: `scripts/fast_queue_2026-12-06.sh`.

| | chair | ficus | lego |
|---|---|---|---|
| 1K | −0.57 | −0.05 | −1.02 |
| 2K | +0.52 | +0.51 | −0.09 |
| 4K | +0.55 | +0.11 | +0.95 |
| 8K | +0.54 | +0.79 | +0.57 |

(PSNR difference to baseline.) Mean +0.23 dB, 8/12 better; at 2K–8K +0.49 dB (8/9), at 1K −0.55 dB.
Against reloc_gap (H = 16) it is a tie: mean −0.04 dB, 6/12 better, every pair within ±0.6 dB, so the
smaller networks cost nothing here either. All three 8K runs beat the baseline by 0.5–0.8 dB.

| (means over the 12 runs) | baseline | reloc_gap | combo |
|---|---|---|---|
| parameters per primitive | 731 | 731 | 267 |
| train time (min) | 8.2 | 6.1 | 3.5 |
| render time per view (ms) | 50.4 | 32.4 | 19.4 |

**New candidate baseline**: combo. Same or better quality than the Dec 5 baseline at 2K–8K, 2.7× fewer
parameters per primitive, ~2× faster training and ~2.5× faster rendering (times on the laptop, ±30%
from thermal throttling; part of the baseline grid ran next to the CUDA tests, so its times are somewhat
inflated, see worklog 2026-12-05 section 4a). The weak point is 1K, where relocation still costs ~0.5 dB.

## 5. Learnable profile, re-run with the fix (profile_fix)

`--profile` (extension beyond the proposal: p2D = exp(−4.5 r^β), β learnable per primitive), same settings
as the Dec 5 grid, kernel with the fix of section 3.

| | chair | ficus | lego |
|---|---|---|---|
| 1K | +0.16 (old +0.04) | +0.28 (+0.05) | +0.45 (+0.15) |
| 2K | +0.32 (+0.22) | +0.58 (+0.41) | +0.32 (−0.17) |
| 4K | +0.12 (+0.13) | −0.44 (−0.51) | +0.90 (+0.82) |
| 8K | +0.13 (−0.03) | +0.06 (+0.18) | +0.09 (+0.01) |

(PSNR difference to baseline; the Dec 5 runs with the NaN bug in brackets.) Mean +0.25 dB, 11/12 better
(old: +0.11, 9/12). No NaN primitive in any of the 12 runs (old: 1–4 in 6 runs). The gain is largest at
small budgets (1K–2K: +0.35 dB, 6/6) and fades at 8K (+0.09). Ficus 4K is worse in both grids (−0.44 /
−0.51), the only consistent loss. Cost: +1 parameter per primitive; mean train 6.7 min, render 44 ms
(baseline 8.2 / 50; same kernels, the times are within the laptop's spread).

Learned β (10th / 50th / 90th percentile over primitives):

| | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| chair | 1.64 / 3.47 / 6.29 | 1.61 / 3.03 / 5.87 | 1.59 / 2.66 / 5.31 | 1.58 / 2.43 / 4.56 |
| ficus | 1.55 / 2.78 / 5.51 | 1.58 / 2.54 / 4.90 | 1.52 / 2.17 / 4.00 | 1.49 / 1.99 / 3.44 |
| lego | 1.52 / 2.94 / 6.63 | 1.52 / 2.76 / 6.14 | 1.53 / 2.62 / 5.86 | 1.56 / 2.51 / 5.35 |

The fewer the primitives, the flatter-topped (more disc-like, β > 2) the typical profile: with a small
budget each primitive has to cover a larger, more uniform patch, and a Gaussian's soft fall-off wastes
footprint. At 8K on Ficus the median is back at the Gaussian (β ≈ 2). A tail of ~10% stays peakier than a
Gaussian (β ≈ 1.5). This matches the project goal: the profile helps most where primitives are scarce.

**Accepted as an extension** (reported separately from the proposal's model).

## 6. Combo + learnable profile (combo_profile)

`--hidden 8 --d_qk 8 --z_bins 16 --relocate_frac 0.02 --relocate_gap 500 --profile`.

| | chair | ficus | lego |
|---|---|---|---|
| 1K | −0.34 (vs combo +0.22) | −0.04 (+0.00) | +0.08 (+1.10) |
| 2K | +0.71 (+0.19) | +0.56 (+0.05) | +0.80 (+0.89) |
| 4K | +0.69 (+0.14) | +0.24 (+0.14) | +1.15 (+0.20) |
| 8K | +0.62 (+0.08) | +0.64 (−0.15) | +0.66 (+0.10) |

(PSNR difference to baseline; difference to combo in brackets.) Mean +0.48 dB vs baseline, 10/12 better;
at 2K–8K +0.67 dB, 9/9. Against combo: +0.25 dB, 11/12, so the two gains add up, and the profile recovers
most of combo's 1K loss (−0.55 → −0.10 dB). 268 parameters per primitive, mean train 3.6 min, render 20 ms
(the same as combo). No NaN primitives in any run.

## 7. Summary of the wave (Dec 5–6, fast protocol)

| variant | vs baseline (mean, wins) | verdict |
|---|---|---|
| h8_k16 (smaller networks) | +0.05 dB, 8/12; 2.7× fewer params, ~2× faster | accepted |
| profile_fix (learnable 2D profile) | +0.25 dB, 11/12 | accepted (extension) |
| reloc (relocation) | +0.09 dB, 9/12; −1.06 dB at 1K | replaced by reloc_gap |
| reloc_gap (relocation, gap after resets) | +0.27 dB, 10/12 | accepted |
| s4 (4 samples per ray) | −0.17 dB, 3/12 | rejected |
| grow (start from budget/4) | −0.50 dB, 1/12 | rejected |
| combo (h8_k16 + reloc_gap) | +0.23 dB, 8/12 | proposal-only candidate |
| **combo_profile** (combo + profile) | **+0.48 dB, 10/12** | **best; candidate with the extension** |

Two candidates go forward: `combo` (the proposal's model: Gaussian p2D) and `combo_profile` (with the
learnable-profile extension). Next: full 7K runs of both against capped 3DGS on this laptop, at several
budgets, to test the project goal (our N primitives vs 3DGS at more).

Note: `output/fast/kerbl/` holds 8 fast-protocol 3DGS runs from an abandoned draft
(`scripts/run_fast_screen.sh`, not committed) with a different shortened schedule (one opacity reset at
1,000); they are not comparable with the grids above and are not used.
