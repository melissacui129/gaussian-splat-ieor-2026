# Worklog 2026-12-12 — Shuorui (Ray) Li

Continues `2026-12-11_Shuorui(Ray)-Li.md`. Overnight, laptop only (RTX 4070 Laptop GPU, one run at a time).
Starting point: the relocation rule "10% of the budget per densification step, at most ~200 primitives" beats
capped 3DGS at equal primitive count in PSNR 10/12, SSIM 12/12, LPIPS 11/12 (full 7K protocol, 2 seeds), but the
~200 cap was set by hand per budget in the run script. Questions for the night:
1. Can the cap be a flag instead of hand-set fractions, and does a decay rule (relocate a lot early, little late)
   do as well or better?
2. Does the chosen rule still beat 3DGS at budgets it was not tuned on?

## 1. New relocation options (`train_factorized.py`)

- `--relocate_max N`: cap on primitives relocated per densification step. The fraction used is
  `min(relocate_frac, (N + 0.5) / current primitive count)`. `--relocate_frac 0.10 --relocate_max 200` reproduces
  the hand-set rule (10% at 1K / 2K, 5% at 4K, 2.5% at 8K).
- `--relocate_decay {none,linear,cosine}` with `--relocate_frac_end` (default 0): the fraction falls from
  `relocate_frac` to `relocate_frac_end` between `--densify_from` and the last iteration.
- All four values are written to `metrics.json`. Smoke tests (400 iterations, 4K budget) of `--relocate_max 200`
  and `--relocate_decay cosine` held the primitive count at 4,000. Defaults leave earlier runs unchanged.

## 2. Screen: fixed, capped and decaying relocation (fast protocol, seed 0)

`scripts/screen_reloc_decay_2026-12-12.sh`, 03:33–06:04. Fast protocol (3,000 iterations, 7K schedule compressed),
same model flags as the rule. PSNR:

| | 10% (w_reloc10) | 2% (d_c2) | 10% (d_c10) | 10%, cap 200 (d_cap200) | 10% → 0 linear (d_lin10) | 20% → 0 cosine (d_cos20) |
|---|---|---|---|---|---|---|
| Chair 1K | 29.07 | | | (= 10%) | 29.01 | 29.05 |
| Ficus 1K | 25.08 | | | (= 10%) | 25.00 | 24.96 |
| Lego 1K | 24.50 | | | (= 10%) | 24.67 | 24.79 |
| Chair 2K | 30.26 | | | (= 10%) | 30.14 | 30.17 |
| Ficus 2K | 27.88 | | | (= 10%) | 27.86 | 27.69 |
| Lego 2K | 26.28 | | | (= 10%) | 26.37 | 26.24 |
| Chair 4K | | 31.31 | 31.46 | 31.48 | 31.32 | 31.55 |
| Ficus 4K | | 28.58 | 29.04 | 28.77 | 28.65 | 28.49 |
| Lego 4K | | 27.34 | 27.41 | 27.38 | 27.32 | 27.64 |
| Chair 8K | | 32.66 | 32.58 | 32.74 | 32.74 | 32.77 |
| Ficus 8K | | 30.13 | 29.65 | 30.10 | 29.65 | 30.02 |
| Lego 8K | | 28.54 | 28.77 | 28.58 | 28.74 | 28.86 |
| **mean 4K / 8K** | | 29.76 | 29.82 | 29.84 | 29.74 | **29.89** |
| mean 1K / 2K, vs 10% | | | | 0 | −0.00 | −0.03 |

- The fast protocol reproduces the full-protocol finding at Ficus 8K: flat 10% relocation loses ~0.5 dB there
  (29.65 vs 30.13 at 2%), and the cap of 200 removes the loss (30.10).
- Linear decay from 10% behaves like flat 10% at 8K (Ficus 8K 29.65): decaying linearly still moves too many
  primitives late at large budgets.
- Cosine decay from 20% has the best 4K / 8K mean (+0.05 dB over the cap rule) and ties at 1K / 2K (−0.03). All gaps
  between d_cap200 and d_cos20 are within the single-seed noise (±0.4 dB per pair), so **decay ties with the cap**;
  neither is clearly better.
- LPIPS tells the same story (all within ±0.003 of one another at 4K / 8K).

Decision: keep the cap rule (`--relocate_frac 0.10 --relocate_max 200`) as the main model, since it already has
full-protocol, 2-seed results, and test it on held-out budgets (section 3). Cosine-20 is a budget-free alternative
(no count to tune); confirm it at full length at 4K / 8K if time allows (section 4).

## 3. Held-out budgets: 3K, 6K, 16K (full 7K protocol, seeds 0 and 1)

Only Lego / Chair / Ficus are on the laptop, so budgets the rule was not tuned on stand in for a held-out scene.
`scripts/full_heldout_budgets_2026-12-12.sh` with `NAME=code8_xyz4_cap200 RULE="--relocate_frac 0.10
--relocate_max 200"` (relocation 6.7% at 3K, 3.3% at 6K, 1.25% at 16K), against capped 3DGS
(`scripts/run_kerbl_local.sh 3k 6k 16k`, seeds 0 and 1). 06:05–10:01, all 36 runs finished, none failed.
2-seed means; in brackets ours − 3DGS per seed.

| | 3DGS capped PSNR | ours PSNR | ours − 3DGS (s0 / s1) | SSIM 3DGS / ours | LPIPS 3DGS / ours | ours train min |
|---|---|---|---|---|---|---|
| Lego 3K | 26.73 | **27.78** | +1.05 (+1.25 / +0.86) | 0.9092 / 0.9199 | 0.1102 / 0.0921 | 5.3 |
| Chair 3K | 31.36 | **31.41** | +0.04 (−0.02 / +0.11) | 0.9609 / 0.9620 | 0.0531 / 0.0455 | 5.7 |
| Ficus 3K | 28.31 | **29.50** | +1.19 (+0.88 / +1.51) | 0.9664 / 0.9710 | 0.0374 / 0.0301 | 5.0 |
| Lego 6K | 28.46 | **29.03** | +0.57 (+0.53 / +0.60) | 0.9341 / 0.9395 | 0.0780 / 0.0684 | 6.6 |
| Chair 6K | 32.97 | 32.90 | −0.07 (+0.03 / −0.18) | 0.9725 / 0.9727 | 0.0375 / 0.0340 | 6.7 |
| Ficus 6K | 30.69 | **31.08** | +0.39 (−0.04 / +0.82) | 0.9779 / 0.9782 | 0.0218 / 0.0215 | 7.4 |
| Lego 16K | 30.98 | 30.79 | −0.19 (−0.22 / −0.17) | 0.9616 / 0.9601 | 0.0422 / 0.0417 | 11.1 |
| Chair 16K | 34.84 | **34.91** | +0.07 (+0.06 / +0.09) | 0.9832 / 0.9834 | 0.0225 / 0.0207 | 11.2 |
| Ficus 16K | 31.25 | **32.10** | +0.85 (+0.71 / +1.00) | 0.9816 / 0.9824 | 0.0169 / 0.0170 | 10.3 |

- **On budgets the rule was not tuned on, ours beats capped 3DGS in PSNR 7/9, SSIM 8/9, LPIPS 8/9; mean +0.43 dB**
  (tuned budgets: 10/12, 12/12, 11/12, +0.57 dB). The rule carries over, slightly weaker.
- Losses: Lego 16K (−0.19 dB, both seeds, and SSIM), Chair 6K (−0.07, a tie), LPIPS at Ficus 16K (0.0170 vs
  0.0169, a tie). Lego 16K is the first budget where Lego loses: the advantage on Lego shrinks steadily with budget
  (+1.1 at 2K → +0.3 at 8K → −0.2 at 16K). Ficus keeps a large lead at every budget from 2K; Chair is level from 3K.
- 3DGS trains in ~1.2 min at every budget here (16K: 71 s); ours takes 5–11 min.

### Primitives needed to match 3DGS

The project goal is "significantly fewer distributions at the same quality". All 7 budgets (1, 2, 3, 4, 6, 8, 16K)
now have 2-seed runs of both methods, so for each 3DGS budget I interpolate (log-linear in budget, 2-seed means)
the budget at which ours reaches the same PSNR / LPIPS (scratch script `match.py`, not committed):

| 3DGS budget | Lego PSNR / LPIPS | Chair PSNR / LPIPS | Ficus PSNR / LPIPS |
|---|---|---|---|
| 2K | 0.63× / 0.55× | 0.76× / 0.58× | 0.84× / 0.69× |
| 3K | 0.61× / 0.61× | 0.95× / 0.63× | 0.74× / 0.72× |
| 4K | 0.66× / 0.66× | 1.00× / 0.70× | 0.77× / 0.77× |
| 6K | 0.73× / 0.73× | 1.03× / 0.80× | 0.66× / 0.96× |
| 8K | 0.84× / 0.81× | 0.96× / 0.82× | 0.61× / 1.05× |
| 16K | >1× / 0.98× | 0.96× / 0.86× | 0.46× / >1× |

(At 1K ours is above 3DGS on Lego and Chair, so the ratio is <1× but cannot be interpolated; Ficus 1K needs 1.05×.)

- At 2K–6K ours reaches 3DGS quality with **25–40% fewer primitives on Lego and Ficus**, and with 20–40% fewer by
  LPIPS on Chair (PSNR on Chair: about the same count from 3K up).
- The saving shrinks with budget on Lego (none left at 16K) and Chair; Ficus PSNR is the exception (0.46× at 16K).
- In stored numbers per primitive ours is 69 vs 59 (+17%), so in bytes the saving is smaller (e.g. 0.63× primitives
  ≈ 0.74× numbers).

## 4. Cosine decay from 20%, full 7K protocol at 4K / 8K (seeds 0 and 1)

`scripts/full_queue_cos20_2026-12-12.sh` (`--relocate_frac 0.20 --relocate_decay cosine`, no count cap),
10:01–11:28, `output/full/code8_xyz4_cos20`. 2-seed means; cap = the ~200 rule (`output/full/code8_xyz4_rcount`).

| | 3DGS | cap rule | **cosine-20** | cos − cap (s0 / s1) | cos − 3DGS | SSIM 3DGS / cap / cos | LPIPS 3DGS / cap / cos |
|---|---|---|---|---|---|---|---|
| Lego 4K | 27.52 | 28.31 | **28.49** | +0.18 (+0.22 / +0.13) | +0.97 | 0.9197 / 0.9289 / 0.9291 | 0.0968 / 0.0808 / 0.0806 |
| Chair 4K | 32.00 | 31.99 | **32.43** | +0.44 (+0.42 / +0.46) | +0.43 | 0.9660 / 0.9666 / 0.9681 | 0.0466 / 0.0404 / 0.0389 |
| Ficus 4K | 29.60 | 30.74 | 30.50 | −0.24 (−0.42 / −0.06) | +0.90 | 0.9727 / 0.9758 / 0.9754 | 0.0296 / 0.0243 / 0.0252 |
| Lego 8K | 29.22 | 29.49 | **29.80** | +0.31 (+0.38 / +0.24) | +0.58 | 0.9436 / 0.9464 / 0.9474 | 0.0657 / 0.0585 / 0.0582 |
| Chair 8K | 33.57 | 33.69 | **33.82** | +0.13 (+0.20 / +0.06) | +0.25 | 0.9762 / 0.9774 / 0.9769 | 0.0324 / 0.0288 / 0.0291 |
| Ficus 8K | 30.91 | 31.33 | **31.55** | +0.22 (+0.15 / +0.28) | +0.63 | 0.9794 / 0.9796 / 0.9799 | 0.0199 / 0.0201 / 0.0207 |

- At full length cosine-20 is ahead of the cap rule: **+0.17 dB mean, 5/6 pairs, and 10/12 individual seeds**; the
  fast screen (+0.05) understated it. It turns the Chair 4K tie with 3DGS into +0.43 dB.
- vs 3DGS at 4K / 8K: PSNR 6/6, SSIM 6/6, LPIPS 5/6 (Ficus 8K 0.0207 vs 0.0199), mean +0.63 dB.
- Training was ~1 min shorter per run than the cap runs (5.5–8.1 vs 5.9–9.2 min; different nights, same laptop):
  relocating little late in training means fewer re-initialised primitives to settle.
- It has no per-budget count to tune, which makes it easier to justify than the ~200 cap. But it was picked from a
  screen on these same budgets, so it still needs the held-out budgets (3K / 6K / 16K) and the 1K / 2K budgets at
  full length: run 11:29–15:20 (section 5).

## 5. Cosine-20 at all budgets: held-out 3K / 6K / 16K and 1K / 2K (full 7K protocol, seeds 0 and 1)

Same script with `BUDGETS="3000 6000 16000"` then `BUDGETS="1000 2000"` (logs `output/full_cos20_heldout_1212.log`,
`output/full_cos20_small_1212.log`). All 30 runs finished, none failed; with section 4, cosine-20 now has 42 runs
(3 scenes × 7 budgets × 2 seeds). 2-seed means; cap = the ~200 rule (1K / 2K: `code8_xyz4_r10`; 3K / 6K / 16K:
`code8_xyz4_cap200`).

| | 3DGS | cap rule | **cosine-20** | cos − cap (s0 / s1) | cos − 3DGS (s0 / s1) | SSIM 3DGS / cos | LPIPS 3DGS / cap / cos | cos train min |
|---|---|---|---|---|---|---|---|---|
| Lego 1K | 24.49 | 25.32 | **25.32** | +0.01 (+0.01 / +0.00) | +0.83 | 0.8632 / 0.8793 | 0.1613 / 0.1330 / 0.1324 | 4.7 |
| Chair 1K | 28.32 | 29.28 | **29.65** | +0.38 (+0.55 / +0.20) | +1.33 | 0.9331 / 0.9439 | 0.0889 / 0.0679 / 0.0668 | 4.6 |
| Ficus 1K | 25.34 | 25.15 | **25.57** | +0.43 (+0.11 / +0.74) | +0.23 | 0.9364 / 0.9416 | 0.0733 / 0.0578 / 0.0585 | 4.8 |
| Lego 2K | 25.85 | 26.94 | **27.04** | +0.10 (+0.06 / +0.13) | +1.19 | 0.8932 / 0.9068 | 0.1295 / 0.1067 / 0.1058 | 5.5 |
| Chair 2K | 30.33 | 31.02 | **31.12** | +0.10 (+0.05 / +0.15) | +0.79 | 0.9517 / 0.9577 | 0.0646 / 0.0519 / 0.0508 | 5.3 |
| Ficus 2K | 27.19 | 27.89 | **28.05** | +0.17 (+0.12 / +0.21) | +0.86 | 0.9569 / 0.9626 | 0.0492 / 0.0392 / 0.0390 | 5.7 |
| Lego 3K | 26.73 | 27.78 | **27.76** | −0.02 | +1.03 (+1.30 / +0.77) | 0.9092 / 0.9190 | 0.1102 / 0.0921 / 0.0934 | 5.8 |
| Chair 3K | 31.36 | 31.41 | **31.98** | +0.57 | +0.61 (+0.69 / +0.53) | 0.9609 / 0.9644 | 0.0531 / 0.0455 / 0.0437 | 5.9 |
| Ficus 3K | 28.31 | 29.50 | **29.74** | +0.24 | +1.43 (+1.81 / +1.06) | 0.9664 / 0.9721 | 0.0374 / 0.0301 / 0.0293 | 5.3 |
| Lego 6K | 28.46 | 29.03 | **29.32** | +0.29 | +0.86 (+0.86 / +0.86) | 0.9341 / 0.9409 | 0.0780 / 0.0684 / 0.0663 | 7.0 |
| Chair 6K | 32.97 | 32.90 | **33.11** | +0.21 | +0.14 (+0.58 / −0.30) | 0.9725 / 0.9728 | 0.0375 / 0.0340 / 0.0340 | 7.4 |
| Ficus 6K | 30.69 | 31.08 | **31.16** | +0.08 | +0.46 (+0.01 / +0.92) | 0.9779 / 0.9780 | 0.0218 / 0.0215 / 0.0228 | 7.1 |
| Lego 16K | 30.98 | 30.79 | **31.19** | +0.40 | +0.21 (+0.09 / +0.32) | 0.9616 / 0.9622 | 0.0422 / 0.0417 / 0.0398 | 13.9 |
| Chair 16K | 34.84 | 34.91 | **35.14** | +0.23 | +0.31 (+0.41 / +0.20) | 0.9832 / 0.9835 | 0.0225 / 0.0207 / 0.0205 | 13.0 |
| Ficus 16K | 31.25 | 32.10 | **32.25** | +0.15 | +1.01 (+0.85 / +1.16) | 0.9816 / 0.9823 | 0.0169 / 0.0170 / 0.0176 | 10.8 |

Over all 21 (scene, budget) pairs, cosine-20 vs capped 3DGS at equal primitive count:
- **PSNR 21/21, SSIM 21/21, LPIPS 18/21; mean +0.72 dB, smallest +0.14 dB (Chair 6K).** Per seed, PSNR 39/42.
  The three LPIPS losses are all Ficus at 6K–16K (0.0228 vs 0.0218, 0.0207 vs 0.0199, 0.0176 vs 0.0169).
- On the held-out budgets 3K / 6K / 16K: PSNR 9/9, SSIM 9/9, LPIPS 7/9, mean +0.67 dB (cap rule there: 7/9, 8/9,
  8/9, +0.43 dB).
- vs the cap rule: +0.21 dB mean, ahead in 19/21 pairs (behind at Ficus 4K −0.24 and Lego 3K −0.02). Every pair where
  the cap rule lost to 3DGS is now a win: Lego 16K −0.19 → +0.21, Ficus 1K −0.20 → +0.23, Chair 6K −0.07 → +0.14.
- **Cosine-20 replaces the cap rule as the main model.** It has no per-budget count to tune; its only settings
  (start fraction 20%, cosine shape) were picked from the 4K / 8K fast screen, and it holds on the five budgets not
  used to pick it.
- Training at 16K is slower than for the cap rule (13–14 min vs ~11 min): more primitives are moved early on.

### Primitives needed to match 3DGS, cosine-20

Same interpolation as section 3 (scratch `match_cos.py`), ours = cosine-20 at all 7 budgets:

| 3DGS budget | Lego PSNR / LPIPS | Chair PSNR / LPIPS | Ficus PSNR / LPIPS |
|---|---|---|---|
| 1K | <1× / <1× | <1× / <1× | <1× / <1× |
| 2K | 0.62× / 0.54× | 0.69× / 0.55× | 0.79× / 0.69× |
| 3K | 0.59× / 0.59× | 0.75× / 0.60× | 0.71× / 0.71× |
| 4K | 0.65× / 0.67× | 0.76× / 0.64× | 0.72× / 0.74× |
| 6K | 0.66× / 0.72× | 0.92× / 0.75× | 0.75× / 1.14× |
| 8K | 0.71× / 0.77× | 0.90× / 0.82× | 0.64× / 1.19× |
| 16K | 0.90× / 0.91× | 0.85× / 0.86× | 0.40× / >1× |

- **At 2K–4K ours matches 3DGS quality with 21–46% fewer primitives on all three scenes** (PSNR and LPIPS alike).
  From 6K up the saving by PSNR is 8–36% (Ficus 16K: 60%, 0.40×), while Ficus LPIPS from 6K up is the
  one case where ours needs more primitives than 3DGS.
- Chair now saves primitives too (it needed ~1× under the cap rule from 3K up).
- Bytes: ours stores 69 numbers per primitive vs 59 (+17%), so e.g. 0.65× primitives ≈ 0.76× stored numbers.

## 6. Render speed of the final model (all budgets, same laptop, back to back)

Ours: `scripts/bench_render.py --prep cuda --glob "output/full/code8_xyz4_cos20/*_s0"` (warm-up + 2 timed passes
over the 200 test views, median ms per frame; `output/bench_render_cos20_1212_cuda.json`), finished 18:36.
3DGS: `scripts/kerbl_stats.py` re-run on the 3K / 6K / 16K seed-0 models right after (18:36–18:40; saved as
`stats_20261212b.json`, the training-time `stats.json` left in place); 1K / 2K / 4K / 8K from the Dec 12 morning
re-measurement (`stats_20261212.json`).

| ms per frame (Lego / Chair / Ficus) | 1K | 2K | 3K | 4K | 6K | 8K | 16K |
|---|---|---|---|---|---|---|---|
| 3DGS capped | 0.70 / 0.74 / 0.59 | 0.87 / 0.76 / 0.77 | 0.85 / 0.67 / 0.67 | 0.84 / 0.72 / 0.80 | 0.88 / 0.83 / 0.72 | 0.79 / 0.85 / 0.70 | 1.23 / 0.99 / 0.80 |
| ours, final | 3.10 / 3.13 / 2.90 | 4.09 / 4.10 / 3.94 | 5.11 / 5.07 / 5.00 | 5.63 / 5.90 / 6.17 | 7.21 / 7.70 / 8.51 | 7.91 / 8.26 / 9.99 | 12.26 / 13.79 / 16.75 |
| ours / 3DGS | 4.2–4.9× | 4.7–5.4× | 6.0–7.6× | 6.7–8.2× | 8.2–11.9× | 9.7–14.3× | 10–21× |

- The final model renders at the same speed as the cap-rule models (Dec 11: 2.7–3.4 ms at 1K, 8.9–10.2 at 8K): the
  relocation rule changes where primitives sit, not the per-frame work. Preparation (tile setup) is 1.1–1.9 ms of it.
- Ours stays 4–21× slower than 3DGS and the gap widens with the primitive count (per-sample network evaluation grows
  with the candidates per pixel). Still 60–340 frames per second at 400×400.

## 7. Figures for the PR (`results/2026-12-12_final/`)

- `psnr_lpips_vs_3dgs.png` (`scripts/plot_final_vs_3dgs.py`): PSNR and LPIPS vs primitive count per scene,
  1K–16K, 2-seed means with seed range; 3DGS capped, ours on Dec 7 (code8 + position lr ×4) and ours final.
- `views_{1k,2k,16k}_seed0.png` (`scripts/montage_vs_3dgs.py --variant code8_xyz4_cos20`): ground truth | 3DGS |
  ours on the test view with the median PSNR difference among our saved renders (not picked by hand). At 1K ours
  is visibly sharper on Lego (studs, tracks) and Chair (fabric pattern).

## 8. Sensitivity to the cosine start fraction (fast protocol, seed 0)

`scripts/screen_cos_frac_2026-12-12.sh`, 18:41–20:09: start fraction 10%, 30%, 40% (cosine decay to 0) at 1K / 4K /
8K, next to the existing 20% runs (`output/fast/d_cos20`). One retry (d_cos40, 19:58; cause not recorded, stderr
empty); all 9 runs of each variant finished. PSNR:

| | 10% | **20%** | 30% | 40% | cap rule (10%, ≤200) |
|---|---|---|---|---|---|
| Lego 1K | 24.46 | 24.79 | 24.59 | 24.77 | 24.50 |
| Chair 1K | 28.89 | 29.05 | 29.04 | 29.00 | 29.07 |
| Ficus 1K | 25.19 | 24.96 | 25.20 | 24.87 | 25.08 |
| Lego 4K | 27.47 | 27.64 | 27.62 | 27.55 | 27.38 |
| Chair 4K | 31.51 | 31.55 | 31.60 | 31.52 | 31.48 |
| Ficus 4K | 28.88 | 28.49 | 28.63 | 28.65 | 28.77 |
| Lego 8K | 28.76 | 28.86 | 28.80 | 28.90 | 28.58 |
| Chair 8K | 32.74 | 32.77 | 32.72 | 32.65 | 32.74 |
| Ficus 8K | 29.74 | 30.02 | 29.70 | 30.06 | 30.10 |
| **mean** | 28.62 | **28.68** | 28.65 | 28.67 | 28.63 |
| vs 20% (pairs won) | −0.06 (2/9) | | −0.03 (3/9) | −0.02 (3/9) | −0.05 (4/9) |
| mean LPIPS | 0.0669 | 0.0668 | 0.0665 | 0.0669 | 0.0669 |
| mean train min | 2.70 | 2.85 | 2.69 | 2.62 | 2.99 |

- **The rule is flat in its start fraction:** 10% to 40% are all within 0.06 dB of 20% on the mean (single-pair
  noise ±0.4 dB) and LPIPS is the same to 0.0004. 20% has the best mean, but no fraction is clearly better or
  worse. The gain comes from the cosine shape (relocate a lot early, almost nothing late), not from a tuned
  fraction; 20% stays the default.
- The fast protocol does not separate the cosine and cap rules (−0.05 here) although the full 7K protocol does
  (+0.21 dB, 19/21 pairs, 2 seeds), possibly because the compressed 3,000-iteration schedule shortens the late phase
  in which the two rules differ (not tested). At 1K the cap rule column is the flat-10% run (`w_reloc10`), which is
  the same rule there. Fast screens remain useful to reject changes, less so to rank close ones.
- Cosine runs train a little faster than the cap rule (2.6–2.9 vs 3.0 min here).

### Caveats (unchanged)

- Three scenes only (Lego, Chair, Ficus); the model was developed on them. A held-out scene needs a download.
- Speed: ours trains 4–12× slower (4.6–13.9 min vs ~1.2 min) and renders 4–21× slower (section 6). The advantage
  is quality per primitive, not speed.
