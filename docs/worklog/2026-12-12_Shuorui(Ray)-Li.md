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
(`scripts/run_kerbl_local.sh 3k 6k 16k`, seeds 0 and 1). Started 06:05.

(results pending)
