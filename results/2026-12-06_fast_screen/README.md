# Fast-protocol screening of model changes (2026-12-05 / 06)

*Shuorui(Ray) Li.* Lego, Chair, Ficus × 1K, 2K, 4K, 8K primitive budgets, seed 0, 400×400 (`-r 2`), white
background, all 200 test views, 3,000 iterations with the 7K schedule compressed by 3/7
(`scripts/run_fast.sh`), random start with budget-many points, colour head on, CUDA backend, all runs on
the RTX 4070 Laptop GPU. `fast_table.md` is the output of
`python scripts/fast_table.py --base baseline --out results/2026-12-06_fast_screen/fast_table.md`
(per-run PSNR / SSIM / LPIPS, parameters per primitive, train and render time, then PSNR differences to
`baseline`). With one seed, single differences below ~0.7 dB are noise; a change counts only if it wins
on most of the 12 pairs. Details and discussion: `docs/worklog/2026-12-05_Shuorui(Ray)-Li.md` and
`docs/worklog/2026-12-06_Shuorui(Ray)-Li.md`.

| variant | flags (on top of baseline) | vs baseline | verdict |
|---|---|---|---|
| baseline | colour head, H = 16, d_qk = 16, K = 32, 8 samples | – | 731 params / prim |
| h8_k16 | `--hidden 8 --d_qk 8 --z_bins 16` | +0.05 dB, 8/12 | accepted (267 params / prim) |
| profile | `--profile` (Dec 5 runs, before the NaN fix) | +0.11 dB, 9/12 | superseded by profile_fix |
| profile_fix | `--profile`, fixed kernel | +0.25 dB, 11/12 | accepted (extension) |
| reloc | `--relocate_frac 0.02` | +0.09 dB, 9/12 | superseded by reloc_gap |
| reloc_gap | `--relocate_frac 0.02 --relocate_gap 500` | +0.27 dB, 10/12 | accepted |
| s4 | `--samples 4` | −0.17 dB, 3/12 | rejected |
| grow | `--init_prims budget/4` | −0.50 dB, 1/12 | rejected |
| combo | h8_k16 + reloc_gap | +0.23 dB, 8/12 | candidate (proposal's model) |
| combo_profile | combo + `--profile` | +0.48 dB, 10/12 | best (with the extension) |

Train times vary by about ±30% with the laptop's thermal throttling. Two runs have unusable train times
because they shared the GPU with another job (reloc chair 1K: 564 min; reloc ficus 1K: 75 min, likely the same overlap); their quality
metrics are unaffected.

`figures/` (built from the saved renders by `figures/make_figures.py`, no GPU needed): (1) combo_profile at
1K–8K on one test view per scene; (2) the Dec 5 baseline vs combo_profile at 1K–4K, zoomed; (3) the Dec 4
full 7K runs, ours 8K (colour head) vs 3DGS capped at 8K and uncapped, on Lego and Chair (combo_profile has
not been run at 7K yet; no local 3DGS renders of Ficus). Numbers under the images are that view's PSNR.
