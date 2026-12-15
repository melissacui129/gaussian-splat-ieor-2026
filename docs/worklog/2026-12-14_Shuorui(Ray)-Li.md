# Worklog 2026-12-14 — Shuorui (Ray) Li

## Goal
Freeze the model and test it on all 8 NeRF-Synthetic scenes (the 3DGS paper's synthetic set) against capped 3DGS,
on the laptop, between 08:30 and 15:00.

## Setup
- Frozen model: `main` @ 61224ca (PR #5 + PR #6), run from a worktree of `main` (only the README differs, PR #7).
  `tests/test_tiles.py` passes on it (max pixel diff 2.2e-05).
- Downloaded the 5 missing scenes (drums, hotdog, materials, mic, ship; 613 MiB) from the same Hugging Face mirror and
  revision as the Colab baseline and `hpc/setup_env.sbatch` (`rishitdagli/nerf-gs-datasets` @ ba2938e).
- Budgets 1K, 2K, 4K, 8K, 16K, seed 0, ours and capped 3DGS (same protocol as `results/2026-12-12_final`).

## What happened
- 08:32 queue v1 (`scripts/full_queue_8scenes_2026-12-14.sh`): scene by scene, 3DGS then ours.
- Capped 3DGS takes ~4.5 min per run with rendering and metrics (training alone 65–95 s), and the new scenes train
  20–40% slower than Lego for ours. At 10:41, after Drums and Hotdog 1K–8K, I stopped v1 between runs and started
  v2 (`scripts/full_queue_8scenes_v2_2026-12-14.sh`): 1K–8K for the remaining scenes first, then 16K pairs.
- Three 3DGS post-processing crashes without a traceback (Hotdog 1K metrics, Materials 4K stats, Mic 1K metrics);
  re-ran the step on the same renders, all succeeded.
- 14:23: v2's deadline check skipped Mic 16K (estimate too cautious); stopped v2 before its useless Ship 3DGS 16K and
  ran Mic 16K by hand, finished 14:45.
- Not run: Ship 16K, seed 1 for the new scenes.

## Results (details: `results/2026-12-14_8scenes/README.md`)
- 39 pairs over 8 scenes: ahead on PSNR in 35, mean +1.09 dB, median +0.77.
- 5 held-out scenes: 21/24 ahead, mean +1.37 dB (+0.95 without the Mic 1K outlier, where capped 3DGS loses the cable).
- Advantage shrinks with budget: +2.39 (1K), +1.46 (2K), +0.80 (4K), +0.44 (8K), +0.28 dB (16K).
- Behind: Ficus 1K −0.21, Mic 8K −0.09, Drums 16K −0.04, Mic 16K −0.01.

## From 2026-12-13 (not logged then)
- Equal memory: answered from existing runs instead of new ones. At equal quality ours needs a median of 14% fewer
  stored parameters than capped 3DGS (17/21 pairs on PSNR and on LPIPS, Lego/Chair/Ficus). The equal-memory 3DGS
  run was stopped after one run (Lego at 1,185 Gaussians: 24.67 dB, interpolation said 24.82).
