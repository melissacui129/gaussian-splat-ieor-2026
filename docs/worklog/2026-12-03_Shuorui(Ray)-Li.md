# Work log — 2026-12-03 / 04

**Author:** Shuorui(Ray) Li
**Scope:** Insomnia (HPC) setup and workflow, baseline-code decision, first GPU kernel for the v2 renderer.
Work was done with Claude Code (AI assistant) under my direction.

## 1. Insomnia set up (branch `ray/hpc-workflow`)
- Verified limits: account `edu`, partition `short`, QoS `free`; 12 h per job; ≤ 2 GPUs at once;
  A6000 / L40 / L40S / H100 selectable with `--gres=gpu:<type>:1`. `edu` group storage is ~97% full.
- Environment rebuilt (`hpc/setup_env.sbatch`): the Nov 28 failure was a missing `nvcc` on GPU nodes; it is
  now installed into the conda env (CUDA 12.1). PyTorch 2.4.1, all 8 Blender scenes downloaded.
  Pillow pinned to 10.4.0 because Kerbl's Blender loader fails on newer Pillow.
- Reusable workflow: `hpc/run.sbatch`, `hpc/kerbl_paper.sbatch`, `hpc/local/hpc.sh`
  (sync/submit/status/log/results), documented in `hpc/README.md`.
- Smoke test: v2 pipeline passed on the cluster (300 iterations, H100).

## 2. Baseline code decision: use the paper-era Kerbl code
- The 3DGS paper's numbers come from `graphdeco-inria/gaussian-splatting@414b553` (Sept 2023). Our repo
  carries the Oct 2024 version.
- **The newer code mis-scores Blender scenes.** Its loader discards the white-composited ground truth and
  reloads the raw image (black background), so a white-background render is scored against black and PSNR
  is ~4 dB. This explains Aditi's 3.7 dB run on Nov 11. Training itself is fine; only scoring is wrong.
- Decision: the benchmark reproduction uses `414b553` (the version Melissa's notebook used). It is cloned
  locally (`../kerbl-paper-414b553`) and on the cluster. Its extensions are built into a separate folder
  (`hpc/build_kerbl_paper.sbatch`, passed), and `hpc/kerbl_paper.sbatch` runs it.
- Its smoke test is queued (cluster busy).
- Scope agreed: **synthetic scenes first** (all 8, paper protocol); real scenes later.

## 3. Fused Triton kernel for v2 (branch `ray/triton-kernels`)
Why: matching the 3DGS training protocol (full image per step, 30K iterations) is infeasible with the
pure-PyTorch renderer. Developed on the laptop with Triton (`triton-windows` 3.1); the same code runs on the
cluster (Triton 3.0).

- **What it does:** fuses the per-(ray, primitive) optical depth (samples, local frame, 2D Gaussian,
  q-network, softmax over depths, interpolation) into one forward and one hand-written backward kernel.
  Math and gradient derivation: `docs/kernels.md`.
- **Correctness:** `tests/test_kernels.py`, all passing. Values and all nine gradients match the PyTorch
  reference to ≤ 4e-6. On the trained Lego model, rendered image within 3.8e-6 and training gradients within
  1.5e-5.
- **Side finding:** the k-network output bias `kb2` has zero gradient (softmax shift invariance), so it is a
  redundant parameter.

### Benchmark (RTX 4070 Laptop, trained Lego model, 7,425 primitives)
| | PyTorch | Triton (fp32) |
|---|---|---|
| Train step, 64×64 patch | 240 ms, 2.5 GB | **104 ms, 0.9 GB** |
| Train step, full 400×400 image | out of memory | 8.0 s, 7.3 GB |
| Train step, full 800×800 image | out of memory | out of memory (8 GB GPU) |
| Render 400×400 | 1.10 s | 0.75 s |
| Render 800×800 | 7.3 s | **2.2 s** |

TF32 mode gives almost no extra speed (6.96 s vs 7.99 s per full-image step).

### Where the time goes now (profile of one full 400×400 training step)
- **Too many candidates:** 43.7 million (pixel, primitive) candidate pairs for 160K pixels (273 per pixel),
  of which 10 million (62 per pixel) actually hit. Primitives are large and overlap heavily (the problem
  found on Nov 28).
- The remaining PyTorch steps dominate: the ray-box test on all candidates (~0.9 s), gathers/copies of
  per-pair data, sorting, compositing and their autograd. The new backward kernel itself takes ~1.3 s.

**Conclusion:** stage 1 roughly halves time and memory per step, but full-image training at paper settings
needs more:
1. **Stage 2: fuse the whole tile pipeline** (candidates → hits → blending) into kernels, as 3DGS does, so
   per-pair data is never written to memory.
2. **Fix the overlap problem** in densification, which multiplies every cost by ~4×.

## Open items
- Kerbl paper-era smoke test (queued), then the 8-scene reproduction.
- Stage 2 kernel and the overlap fix.
- Remove `kb2`.
- Two uncommitted local changes in `hpc/` (array script deleted, Blender warning removed) to confirm.

## 4. Dec 4: screen bounds, 3DGS-aligned recipe, first comparisons
- **Tighter screen bounds** (8 projected box corners instead of a sphere): candidates per pixel 273 → 142 on
  Lego, culled = brute force to 9e-7, 400×400 render 754 → 627 ms.
- **Training recipe aligned with 3DGS** (`docs/training_recipe.md`): threshold densification on a
  screen-space gradient, 3DGS schedule, opacity reset, world-size pruning, opacity LR 0.05, random init.
  The primitive budget is kept.

Lego, 400×400, 7K iterations, budget 8K, all 200 test views (laptop, Triton backend):

| Recipe | PSNR | SSIM | LPIPS | Primitives | Train |
|---|---|---|---|---|---|
| Nov-28 recipe (PyTorch backend) | 20.04 | 0.786 | 0.221 | 7,425 | 23.8 min |
| 3DGS recipe, random init (8K points) | 16.40 | 0.718 | 0.290 | 7,830 | 9.2 min |
| 3DGS recipe, carving init (2K points) | 19.53 | 0.781 | 0.220 | 7,930 | 8.4 min |

- Under a fixed budget the 3DGS growth rules do not help: nearly everything qualifies, the budget fills
  by iteration ~1,700, and random init wastes it. Carving init stays the better choice for our model.
- **The 64-hits-per-ray cap is not the bottleneck:** re-scoring model B with caps 64 / 128 / 256 / 1024 gives
  19.57 / 19.29 / 19.18 / 19.18 dB. Far primitives are occluded anyway.
- Training is 2.6–2.8× faster than Nov 28 (kernel + bounds).

**Next diagnostics:**
1. Undertraining? The same as B at 30K iterations is running on the laptop.
2. **Fair baseline:** Kerbl 3DGS capped at the same 8K budget (`scripts/kerbl_capped.py`, a wrapper that limits
   growth and initial points without editing the paper code). Lego at 400×400, 7K and 30K iterations, queued
   on Insomnia. If capped 3DGS also lands near 20 dB, our model is competitive at equal count; if it reaches
   ~30, our primitive is the limit.

### Undertraining check (laptop)
Same as recipe B but 30K iterations: **22.46 dB** / SSIM 0.842 / LPIPS 0.156 (vs 19.53 dB at 7K), 7,990
primitives, hits per pixel 64 → 37, 36.9 min. v2 is clearly undertrained at 7K with 64×64 patches: each
step sees ~1/39 of an image. This supports full-image training (stage 2 kernel).

Paper-era Kerbl smoke test on Insomnia passed: Lego, 500 iterations, 400×400 → 22.7 dB (newer code: 4.2 dB).

## 5. Dec 4 overnight: stage-2 kernel, full-image training at Melissa's settings
- **Stage-2 fused tile renderer** (`gaussian_renderer/factorized_tiles.py`, Triton forward + backward,
  structured like the 3DGS rasterizer with its blending rules). Tests (`tests/test_tiles.py`) match the
  PyTorch reference to ~1e-5 (test scenes) / ~1e-4 (trained Lego). Laptop speed: full-image training
  step 400×400 8.0 s → 0.81 s; 800×800 OOM → 2.3 s; render 800×800 2.2 s → 0.17 s.
- **Min-scale floor** added: training had collapsed ~18% of primitives into sheets thinner than float32
  can resolve at camera distance (default `--min_scale_rel 2e-4` × extent ≈ 1e-3 on Lego).
- **Full-image training** (`--renderer tiles`), as 3DGS.

**Lego with Melissa's 3DGS hyperparameters** (400×400, 7K iterations, white background, 200 test views,
3DGS densification/opacity-reset schedule over the whole run; `scripts/run_lego_melissa_settings.sh`):

| | Primitives | Params | PSNR | SSIM | LPIPS | Train | Render |
|---|---|---|---|---|---|---|---|
| 3DGS (Melissa, Colab T4) | 219,642 | 12.96M | **34.01** | 0.984 | 0.015 | 2.4 min | 205 FPS |
| **Ours, full-image (stage 2), 8K budget** | 7,997 | 5.46M | **27.11** | 0.932 | 0.075 | 118.6 min | 16 FPS |
| Ours, patch training, 8K, 7K iters (Dec 4) | 7,930 | 5.4M | 19.53 | 0.781 | 0.220 | 8.4 min | — |
| Ours, patch training, 8K, 30K iters (Dec 4) | 7,990 | 5.5M | 22.46 | 0.842 | 0.156 | 36.9 min | — |

- Full-image training gives **+7.6 dB** over patch training at the same budget and iterations: patches
  were the main training handicap.
- Still 6.9 dB below 3DGS, with 27× fewer primitives (2.4× fewer parameters). 3DGS capped at 8K is the
  missing fair comparison.
- **32K run interrupted:** Windows Update rebooted the laptop at 06:30 (build 26200 → 26300), killing the
  run at iteration 3,800 of 7,000 (loss 0.015 vs 0.021 for the 8K run at the end). Log kept in
  `results/2026-12-04_lego_melissa_settings/ours_tiles_32k_incomplete/` (removed once the rerun finished,
  see section 7). Training kept no checkpoints then (added in section 6).

## 6. Dec 4: checkpoint / resume, 32K run restarted
- `train_factorized.py` now saves `<model_path>/checkpoint.pt` every 500 iterations (`--checkpoint_every`):
  model, Adam moments, densification statistics, all random-generator states, iteration, elapsed time.
  `--resume` continues from it (log appended, `train_minutes` includes the time before the interruption);
  a run that already finished (metrics.json, no checkpoint) is skipped; the checkpoint is deleted after
  evaluation. `scripts/run_lego_melissa_settings.sh` passes `--resume`, so rerunning it after a reboot
  continues where it stopped.
- Check: a 60-iteration Lego run (100×100, densification every 10 iterations, opacity reset at 30) killed
  after the iteration-20 checkpoint and resumed reproduces the uninterrupted run: same primitive count
  at every densification step (840, 974, 1527, 1580, 1989), PSNR equal to 1e-5.
- 32K Lego run restarted from scratch with checkpoints (~4 h on the laptop).

## 7. Dec 4: 32K run finished
Same settings as section 5, budget 32K (`results/2026-12-04_lego_melissa_settings/ours_tiles_32k/`):

| Lego 400×400, 7K iters | Primitives | Params | Params/prim | PSNR | SSIM | LPIPS | Train | Render |
|---|---|---|---|---|---|---|---|---|
| 3DGS (Melissa, Colab T4) | 219,642 | 12.96M | 59 | **34.01** | 0.984 | 0.015 | 2.4 min | 205 FPS |
| **Ours, 32K budget** | 31,990 | 21.85M | 683 | **30.59** | 0.961 | 0.039 | 239.9 min | 6.4 FPS |
| Ours, 8K budget | 7,997 | 5.46M | 683 | 27.11 | 0.932 | 0.075 | 118.6 min | 16 FPS |

- 4× the primitives gives +3.5 dB (27.11 → 30.59); the gap to 3DGS shrinks from 6.9 to 3.4 dB with
  6.9× fewer primitives than 3DGS.
- **But at 32K our model has 1.7× more parameters than 3DGS** (21.9M vs 13.0M): each primitive carries
  683 parameters, mostly the q/k attention networks (3DGS: 59). Fewer primitives is the project's target,
  but a fair report must also show parameters/memory; on a per-parameter basis 3DGS is still ahead.
  Shrinking the per-primitive networks (smaller H/D, K, shared k-network) is the obvious lever.
- Laptop cost: 4.0 h training (RTX 4070 Laptop), render 155 ms per 400×400 view.
- Still missing: 3DGS capped at 8K / 32K primitives (the equal-count comparison).

## 8. Dec 4: equal-primitive-count comparison, everything on the laptop
Paper-era 3DGS (414b553) built and run on the laptop (`docs/local_kerbl_build.md`,
`scripts/run_kerbl_local.sh`), same settings as Melissa's baseline. The uncapped run reproduces her
numbers exactly (34.01 / 0.984 / 0.015), so the local build is trustworthy. 3DGS capped at 8K / 32K uses
`scripts/kerbl_capped.py` (same capping rule as ours). Comparison notebook: `testing/compare_lego_local.ipynb`;
results in `results/2026-12-04_lego_melissa_settings/kerbl_{full,8k,32k}/`.

| Lego 400×400, 7K iters, RTX 4070 Laptop | Primitives | Params | PSNR | SSIM | LPIPS | Train | Render |
|---|---|---|---|---|---|---|---|
| 3DGS uncapped | 220,423 | 13.00M | 34.01 | 0.984 | 0.015 | 9.6 min | 2.8 ms (353 FPS) |
| 3DGS capped 32K | 31,999 | 1.89M | **32.31** | 0.973 | 0.028 | 1.8 min | 1.1 ms |
| Ours, 32K | 31,990 | 21.85M | 30.59 | 0.961 | 0.039 | 239.9 min | 155 ms |
| 3DGS capped 8K | 8,000 | 0.47M | **29.22** | 0.944 | 0.065 | 3.2 min | 0.9 ms |
| Ours, 8K | 7,997 | 5.46M | 27.11 | 0.932 | 0.075 | 118.6 min | 63 ms |

**Result: at equal primitive count, 3DGS is still better** (−2.1 dB at 8K, −1.7 dB at 32K), while our
model has 11.6× more parameters and is ~60–140× slower to render. The gap narrows with more primitives.
So far the richer primitive does not pay for itself on Lego.

Possible reasons, to test next (cheapest first):
1. **Initialisation confound:** capped 3DGS starts from budget-many random points (8K / 32K), ours from 2K
   carved points, so 3DGS has its full budget from iteration 1. Run ours with the same init.
2. **Training length:** 7K iterations may suit 59-parameter Gaussians but not our 624 network parameters
   per primitive (attention-net learning rate was never tuned).
3. **The depth profile may not be what limits quality on Lego** (opaque, surface-like geometry where one
   Gaussian per surface patch is enough); scenes with thin or semi-transparent structure (ficus, ship,
   real scenes) may favour a non-Gaussian depth profile more.
4. Smaller networks (fewer parameters, faster) are needed anyway for a fair size comparison.

Timing is noisy on the laptop (3DGS trained at 15–80 it/s; 9.6 min here vs 2.4 min on Melissa's T4), but
the orders of magnitude are not in doubt.

## 9. Dec 4: training made ~6-7× faster (kernel redesign, same math)
Profiling showed the backward pass was 90% of every training step, for two measured reasons: ~700M
atomic adds per step at 32K, and network gradients computed for whole 64-pixel blocks although only
2.6–5.8% of (pixel, primitive) pairs are composited. New backward: the forward stores per-pair alpha, a
cheap back-to-front pass gives dL/dtau per pair, only pairs with a gradient are kept (sorted by
primitive), and one program per primitive computes their gradients. Plus an exact algebraic fold of the
q-network's output layer into the k-grid (one 16×32 product per sample instead of two). Details:
`docs/kernels.md` sections 7–8. Tests unchanged and passing.

| Lego 400×400, training step (RTX 4070 Laptop) | before | after |
|---|---|---|
| 8K model | 631 ms | **108 ms** (5.8×) |
| 32K model | 1,466 ms | **217 ms** (6.8×) |

**Check, full Lego 8K run at Melissa's settings** (`results/2026-12-04_lego_melissa_settings/ours_tiles_8k_fastbwd/`):

| | PSNR | SSIM | LPIPS | Train | Render |
|---|---|---|---|---|---|
| old kernels | 27.11 | 0.932 | 0.075 | 118.6 min | 63 ms |
| **new kernels** | 27.79 | 0.933 | 0.072 | **18.7 min** | 54 ms |

The math is the same, so the +0.68 dB is run-to-run variation (float atomics make every run slightly
different, before and after this change), not an improvement. It also says that differences below ~0.7 dB
between single runs should not be trusted: compare methods over several seeds.

## 10. CUDA port of our renderer (done 2026-12-04)

*Shuorui(Ray) Li.* Goal: time our renderer against 3DGS's CUDA rasterizer on equal terms (both hand-written
CUDA, same laptop). Details, optimisation steps and tables: `docs/kernels.md` section 9.

- New: `gaussian_renderer/cuda/factorized_tiles.cu` (forward, back-to-front dtau, per-primitive gradients,
  colour head), `gaussian_renderer/factorized_tiles_cuda.py`; `train_factorized.py --backend cuda`
  (with `--renderer tiles`); `tests/test_tiles.py` checks both backends (all pass);
  `scripts/bench_tiles.py --backend`.
- The first port was slower than Triton (register spills, one shared-memory load per multiply-add). After
  `float4` loads, an online softmax over the 32 depth bins and a register-tiled reduction: training step
  **57 ms vs 103 ms** (Triton) at 8K / 400 px, 129 vs 203 ms at 32K.
- Lego 8K at Melissa's settings with CUDA: **10.0 min** training (Triton 18.7 min), 27.13 dB (noise level
  of the Triton runs 27.11 / 27.79). Results: `results/2026-12-04_lego_melissa_settings/ours_tiles_8k_cuda/`.

**Equal-terms comparison with 3DGS (Lego, 400 px, 7K iterations, same laptop GPU):**

| | primitives | PSNR | train | render |
|---|---|---|---|---|
| 3DGS capped at 8K | 8,000 | 29.22 | 3.2 min | 0.9 ms |
| ours 8K (CUDA) | 7,997 | 27.13 | 10.0 min | 43.8 ms |
| 3DGS uncapped | 220,423 | 34.01 | 9.6 min | 2.8 ms |

Conclusion: with both in CUDA, ours trains ~3× slower and renders ~50× slower per primitive. The gap
is the model's per-primitive work (8 network samples per pixel–primitive pair vs one Gaussian), not the
implementation. Speed must come from the model side (fewer samples, smaller networks, caching
view-independent logits at render time), which fits the planned network-shrinking experiments.

## 11. Three scenes: equal start and colour head (2026-12-04)

*Shuorui(Ray) Li.* Full table: `results/2026-12-04_three_scenes/README.md`. Our 9 runs ran on the laptop
with the CUDA backend (the Insomnia jobs had not started after hours in the free-tier queue and were
cancelled); 3DGS ran on Insomnia (A6000), Lego numbers match the laptop runs (34.00 / 32.30 / 29.17 vs
34.01 / 32.31 / 29.22).

PSNR at 8K primitives (seed 0):

| | Lego | Chair | Ficus |
|---|---|---|---|
| ours, carved start | 26.71 | 32.77 | 24.52 |
| ours, random start (= capped 3DGS start) | 27.19 | 32.41 | 29.51 |
| ours, random start + colour head | 28.78 | **33.46** | 30.26 |
| 3DGS capped 8K | 29.17 | 33.35 | 30.99 |

Findings:
1. **The colour head is a consistent gain**: +1.59 / +1.05 / +0.75 dB over the same start, with SSIM and
   LPIPS improving on every scene. First model change that is clearly above the run-to-run noise.
2. **The start matters only on Ficus**: carved vs random is noise on Lego and Chair, but the 2K carved
   start loses 5 dB on Ficus (thin branches are poorly covered by space carving). Use the random start.
3. **At equal primitive count we are now about level with 3DGS** (Chair +0.1, Lego −0.4, Ficus −0.7 dB),
   at 12× the parameters and ~50× the render time.

**Against the proposal's target** ("significantly fewer distributions than regular Gaussian splats while
maintaining high quality", `Gaussian_Splats_Problem_3.pdf`): not met yet. Chair at 8K matches 3DGS at
about 8.3K (interpolating its 8K/32K points), i.e. ~1× fewer. A meaningful claim needs, on every scene
and over ≥ 3 seeds: same PSNR/SSIM/LPIPS with ≥ ~2× fewer primitives (read off PSNR-vs-count curves from
a budget sweep of both methods, 1K–32K), with model size and render time reported alongside. The
proposal also asks for distinct learnable parameters per distribution, so shrinking each primitive's
networks is in scope; sharing one network across primitives would need the professor's approval.

Next: budget sweep (3DGS 1K–32K on Insomnia; ours with the colour head at 1K/2K/4K/8K, 3 seeds), then
network shrinking.
