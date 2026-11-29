# Work log — 2026-11-28

**Author:** Shuorui(Ray) Li
**Scope:** project review, Insomnia (HPC) setup, v2 of the factorized model (all known fixes), first laptop test.
Work was done with Claude Code (AI assistant) under my direction; I reviewed the decisions recorded here.
**Results files:** metrics, per-view scores, training logs and sample renders for every run below are in
`results/2026-11-28_v2/`. A summary is also in the tracker doc, subtab "Ray's update Nov.28".

---

## 1. Where the project stood (review)

### Baseline (Melissa, `testing/Project_3_Baseline_11_22_ipynb.ipynb`)
The official Kerbl code at the paper-era commit `414b553`, unmodified, on a Colab T4: 7K iterations,
400×400 (`-r 2`), white background, all 100 train / 200 test views, repo metrics.

| Scene | PSNR | SSIM | LPIPS | Gaussians | FPS | Train | Paper PSNR (30K, 800×800) |
|---|---|---|---|---|---|---|---|
| Lego | 34.01 | 0.984 | 0.015 | 219,642 | 205 | 2.4 min | 35.78 |
| Chair | 36.27 | 0.989 | 0.012 | 137,515 | 264 | 2.1 min | 35.83 |
| Ficus | 31.65 | 0.984 | 0.014 | 151,771 | 255 | 2.1 min | 34.87 |

A credible, fast reproduction on 3 of the 8 synthetic scenes. Not yet a like-for-like check of the paper's
Table 2 (fewer iterations, half resolution), and no real-world scenes yet.

Every upstream file in our repo is byte-identical to `graphdeco-inria/gaussian-splatting@54c035f`;
the team has only added files.

### v1 factorized model (Aditi: `scene/factorized_gaussian.py`, `scene/attention.py`, `gaussian_renderer/factorized_render.py`)
- The code implements the tracker's Workstream B equations (1)–(8) exactly.
- **Tracker fix needed:** eq. (9) (Performer) normalises over the ray samples j = 1..M; the code normalises
  over the fixed depth grid, as in eq. (5). The code is right; the doc should change. Also "(4)" → "(5)",
  and ω/α are both used for the opacity.
- Results so far: `all_scenes_comparison.csv` gives 512 primitives at 16.2 dB vs 34.8 dB, 0.028 FPS. That was
  scored on only 4 test views, and its notebook (`Project_3_Quick_Run__results_L4.ipynb`) is empty in the repo.
  The single-image experiments (24.1 dB with 1,000 primitives) train and score on the same image.

### Problems identified
**Fundamental**
1. **Renderer is NeRF-style ray marching.** Every pixel × 64 samples × *all* primitives makes it ~15,000×
   slower than 3DGS. The proposal asks for Gaussian-splat-style rendering and efficiency.
2. **Primitives are tied to the world x–y plane** with one shared z-range [-1.5, 1.5]. They have no
   per-primitive 3D position or orientation and no bounded support (which blocks culling), and only
   Blender scenes work.
3. **Evaluation protocol:** single-view train/test, and the held-out result is not reproducible.

**Minor:** no view-dependent colour, L1-only loss, random init, no pruning, Adam state reset at every
densification, hard-coded near/far, training only in notebooks, Performer gives no saving at K = 64.

---

## 2. v2: all fixes (new files; v1 files untouched)

| File | Purpose |
|---|---|
| `scene/factorized_local.py` | Local-frame factorized primitive, attention (exact / Performer), densify / prune, optimizer handling |
| `gaussian_renderer/factorized_splat.py` | Splat-style renderer: tile binning, culling, depth sort, alpha compositing (pure PyTorch) |
| `train_factorized.py` | Training + held-out evaluation, same protocol as the baseline notebook |
| `factorized_compat.py` | Lets the v2 code import without Kerbl's compiled CUDA extensions (e.g. on Windows) |
| `testing/toy_v2_lego.ipynb` | Laptop toy test: unit checks + two short training runs |
| `hpc/setup_env.sbatch` | Insomnia environment setup (see §3) |

### Model
Each primitive has a centre μ, a rotation (quaternion) and log-scales (s_u, s_v, s_w). In local coordinates
(u, v, w) = Rᵀ(x − μ):

σ_i(x) = ρ_i · p2D(u, v) · pz(w | u, v),  pz ∝ exp(q_i(u, v)ᵀ k_i(w))

- **Normalisation:** pz is normalised over K = 32 depths spanning the primitive's own extent |w| ≤ 3s_w,
  so it stays view-independent as before.
- **Bounded support:** each primitive lives in the box |u|, |v|, |w| ≤ 3s, which makes culling possible.
- **Opacity:** ρ_i = −log(1 − o_i), so o_i is the opacity at the centre, the same meaning as in 3DGS.
- **Initialisation:** a fixed Gaussian prior on the depth logits (equivalent to one extra q/k coordinate) makes a
  new primitive an ordinary 3D Gaussian. The attention then learns to bend or layer it, which is the case for
  "fewer, more expressive primitives".
- **Performer:** the normaliser Σ_j φ(k_j) is precomputed once per primitive, so each sample costs O(r)
  instead of O(K·d_QK).
- **Size:** parameters per primitive = 59 (the 3DGS-equivalent part) + 624 (q and k networks) = 683.

### Renderer
The 3DGS pipeline structure, step by step:
1. Bound each primitive with a sphere and project it to a screen rectangle.
2. Bin primitives into 16×16 tiles.
3. For each pixel, run an exact ray–box test only against its tile's primitives.
4. Sort by centre depth.
5. Compute each primitive's opacity from 8 stratified samples inside its box.
6. Composite front to back.

A brute-force mode (`cull=False`) tests every primitive against every ray and must give the same image.
The renderer is pure PyTorch; a CUDA/Triton kernel is the follow-up needed for real-time speed.

### Training / evaluation
- **Protocol:** all train views; all held-out test views scored. Ground truth is composited on white at full
  resolution, then resized. Renders are quantised to 8 bit, then scored with the repo's PSNR / SSIM /
  LPIPS(VGG).
- **Colour:** spherical harmonics, degree 0 → 3.
- **Loss:** 0.8·L1 + 0.2·(1 − SSIM) on random 64×64 patches.
- **Initialisation:** space carving from the Blender alpha masks (SfM points for COLMAP scenes).
- **Densification:** clone/split with children copying their parent's attention networks, plus pruning, all
  within a **primitive budget** `--max_prims`. Adam moments are kept across densification. Optional opacity
  reset; 3DGS learning-rate schedule.
- **Reported metrics:** quality, primitives, parameters, MB, training time, peak memory, render ms / FPS,
  candidate and hit primitives per pixel, and the culling check.

### Bugs found and fixed while testing
- Upstream `readCamerasFromTransforms` crashes on Pillow ≥ 10 (`np.byte` images) and joins the dataset path
  twice. `train_factorized.py` reads Blender cameras itself, with the same conventions.
- Renderer precision: the compositing prefix sum over ~10⁵ hits lost ~1e-3 in float32 and depended on an
  unstable sort. Now it is float64 with a stable sort, and culled vs brute force agree to ~1e-6.

---

## 3. Insomnia (Columbia HPC)
- Slurm account `edu`; GPU jobs must use partition `short` (max 12 h, preemptible). Available GPUs: A6000
  (48 GB), L40/L40S, H100. Compute nodes have internet access.
- Work under `/insomnia001/depts/edu/users/<UNI>/`. This is group storage with **no backups**.
- `hpc/setup_env.sbatch` builds a conda env with PyTorch 2.4.1 / cu121, compiles simple-knn,
  diff-gaussian-rasterization and fused-ssim for A6000/L40/H100, and downloads the 8 Blender scenes from the
  same mirror and revision as the baseline notebook.
- **First attempt failed:** `nvcc` is missing on the GPU node even after `module load cuda`.
  Fix: install `cuda-nvcc` into the conda env, then resubmit. **Not done yet.**

---

## 4. Laptop toy test (RTX 4070 Laptop, 8 GB)
See `testing/toy_v2_lego.ipynb` (saved with outputs).

**Unit checks (fresh model):** pz sums to 1 (1.2e-7). A new primitive equals a 3D Gaussian (3.7% spread,
from interpolating the depth grid). Centre opacity equals o (8e-5). Culled = brute force (1e-6).
Performer vs exact pz: ~50% median error at r = 32. This is not a bug: the error falls with more features
(0.45 → 0.11 from r = 32 to 8192) and with smaller key norms (0.47 / 0.10 / 0.03 at ‖k‖ ≈ 2.5 / 0.75 / 0.25).

**Training:** Lego at 200×200, 3,000 iterations, 1,000 → at most 4,000 primitives, 20 held-out test views.

| | Exact | Performer |
|---|---|---|
| PSNR / SSIM / LPIPS | 21.72 / 0.826 / 0.201 | 21.73 / 0.831 / 0.190 |
| Primitives / params | 1,704 / 1.16M | 1,703 / 1.16M |
| Train time | 8.9 min | 23.1 min |
| Peak train memory | 2.3 GB | 4.6 GB |
| Render (200×200) | 473 ms (2.1 FPS) | 626 ms (1.6 FPS) |
| Hits per pixel / truncated | 33.8 / 43% | 40.4 / 47% |
| Culled vs brute force | 5e-7 | 8e-7 |

**Takeaways**
- The pipeline works end to end and generalises to held-out views. Renders are blurry but the geometry and
  colours are right; this is expected for a short, low-resolution toy.
- **v1 → v2 speed:** ~222 µs/pixel (v1, 512 primitives) vs ~12 µs/pixel (v2, 1,704 primitives), about 19× faster
  per pixel with 3.3× more primitives. The quality gain (14.1 → 21.7 dB on Lego) is real in direction but not
  like-for-like (different resolution, primitive count and number of test views).
- **Performer:** same quality as exact attention, but 2.6× slower training and 2× the memory. With
  K = 32 depths and r = 32 features there is nothing to save, and the PyTorch version gathers a K×r table per
  primitive–pixel pair. Linear attention would only pay off with K ≫ r or a fused kernel.
- **Next tuning target:** 43–47% of ray–primitive hits exceed `max_hits = 64` and are dropped. Primitives
  overlap heavily, which likely contributes to the blur. Try smaller initial scales or more hits.

### 4b. Baseline settings, growing primitives (laptop)
Settings follow Melissa's Kerbl baseline: 400×400 (`-r 2`), white background, 7,000 iterations, all 100 train
views, all 200 test views scored. Primitives grow by densification from 2,000 to a budget of 8,000, with exact
attention. Commands are in `scripts/run_v2_three_scenes.sh`. **Ficus was skipped** (laptop needed for other work)
and can run later on Insomnia.

| | v1 (CSV, 512 prims) | **v2** | Kerbl 3DGS (Colab T4) |
|---|---|---|---|
| **Lego** PSNR, first 4 test views | 14.14 | **19.77** | — |
| Lego PSNR / SSIM / LPIPS, all 200 views | — | **20.04 / 0.786 / 0.221** | 34.01 / 0.984 / 0.015 |
| Lego primitives / params / MB | 512 / 0.32M / 1.2 | 7,425 / 5.07M / 19.3 | 219,642 / 13.0M / 51.9 |
| **Chair** PSNR, first 4 test views | 17.17 | **27.27** | — |
| Chair PSNR / SSIM / LPIPS, all 200 views | — | **23.13 / 0.875 / 0.138** | 36.27 / 0.989 / 0.012 |
| Chair primitives / params / MB | 512 / 0.32M / 1.2 | 7,415 / 5.06M / 19.3 | 137,515 / 8.1M / 32.5 |
| Render time per frame (400×400) | 35.6 s | **1.9 s (lego) / 1.7 s (chair)** | ~4–5 ms |
| Training time | 2.4 min | 23.8 min (lego) / 38.9 min (chair) | 2.1–2.4 min |
| Peak training memory | 3.9 GB | 2.6 GB | 0.3–0.4 GB |

GPUs differ: v1 ran on Colab (likely an L4), v2 on an RTX 4070 Laptop, Kerbl on a T4.

**Takeaways**
- **v2 beats v1 at the same resolution:** +5.6 dB (lego) and +10.1 dB (chair) on the same first-4-view measure,
  with better SSIM/LPIPS and ~20× faster rendering. Part of the gain is from more primitives (7.4K vs 512).
- **Still far from 3DGS** (−14 dB lego, −13 dB chair). Likely causes, biggest first:
  1. **Expressiveness is only in depth.** Each primitive is still one 2D Gaussian footprint with one colour, so it
     cannot represent texture inside itself. This is a question about the factorization itself.
  2. **Heavy overlap (measured):** 200–360 primitives per ray, and 64–68% of ray–primitive hits beyond
     `max_hits = 64` are discarded. Split children stay large. The grown 400×400 lego (20.0 dB) scored *below*
     the 1.7K-primitive 200×200 toy (21.7 dB).
  3. **~40× less training signal:** 64×64 patches per step vs full images in 3DGS.
  4. **Untuned growth rules and learning rates.**
- **Most useful next experiment:** Kerbl 3DGS capped at ~7K primitives, the fair comparison at equal primitive
  count. Then fix the overlap (shrink on split, prune overlapping primitives, more hits per ray) and train on
  larger patches on Insomnia.

---

## 5. Open items
- Fix the Insomnia setup (`cuda-nvcc`). Then run the Lego 30K full-res baseline check, v2 on ficus, and
  Kerbl 3DGS capped at ~7K primitives.
- Fix primitive overlap in v2 densification (see §4b).
- Fix the tracker's eq. (9) and the "(4)" → "(5)" reference.
- Confirm with the team (and the professor when possible) that the local-frame reading of p2D is acceptable.
- Recover or re-create `Project_3_Quick_Run__results_L4.ipynb`.
- Next performance step: a CUDA/Triton kernel for the renderer.
