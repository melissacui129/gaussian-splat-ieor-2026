# Fused optical-depth kernel for the v2 factorized primitive

Author: Shuorui(Ray) Li. Started 2026-12-03.
Code: `gaussian_renderer/factorized_kernels.py`. Tests: `tests/test_kernels.py`.

## 1. What the kernel computes

The v2 renderer (`gaussian_renderer/factorized_splat.py`) works like 3DGS: it bins primitives into
screen tiles, finds which primitives each pixel's ray hits, sorts them front to back and alpha-blends
them. For each **(ray, primitive) pair** it needs one number, the primitive's optical depth along that
ray segment:

$$\tau = \sum_{s=1}^{S} \sigma(\mathbf{x}_s)\,\Delta t,$$

where $\mathbf{x}_1..\mathbf{x}_S$ are $S$ stratified samples on the part of the ray inside the
primitive's box and $\Delta t = (t_1 - t_0)/S$. The pair's opacity is then $\alpha = 1 - e^{-\tau}$.
This step dominates the run time and memory of the PyTorch renderer, so it is the step the kernel fuses.
Tiling, sorting and compositing stay in PyTorch for now.

Everything below is per pair and per sample; primitive parameters are those of the pair's primitive.

## 2. Forward pass

Inputs per primitive $i$: centre $\boldsymbol\mu \in \mathbb R^3$, rotation $R \in \mathbb R^{3\times3}$
(columns are the local axes in world space), scales $\mathbf s = (s_u, s_v, s_w)$, density scale
$\rho = -\log(1-o)$, q-network $W_1 \in \mathbb R^{2\times H}, \mathbf b_1, W_2 \in \mathbb R^{H\times D},
\mathbf b_2$, and the k-network evaluated on the depth grid, $\mathbf k_j \in \mathbb R^{D}$,
$j = 0..K-1$. Shared: the fixed prior $\pi_j = -\tfrac12 (3\,g_j)^2$ on grid points $g_j = -1 + 2j/(K-1)$.

For a sample $\mathbf x$:

| Step | Formula |
|---|---|
| (F1) local coordinates | $\boldsymbol\ell = R^\top(\mathbf x - \boldsymbol\mu)$, i.e. $\ell_c = \sum_a (x_a-\mu_a) R_{ac}$ |
| (F2) normalised | $\hat u = \ell_0/(3s_u),\ \hat v = \ell_1/(3s_v),\ \hat w = \ell_2/(3s_w)$; inside the box iff all $\lvert\cdot\rvert \le 1$ |
| (F3) 2D Gaussian | $g = \exp(-4.5(\hat u^2 + \hat v^2))$ |
| (F4) q-network | $\mathbf z = \hat u\,W_1[0] + \hat v\,W_1[1] + \mathbf b_1$, $\ \mathbf h = \tanh\mathbf z$, $\ \mathbf q = \mathbf h W_2 + \mathbf b_2$ |
| (F5) attention over depths | $l_j = \mathbf q\cdot\mathbf k_j + \pi_j$, $\ P_j = \mathrm{softmax}_j(l)$ |
| (F6) interpolate at $\hat w$ | $f = (\mathrm{clip}(\hat w,-1,1)+1)\tfrac{K-1}{2}$, $j_0 = \min(\lfloor f\rfloor, K-2)$, $a = f - j_0$, $\ p = (1-a)P_{j_0} + aP_{j_0+1}$ |
| (F7) density | $\sigma = \rho\, g\, p / c$ inside the box, else 0, with cell width $c = \tfrac{2}{K-1}\cdot 3 s_w$ |
| (F8) optical depth | $\tau = \Delta t \sum_s \sigma(\mathbf x_s)$ |

This is exactly `LocalFactorizedModel.density` (exact attention) followed by the sum in `render_block`.

## 3. Backward pass

Given $\bar\tau = \partial L/\partial\tau$ for every pair, the kernel returns $\partial L/\partial$ of
$\boldsymbol\mu, R, \mathbf s, \rho, W_1, \mathbf b_1, W_2, \mathbf b_2, \mathbf k_j$. PyTorch's autograd
then carries these on to the stored parameters (quaternion, log-scales, opacity logit, k-network
weights). Samples $\mathbf x$ and $\Delta t$ are constants: they come from the culling step, which is not
differentiated, as in the PyTorch renderer.

Bars denote $\partial L/\partial(\cdot)$. Per sample, with $m = 1$ inside the box and 0 outside:

| Step | Gradient |
|---|---|
| (B8) | $\bar\sigma = m\,\bar\tau\,\Delta t$ |
| (B7) | $\bar\rho \mathrel{+}= \bar\sigma\, g p / c$; $\ \bar g = \bar\sigma \rho p / c$; $\ \bar p = \bar\sigma \rho g / c$; $\ \bar s_w \mathrel{+}= -\bar\sigma\sigma / s_w$ (through $c$) |
| (B6) | $\bar P_j = \bar p\,[(1-a)\delta_{j j_0} + a\,\delta_{j,j_0+1}]$; $\ \bar{\hat w} \mathrel{+}= \bar p\,(P_{j_0+1}-P_{j_0})\tfrac{K-1}{2}$ when $\lvert\hat w\rvert<1$ |
| (B5) softmax | $\bar l_j = P_j(\bar P_j - \sum_k P_k \bar P_k)$; $\ \bar{\mathbf q} = \sum_j \bar l_j \mathbf k_j$; $\ \bar{\mathbf k}_j \mathrel{+}= \bar l_j\,\mathbf q$ |
| (B4) q-network | $\bar W_2 \mathrel{+}= \mathbf h^\top\bar{\mathbf q}$, $\ \bar{\mathbf b}_2 \mathrel{+}= \bar{\mathbf q}$, $\ \bar{\mathbf h} = \bar{\mathbf q}W_2^\top$, $\ \bar{\mathbf z} = \bar{\mathbf h}\odot(1-\mathbf h^2)$; $\ \bar W_1[0] \mathrel{+}= \hat u\bar{\mathbf z}$, $\bar W_1[1] \mathrel{+}= \hat v\bar{\mathbf z}$, $\bar{\mathbf b}_1 \mathrel{+}= \bar{\mathbf z}$; $\ \bar{\hat u} \mathrel{+}= \bar{\mathbf z}\cdot W_1[0]$, $\bar{\hat v} \mathrel{+}= \bar{\mathbf z}\cdot W_1[1]$ |
| (B3) 2D Gaussian | $\bar{\hat u} \mathrel{+}= -9\hat u\, g\,\bar g$, $\ \bar{\hat v} \mathrel{+}= -9\hat v\, g\,\bar g$ |
| (B2) normalisation | $\bar\ell_0 = \bar{\hat u}/(3s_u)$ (same for 1, 2); $\ \bar s_u \mathrel{+}= -\bar{\hat u}\,\hat u / s_u$ (same for $v, w$) |
| (B1) local frame | $\bar R_{ac} \mathrel{+}= (x_a-\mu_a)\bar\ell_c$; $\ \bar\mu_a \mathrel{+}= -\sum_c R_{ac}\bar\ell_c$ |

"$\mathrel{+}=$" means summed over all samples of all pairs that belong to the primitive.
Derivative conventions match PyTorch's: the clip in (F6) has zero gradient outside $[-1,1]$, and the
box mask $m$ is treated as a constant.

## 4. How the work is laid out on the GPU (Triton)

- Pairs are sorted by primitive. **One program per primitive** loads that primitive's parameters once
  (about 1 KB: $W_2$, $\mathbf k$, ...) and loops over its pairs in blocks of `BP` pairs × `S` samples.
- Matrix products use `tl.dot`: $\mathbf h W_2$ (rows × H × D), $\mathbf q K^\top$ (rows × D × K), and in
  the backward pass $\bar l K$, $\bar l^\top\mathbf q$, $\mathbf h^\top\bar{\mathbf q}$, $\bar{\mathbf q}W_2^\top$.
  Triton needs every matrix dimension to be a power of two ≥ 16, so H, D, K must be 16, 32, ... (the
  defaults are H = D = 16, K = 32) and `BP * S` ≥ 16.
- The backward pass **recomputes** the forward quantities instead of storing them, so memory stays
  O(pairs). Each program accumulates its primitive's gradients in registers and writes them once:
  no atomic operations, because no two programs touch the same primitive.
- `tanh` is computed as $2\,\mathrm{sigmoid}(2z) - 1$, which is portable across Triton 3.0 (cluster)
  and 3.1 (laptop).
- Precision: `tl.dot` can use TF32 on Ampere and newer GPUs (faster, ~1e-3 relative error). Tests run
  with full fp32 (`precision="ieee"`); training can opt into `"tf32"`.

## 5. Verification

`tests/test_kernels.py` (laptop, RTX 4070, 2026-12-04):
- The reference `optical_depth_torch` equals `LocalFactorizedModel.density` + sum to 1e-6.
- The Triton kernels equal the reference to **≤ 4e-6 relative error** for τ and all nine gradients
  ($\boldsymbol\mu, R, \mathbf s, \rho, W_1, \mathbf b_1, W_2, \mathbf b_2, \mathbf k$). This holds on random
  scenes with 1, 17, 3,000 and 5,000 pairs (partial blocks included), block size 32, strong attention
  weights, and an empty input.

`scripts/bench_kernels.py` on the trained Lego model (7,425 primitives, 400×400 test view):
- Full rendered image: max pixel difference **3.8e-6** (fp32) / 1.1e-3 (TF32).
- One training step: every parameter gradient within **1.4e-5** relative (fp32) / 2.4e-3 (TF32).

**Side finding:** the k-network's output bias `kb2` has an exactly zero gradient. Adding the same
vector $\mathbf b$ to every $\mathbf k_j$ shifts all logits by $\mathbf q\cdot\mathbf b$, and softmax
ignores a common shift, so `kb2` never changes the output. It is a redundant parameter (16 per
primitive) and can be removed. In the comparisons above it is left out, because its "gradient" is
rounding noise (~1e-9 vs ~1e-3 for the others).

## 6. Scope and limits
- Exact attention only. Performer mode falls back to the PyTorch path.
- The number of samples `S` is a compile-time constant (default 8).
- Load balance: a primitive hit by many rays makes one long-running program. If profiling shows this
  matters, long segments can be split across programs with atomic accumulation of the gradients.

## 7. Stage 2: the full tile renderer (`gaussian_renderer/factorized_tiles.py`)
Sections 1–6 describe the stage-1 kernel (optical depth of given (ray, primitive) pairs). Stage 2 renders
whole images the way the 3DGS rasterizer does, and is what `train_factorized.py --renderer tiles` uses:
- `prepare()` (PyTorch): per-primitive tensors and view-dependent colour (SH); every primitive's exact
  screen box (8 projected corners of its local box) is assigned to the 16×16 tiles it overlaps; each
  tile's list is sorted by the view depth of the primitive centres (3DGS ordering).
- Forward (Triton): one program per quarter tile (64 pixels). For each primitive in the tile's list,
  front to back: ray-box slab test, S = 8 samples inside the box, $\tau = \Delta t\sum_s \sigma(x_s)$
  (eqs. F1–F8), $\alpha = \min(0.99, 1 - e^{-\tau})$, $\alpha < 1/255$ skipped, and a pixel stops once its
  transmittance would fall below $10^{-4}$ (3DGS blending rules).
- Backward: see section 8.
- Specification: `render_tiles_torch()` implements the same rules in plain PyTorch (autograd);
  `tests/test_tiles.py` checks image and every parameter gradient against it (random scenes: ≤ 1e-5;
  trained Lego: ≤ 6e-4, from primitives whose alpha is within rounding of the 1/255 threshold).

## 8. Speed-up of 2026-12-04 (compacted backward, folded logits)
**Profile before** (RTX 4070 Laptop, Lego 400×400, full-image training step on the trained models):

| model | step | prepare | forward | backward | other |
|---|---|---|---|---|---|
| 8K primitives | 631 ms | 10 | 43 | **567 (90%)** | 11 |
| 32K primitives | 1,466 ms | 16 | 99 | **1,335 (91%)** | 16 |

Two causes, measured:
1. **Atomics.** The old backward (one program per 64 pixels, back to front) added ~850 gradient scalars
   per (pixel block, primitive) to global memory with atomics: ~700M per step at 32K. Removing only the
   network-weight atomics halved the backward (1,338 → 631 ms).
2. **Wasted work.** Only **2.6% (32K) / 5.8% (8K)** of (pixel, tile entry) pairs are composited (ray hits
   the box 17% / 24%, $\alpha \ge 1/255$ 7% / 11%, before the early stop 2.6% / 5.8%), but the old
   kernel ran the per-sample network gradients for all 64 pixels of a block whenever one of them hit.

**New backward** (same per-pair arithmetic; only the order of float additions changes):
1. The forward stores the alpha of every composited pair (0 elsewhere): entries × 256 floats
   (≈ 220 MB at 32K / 400 px), only when gradients are needed.
2. `_tile_dtau_kernel`, per tile back to front, no network: 3DGS's recursion gives $\partial L/\partial\alpha$,
   the colour gradients, and $\partial L/\partial\tau = \partial L/\partial\alpha\,(1-\alpha)$ (0 at the clamp),
   written in place. ~2 ms.
3. `_compact_pairs` (PyTorch): pairs with $\partial L/\partial\tau \ne 0$, sorted by primitive, cut into
   chunks of ≤ 512 pairs. ~7 ms.
4. `_prim_grad_kernel`: one program per chunk, 32 pairs at a time, per-sample gradients (B1–B7) summed in
   registers, added to global memory once per chunk (≈ 850 atomics per chunk instead of per pixel block).

**Folded logits** (forward and backward): $\mathbf q\cdot\mathbf k_j = \mathbf h^\top(W_2\mathbf k_j) +
\mathbf b_2\cdot\mathbf k_j$, so `prepare()` computes $A = W_2 K_G^\top$ ($H\times K$) and
$\mathbf c = K_G\mathbf b_2 + \text{prior}$ once per primitive per step, and the kernels evaluate
$\text{logits} = \mathbf h A + \mathbf c$: one $16\times32$ product per sample instead of $16\times16$ plus
$16\times32$. Autograd maps $\partial L/\partial A, \partial L/\partial\mathbf c$ back to $W_2, \mathbf b_2$ and the k-network.

**After:**

| model | step | prepare | forward | backward | other | speed-up |
|---|---|---|---|---|---|---|
| 8K primitives | **108 ms** | 11 | 37 | 48 | 12 | 5.8× |
| 32K primitives | **217 ms** | 20 | 85 | 94 | 18 | 6.8× |

Tests (`tests/test_tiles.py`) pass at the same accuracy as before. Optional TF32 (tensor cores,
`--kernel_precision tf32`): a further 23% (400 px) to 29% (800 px) per step; not the default because it
changes the numerics (~1e-3 relative in the logits).

Tried and dropped: smaller pixel blocks in the forward (16/32 instead of 64: no gain, since parameter
loads grow as compute shrinks); an exact early-out that bounds $\tau$ without the network
($p \le 1$): skips only 12–13% of box hits.

Remaining cost is the per-sample network itself (forward ≈ 40%, backward ≈ 45%, at ~4% of the GPU's
fp32 peak because the matrices are tiny). Further gains would come from the model (fewer samples,
smaller H/K) or a hand-written CUDA kernel with warp-level reductions; neither changes results.

## 9. Hand-written CUDA backend (2026-12-04, `gaussian_renderer/cuda/factorized_tiles.cu`)
*Shuorui(Ray) Li.* Purpose: time our renderer against the 3DGS CUDA rasterizer on equal terms (both
hand-written CUDA, same laptop). Same algorithm, rules and pair compaction as the Triton kernels (section
7–8); `prepare()` and `_compact_pairs` are shared, only the three kernels are new. Use `--backend cuda`
with `--renderer tiles`; Python wrapper `gaussian_renderer/factorized_tiles_cuda.py` (`render_tiles_cuda`,
same signature as `render_tiles_triton`). Compiled on first use with `torch.utils.cpp_extension.load_inline`
(~1 min, cached; needs `ninja`; on Windows the MSVC environment and the CUDA toolkit matching torch are
picked up automatically, flags as in `docs/local_kerbl_build.md`). Fixed sizes H = 16, K = 32.

**Layout (3DGS style).**
- `fwd_kernel`: one block per 16×16 tile, one thread per pixel; the tile's primitives are loaded 8 at a
  time into shared memory (A stored transposed, so every logit is a contiguous dot product read with
  `float4` loads); the block stops when every pixel has stopped (`__syncthreads_count`).
- `dtau_kernel`: one block per tile, back to front (3DGS recursion); colour gradients summed with warp
  shuffles, one atomic per warp.
- `pgrad_kernel`: one block of 64 threads per chunk (≤ 512 pairs of one primitive), one thread per pair;
  per-sample gradients of geometry/opacity summed in registers (block reduction at the end); the
  network-weight gradients ($\partial L/\partial A = \sum h^\top g_l$ etc.) are staged per sample in shared
  memory and reduced by a register-tiled outer product (each thread owns a 2×4 block of $\partial L/\partial A$);
  one atomic per parameter per chunk.

**Optimisation steps** (Lego 8K model, 400 px, RTX 4070 Laptop; kernel times with CUDA events):

| version | fwd | pgrad | registers fwd / pgrad | note |
|---|---|---|---|---|
| first port (per-thread arrays of 32 logits) | 63 ms | 82 ms | 255 / 168 + 2.8 KB spills | 1 block per SM; one shared-memory load per multiply-add |
| `float4` loads, online softmax in the forward, tiled reduction | 24 ms | 71 ms | 128 / 168 + 2.8 KB spills | |
| online softmax in pgrad too (logits recomputed, not stored), skip samples with zero gradient | 24 ms | **13 ms** | 128 / 229, no spills | |

The online softmax keeps only the running max and normaliser over the K = 32 logits; the backward
recomputes the logits once more to form $g_{l,k} = P_k(g_{P,k} - g_p\,p)$ and $\partial L/\partial\mathbf h$.
That is 1.5× the multiply-adds of the stored-logit version, but without register spills it is 5× faster.

Tests: `tests/test_tiles.py` checks both backends against `render_tiles_torch` (all pass: images ≤ 9e-6,
gradients ≤ 1.1e-5 relative on random scenes, with and without the colour head; trained Lego 4e-5 / 2e-4).

**Triton vs CUDA** (`scripts/bench_tiles.py --backend ...`, Lego 8K model, full image incl. `prepare()`):

| | Triton render | CUDA render | Triton train step | CUDA train step |
|---|---|---|---|---|
| 400 px | 54 ms | 48 ms | 103 ms | **57 ms** (1.8×) |
| 800 px | 105 ms | 74 ms | 302 ms | **138 ms** (2.2×) |
| 32K model, 400 px | 102 ms | 86 ms | 203 ms | **129 ms** (1.6×) |
| 32K model, 800 px | 214 ms | 145 ms | 504 ms | **259 ms** (1.9×) |

Render time is now dominated by `prepare()` (PyTorch: SH colour, folded logits, tile lists; ≈ 9 ms at 8K)
plus the forward kernel (24 ms at 8K, 400 px); the backward kernels are 17 ms (`dtau` 0.4, compaction 3.3,
`pgrad` 13).

**Full training run** (Lego, Melissa's settings: 400 px, 7K iterations, 8K budget, carve start;
`results/2026-12-04_lego_melissa_settings/ours_tiles_8k_cuda/`): **10.0 min** (Triton: 18.7 min),
27.13 dB / SSIM 0.931 / LPIPS 0.075 (Triton runs: 27.11 and 27.79; same math, run-to-run noise ~0.7 dB).

**Equal-terms speed comparison with 3DGS** (both hand-written CUDA, same RTX 4070 Laptop, Lego 400 px,
7K iterations, median render time over the 200 test views):

| | primitives | params | PSNR | train | render |
|---|---|---|---|---|---|
| 3DGS, capped at 8K | 8,000 | 0.47M | 29.22 | 3.2 min | 0.9 ms |
| **ours, 8K, CUDA** | 7,997 | 5.46M | 27.13 | 10.0 min | 43.8 ms |
| 3DGS, uncapped | 220,423 | 13.0M | 34.01 | 9.6 min | 2.8 ms |

With both renderers in CUDA, training is ~3× slower than 3DGS at the same primitive count and rendering
~50× slower. That gap is the model's per-primitive cost, not the implementation: per (pixel, primitive)
3DGS evaluates one 2D Gaussian (~10 flops), while ours runs 8 samples through the q-network and a
32-bin softmax (~8 × (16 tanh + 512 FMA + 32 exp)). Speed-ups from here must come from the model
(fewer samples, smaller H/K, caching the view-independent folded logits at render time), not from code.
