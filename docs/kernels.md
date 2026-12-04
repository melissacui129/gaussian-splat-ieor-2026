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
