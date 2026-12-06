# v2 training recipe vs 3DGS

Author: Shuorui(Ray) Li. Last updated 2026-12-04.

**Principle:** v2 should be the 3DGS pipeline with only the primitive swapped, so the comparison with the
paper measures the primitive and nothing else. This file lists every place v2 (`train_factorized.py`)
differs from the paper-era 3DGS code (`graphdeco-inria/gaussian-splatting@414b553`), and why.

Reference values are from `arguments/__init__.py` and `train.py` at 414b553.

## Same as 3DGS (defaults since 2026-12-04)
| | 3DGS | v2 flag |
|---|---|---|
| Loss | 0.8·L1 + 0.2·(1 − SSIM) | `--lambda_dssim 0.2` |
| Position LR | 1.6e-4 → 1.6e-6, × scene extent, exponential decay over all iterations | built in |
| Other LRs | features 2.5e-3 (rest /20), opacity 0.05, scaling 5e-3, rotation 1e-3 | `--opacity_lr 0.05` |
| SH degree | 0 → 3, +1 every 1000 iterations | `--sh_degree 3` |
| Densification statistic | norm of the screen-space (NDC) gradient of the projected centre, averaged over the steps where the primitive is visible | `--densify_rule threshold` (see note 1) |
| Densification rule | statistic ≥ 0.0002 → clone if max scale ≤ 1% of extent, else split in 2 (scales / 1.6) | `--densify_grad_threshold 0.0002` |
| Schedule | every 100 iterations, after 500, until 15K of 30K | `--densify_interval 100 --densify_from 500 --densify_until 0.5` |
| Opacity reset | to ≤ 0.01 every 3000 iterations, and at iteration 500 for white backgrounds, during densification | `--opacity_reset_interval 3000` |
| Pruning | opacity < 0.005; after the first reset also world size > 10% of extent | built in |
| Blender init | random points in [−1.3, 1.3]³, grey colour, scale from 3-NN distance, opacity 0.1 | `--init random` |
| Evaluation | white background, all 200 test views, 8-bit renders, PSNR / SSIM / LPIPS(VGG) | built in |

## Different, and why
| | 3DGS | v2 | Why |
|---|---|---|---|
| **Primitive** | 3D Gaussian | 2D Gaussian × attention depth, in a local frame | the method being tested |
| **Rendering one primitive** | closed-form 2D projection | 8 samples along the ray inside the primitive's box | our density has no closed-form integral |
| **Primitive count** | unbounded (100K–500K on Blender) | capped by `--max_prims` | the project's claim is "fewer primitives"; results are reported per budget |
| **Initial points** | 100,000 | `--init_prims` (≤ budget) | the budget; each of our primitives costs ~11× a Gaussian |
| **Pixels per step** | one full image | one 64×64 patch (`--patch_tiles 4`) | speed and memory: full-image steps take ~8 s at 400×400 even with the Triton kernel (laptop). To be revisited once the full-tile kernel exists |
| **Iterations** | 30K | `--iterations` (dev runs 7K; benchmark runs 30K) | dev runs are shortened |
| **Screen-size pruning** | coded (20 px) but never fires (see note 2) | off by default (`--max_screen_size 0`) | reproduces 3DGS's actual behaviour |
| **Attention networks** | n/a | own learning rate `--attn_lr 2e-3` | no 3DGS equivalent |

### Note 1: the densification statistic
3DGS accumulates $\lVert \partial L/\partial \mathbf m_{2D}\rVert$, the gradient w.r.t. the projected centre in
NDC units (its rasterizer applies the $W/2$ pixel-to-NDC factor). v2 has no explicit 2D centre, so
`LocalFactorizedModel.screen_space_grad` derives the same quantity from the 3D centre's gradient
$\mathbf g$: moving the centre by $\delta$ along the camera's x axis moves its pixel by $f_x\delta/z$, hence
$\partial L/\partial\mathrm{ndc}_x = (\mathbf g\cdot\mathbf e_x)\, z/f_x \cdot W/2$ (same for y). Our loss is a mean
over a patch rather than the whole image, which makes gradients larger by (image pixels / patch pixels).
The statistic is multiplied by (patch pixels / image pixels) so that 3DGS's threshold 0.0002 keeps its
meaning. This is approximate where a primitive is only partly inside the patch.

### Note 2: 3DGS's screen-size pruning
In 3DGS `densify_and_prune` calls `densify_and_clone` and `densify_and_split` first. Both end in
`densification_postfix`, which resets `max_radii2D` to zeros, so the following
`big_points_vs = max_radii2D > max_screen_size` is always false. Only the world-size rule prunes.

## Nov-28 recipe (for reproducing those results)
`--densify_rule topfrac --densify_frac 0.05 --densify_interval 250 --densify_until 0.6 --init carve
--opacity_lr 0.025 --opacity_reset_interval 0`
