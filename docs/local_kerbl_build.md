# Building paper-era 3DGS on a Windows laptop

*Shuorui(Ray) Li, 2026-12-04.* How the 3DGS baseline (graphdeco-inria/gaussian-splatting @ 414b553, the
version used for the paper's numbers) was built and run next to our code on one Windows laptop, so both
methods can be compared on the same GPU. Verified result: Lego at Melissa's settings gives
**34.01 dB / SSIM 0.984 / LPIPS 0.0145**, identical to her Colab run (34.01 / 0.984 / 0.015).

## Setup that worked
- Windows 11, RTX 4070 Laptop GPU (sm_89), conda env `gsplat`: Python 3.11, torch 2.5.1+cu121
- CUDA toolkit 12.1 (must match torch's CUDA), Visual Studio 2022 Build Tools 17.14 (MSVC 14.44)
- Folder layout (siblings of this repo): `kerbl-paper-414b553/` (3DGS checkout with submodules),
  `ext/kerbl-paper-414b553/` (built extensions), `ext/pillow-10.4.0/`

## Build
The two CUDA extensions are installed with `pip install --target` into `ext/`, not into the env, and put
on `PYTHONPATH` only for 3DGS runs (as on Insomnia). Copy `submodules/simple-knn` and
`submodules/diff-gaussian-rasterization` to a path **without spaces** first (nvcc and spaces do not mix),
then from a `cmd` prompt in that folder:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
set PATH=%CUDA_HOME%\bin;%PATH%
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=8.9
set NVCC_APPEND_FLAGS=-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
python -m pip install --no-build-isolation --no-deps --target <ext>\kerbl-paper-414b553 .\simple-knn
python -m pip install --no-build-isolation --no-deps --target <ext>\kerbl-paper-414b553 .\diff-gaussian-rasterization
python -m pip install --no-deps --target <ext>\pillow-10.4.0 Pillow==10.4.0
```

## Problems and fixes
| Problem | Fix |
|---|---|
| MSVC 14.44's standard library: `STL1002: Unexpected compiler version, expected CUDA 12.4 or newer` | `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (Microsoft's documented override); `-allow-unsupported-compiler` for nvcc's own host-compiler check |
| Pillow ≥ 11 breaks this 3DGS version's Blender loader | Pillow 10.4.0 in its own folder, first on `PYTHONPATH` for 3DGS runs only (as Melissa and Insomnia) |
| `train.py` crashes: `PermissionError [WinError 10013]` binding port 6009 (viewer socket) | `--port 0` (OS picks a free port); the viewer is not used and does not affect training |

## Run
`scripts/run_kerbl_lego_local.sh` (uncapped, capped 8K, capped 32K, each followed by the repo's `render.py`
and `metrics.py`), then `scripts/kerbl_stats.py` for Gaussian count, parameters and render time (measured
like our `evaluate()`). Comparison: `testing/compare_lego_local.ipynb`.

Timing note: training time on this laptop is noisy (3DGS: 15 to 80 iterations/s in one run; 9.7 min
uncapped vs 2.4 min on Melissa's Colab T4). Measure speed with nothing else on the GPU.
