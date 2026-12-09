# Shared Decoder Ablation (`aditi/shared-decoder`)

Evaluated generating per-primitive `q`/`k` and `cw` weights from a shared 2-layer scene MLP (`latent_dim=8`) vs. independent per-primitive MLPs on `lego` (50 train / 20 test split, `400x400`, `4,000` primitives, `3,000` iterations, `cuda` tiles backend, `seed=0`):

| Variant | Params / Prim | Model Size | PSNR (dB) | SSIM | LPIPS | Render FPS | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Independent MLPs (`shared_decoder=False`) | 412.0 | 6.29 MiB | **23.13** | **0.903** | **0.105** | 46.0 | 3.86 min |
| Shared Decoder (`shared_decoder=True`, zero-init) | **73.9** | **1.13 MiB** | 22.74 | 0.896 | 0.114 | **58.8** | **2.71 min** |

**Takeaway:** Sharing a scene-level decoder reduces per-primitive parameters by **5.6×** (approaching 3DGS's 59 params/primitive) and increases rendering speed by **28%** (+12.8 FPS) at a **0.39 dB** PSNR trade-off. Zero-initializing the decoder output layer preserves the Gaussian prior and outperforms small random initialization (`21.98–22.42 dB`).