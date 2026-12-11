// Inference-only per-view preparation for the tile renderer (added 2026-12-11), in the style of the 3DGS
// rasterizer's preprocess / duplicateWithKeys steps. Same rules as factorized_tiles.prepare_fast():
//   k_pre  one thread per primitive: view-dependent SH colour, the 8 projected box corners -> screen tile
//          rectangle (a box crossing the near plane gets the whole screen), screen half-size, number of tiles
//          touched, view depth of the centre.
//   k_dup  one thread per primitive: writes a (tile * N + depth rank) key and the primitive id for every tile
//          it touches; one sort of the keys then gives every tile's list, front to back.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define TILE 16

__constant__ float SH_C0 = 0.28209479177387814f;
__constant__ float SH_C1 = 0.4886025119029199f;
__constant__ float SH_C2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
                               -1.0925484305920792f, 0.5462742152960396f};
__constant__ float SH_C3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
                               0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
                               -0.5900435899266435f};

struct CamP { float R[9], T[3], c[3], fx, fy, W, H, nearz; int ntx, nty; };

__global__ void k_pre(int N, const float* __restrict__ mu, const float* __restrict__ off,
                      const float* __restrict__ feats, int C, int deg, CamP cam,
                      float* __restrict__ color, float* __restrict__ radii, int* __restrict__ rect,
                      int* __restrict__ cnt, float* __restrict__ depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float m[3] = {mu[3 * i], mu[3 * i + 1], mu[3 * i + 2]};
    // ---- colour: eval_sh(deg, feats, normalize(mu - centre)) + 0.5, clamped at 0
    float d[3] = {m[0] - cam.c[0], m[1] - cam.c[1], m[2] - cam.c[2]};
    float n = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    float x = d[0] / n, y = d[1] / n, z = d[2] / n;
    for (int ch = 0; ch < 3; ch++) {
        const float* s = feats + (size_t)(i * 3 + ch) * C;
        float r = SH_C0 * s[0];
        if (deg > 0) {
            r = r - SH_C1 * y * s[1] + SH_C1 * z * s[2] - SH_C1 * x * s[3];
            if (deg > 1) {
                float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
                r = r + SH_C2[0] * xy * s[4] + SH_C2[1] * yz * s[5] + SH_C2[2] * (2.f * zz - xx - yy) * s[6] +
                    SH_C2[3] * xz * s[7] + SH_C2[4] * (xx - yy) * s[8];
                if (deg > 2) {
                    r = r + SH_C3[0] * y * (3.f * xx - yy) * s[9] + SH_C3[1] * xy * z * s[10] +
                        SH_C3[2] * y * (4.f * zz - xx - yy) * s[11] +
                        SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy) * s[12] +
                        SH_C3[4] * x * (4.f * zz - xx - yy) * s[13] + SH_C3[5] * z * (xx - yy) * s[14] +
                        SH_C3[6] * x * (xx - 3.f * yy) * s[15];
                }
            }
        }
        color[3 * i + ch] = fmaxf(r + 0.5f, 0.f);
    }
    // ---- screen rectangle of the 8 box corners (world -> camera: x R + T, R = camera-to-world rotation)
    float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
    bool vis = false, straddle = false;
    for (int k = 0; k < 8; k++) {
        const float* o = off + (size_t)(i * 8 + k) * 3;
        float p[3] = {m[0] + o[0], m[1] + o[1], m[2] + o[2]};
        float pc[3];
        for (int j = 0; j < 3; j++) pc[j] = p[0] * cam.R[j] + p[1] * cam.R[3 + j] + p[2] * cam.R[6 + j] + cam.T[j];
        vis |= pc[2] > cam.nearz;
        straddle |= pc[2] <= cam.nearz;
        float zc = fmaxf(pc[2], cam.nearz);
        float px = cam.fx * pc[0] / zc + cam.W / 2, py = cam.fy * pc[1] / zc + cam.H / 2;
        x0 = fminf(x0, px); x1 = fmaxf(x1, px); y0 = fminf(y0, py); y1 = fmaxf(y1, py);
    }
    if (straddle) { x0 = 0.f; x1 = cam.W; y0 = 0.f; y1 = cam.H; }
    auto tl = [](float v, int hi) {
        float t = fminf(fmaxf(floorf(v / TILE), -1.f), 1e6f);
        return min(max((int)t, 0), hi);
    };
    int tx0 = tl(x0, cam.ntx - 1), tx1 = tl(x1, cam.ntx - 1), ty0 = tl(y0, cam.nty - 1), ty1 = tl(y1, cam.nty - 1);
    radii[i] = vis ? 0.5f * fmaxf(x1 - x0, y1 - y0) : 0.f;
    bool keep = vis && tx0 <= tx1 && ty0 <= ty1;
    rect[4 * i] = tx0; rect[4 * i + 1] = tx1; rect[4 * i + 2] = ty0; rect[4 * i + 3] = ty1;
    cnt[i] = keep ? (tx1 - tx0 + 1) * (ty1 - ty0 + 1) : 0;
    depth[i] = m[0] * cam.R[2] + m[1] * cam.R[5] + m[2] * cam.R[8] + cam.T[2];
}

__global__ void k_dup(int N, int ntx, const int* __restrict__ rect, const int* __restrict__ cnt,
                      const int64_t* __restrict__ incl, const int64_t* __restrict__ rank,
                      int64_t* __restrict__ keys, int64_t* __restrict__ vals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || cnt[i] == 0) return;
    int64_t o = incl[i] - cnt[i];
    for (int ty = rect[4 * i + 2]; ty <= rect[4 * i + 3]; ty++)
        for (int tx = rect[4 * i]; tx <= rect[4 * i + 1]; tx++) {
            keys[o] = (int64_t)(ty * ntx + tx) * N + rank[i];
            vals[o] = i;
            o++;
        }
}

std::vector<torch::Tensor> prep_pre(torch::Tensor mu, torch::Tensor off, torch::Tensor feats, int64_t deg,
                               std::vector<double> cam_v, int64_t W, int64_t H, int64_t ntx, int64_t nty,
                               double nearz) {
    int N = mu.size(0), C = feats.size(2);
    auto fo = mu.options();
    auto io = fo.dtype(torch::kInt32);
    auto color = torch::empty({N, 3}, fo), radii = torch::empty({N}, fo), depth = torch::empty({N}, fo);
    auto rect = torch::empty({N, 4}, io), cnt = torch::empty({N}, io);
    CamP c;
    for (int k = 0; k < 9; k++) c.R[k] = cam_v[k];
    for (int k = 0; k < 3; k++) { c.T[k] = cam_v[9 + k]; c.c[k] = cam_v[12 + k]; }
    c.fx = cam_v[15]; c.fy = cam_v[16]; c.W = W; c.H = H; c.nearz = nearz; c.ntx = ntx; c.nty = nty;
    if (N) k_pre<<<(N + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        N, mu.data_ptr<float>(), off.data_ptr<float>(), feats.data_ptr<float>(), C, deg, c, color.data_ptr<float>(),
        radii.data_ptr<float>(), rect.data_ptr<int>(), cnt.data_ptr<int>(), depth.data_ptr<float>());
    return {color, radii, rect, cnt, depth};
}

std::vector<torch::Tensor> prep_dup(torch::Tensor rect, torch::Tensor cnt, torch::Tensor incl, torch::Tensor rank,
                               int64_t total, int64_t ntx) {
    int N = cnt.size(0);
    auto o = incl.options();
    auto keys = torch::empty({total}, o), vals = torch::empty({total}, o);
    if (N && total) k_dup<<<(N + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        N, ntx, rect.data_ptr<int>(), cnt.data_ptr<int>(), incl.data_ptr<int64_t>(), rank.data_ptr<int64_t>(),
        keys.data_ptr<int64_t>(), vals.data_ptr<int64_t>());
    return {keys, vals};
}
