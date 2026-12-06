// CUDA version of the stage-2 tile renderer for the v2 factorized primitive
// (Python side: gaussian_renderer/factorized_tiles_cuda.py; Triton version and the math:
// gaussian_renderer/factorized_tiles.py and docs/kernels.md sections 1-3, 7, 8).
//
// Same algorithm and arithmetic as the Triton kernels, written in the style of the 3DGS CUDA rasterizer
// (one thread per pixel, one block per 16x16 tile, the tile's primitives loaded in batches into shared
// memory), so that speed can be compared with 3DGS on equal terms:
//   fwd_kernel     front to back per pixel: ray-box test, S samples, tau, alpha (3DGS blending rules);
//                  stores the alpha (and colour-head mean) of every composited (entry, pixel) pair
//   dtau_kernel    back to front per pixel (3DGS recursion): dL/dalpha, colour gradients, dL/dtau per pair
//   pgrad_kernel   one block per chunk of a primitive's pairs (compacted in PyTorch): per-sample gradients
//                  of the geometry, opacity and network parameters, reduced in shared memory, one
//                  atomicAdd per parameter per chunk
// Sizes are compile-time constants: hidden width HD (default 16) and depth bins KB (default 32); the
// Python wrapper builds one extension per (H, K) with -DHD=... -DKB=... (both multiples of 4).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <vector>

#define TILE 16
#define NPIX 256
#ifndef HD
#define HD 16                 // hidden width of the q-network (set per build with -DHD=..., see the wrapper)
#endif
#ifndef KB
#define KB 32                 // depth bins (-DKB=...)
#endif
static_assert(HD % 4 == 0 && KB % 4 == 0, "float4 loads need H and K to be multiples of 4");
#define BATCH 8               // primitives per shared-memory batch in the forward
#define NT 64                 // threads (pairs) per block in pgrad_kernel
#define NEXTRA (KB + 3 * HD + HD * 3)   // pgrad outputs besides dL/dA: c, w1u, w1v, b1, cw (128 at 16/32)
#define NBLK ((HD / 2) * (KB / 4))       // 2 x 4 blocks of dL/dA (64 at 16/32)
#define NBI ((NBLK + NT - 1) / NT)       // blocks per thread
#define NEI ((NEXTRA + NT - 1) / NT)     // other outputs per thread

struct Cam {
    float cx, cy, cz, C[9], fx, fy;
    int W, Hh, ntx;
};

struct __align__(16) Prim {   // one primitive's parameters (shared memory)
    float A[HD * KB];         // folded logits: logits = h A + c; row-major (H, K), or (K, H) in the forward
    float c[KB];
    float w1u[HD], w1v[HD], b1[HD];
    float cw[HD * 3];         // colour head (optional)
    float mu[3], R[9], s[3], rho;
    float col[3];
    float beta;               // 2D-profile exponent (2 = Gaussian; learnable with --profile)
};

struct Params {
    const float *mu, *R, *s, *rho, *w1, *b1, *A, *c, *col, *cw;
    const float* beta;        // nullptr: Gaussian profile
};

struct Grads {
    float *mu, *R, *s, *rho, *w1, *b1, *A, *c, *cw;
    float* beta;              // nullptr unless the profile is learnable
};

__device__ __forceinline__ void load_prim(Prim& P, const Params& p, int64_t pid, int tid, int nth, bool color_uv,
                                          bool transpose) {
    if (transpose)            // forward: A^T (K, H), so each logit is a dot product over contiguous memory
        for (int q = tid; q < HD * KB; q += nth) P.A[(q % KB) * HD + q / KB] = p.A[pid * HD * KB + q];
    else
        for (int q = tid; q < HD * KB; q += nth) P.A[q] = p.A[pid * HD * KB + q];
    for (int q = tid; q < KB; q += nth) P.c[q] = p.c[pid * KB + q];
    for (int q = tid; q < HD; q += nth) {
        P.w1u[q] = p.w1[pid * 2 * HD + q];
        P.w1v[q] = p.w1[pid * 2 * HD + HD + q];
        P.b1[q] = p.b1[pid * HD + q];
    }
    if (color_uv)
        for (int q = tid; q < HD * 3; q += nth) P.cw[q] = p.cw[pid * HD * 3 + q];
    for (int q = tid; q < 9; q += nth) P.R[q] = p.R[pid * 9 + q];
    for (int q = tid; q < 3; q += nth) {
        P.mu[q] = p.mu[pid * 3 + q];
        P.s[q] = p.s[pid * 3 + q];
        P.col[q] = p.col[pid * 3 + q];
    }
    if (tid == 0) {
        P.rho = p.rho[pid];
        P.beta = p.beta ? p.beta[pid] : 2.f;
    }
}

// 2D profile g = exp(-4.5 r^beta), r^2 = hu^2 + hv^2 (beta = 2: the Gaussian exp(-4.5 r^2)). With
// e = r^beta computed as max(r^2, 1e-12)^(beta / 2), as in the PyTorch reference (scene/factorized_local.py).
__device__ __forceinline__ float profile_e(float beta, float r2) {
    return beta == 2.f ? r2 : expf(0.5f * beta * logf(fmaxf(r2, 1e-12f)));
}

__device__ __forceinline__ void pixel_ray(const Cam& cam, int px, int py, float& dx, float& dy, float& dz) {
    const float u = ((float)px + 0.5f - cam.W * 0.5f) / cam.fx;
    const float v = ((float)py + 0.5f - cam.Hh * 0.5f) / cam.fy;
    dx = cam.C[0] * u + cam.C[1] * v + cam.C[2];
    dy = cam.C[3] * u + cam.C[4] * v + cam.C[5];
    dz = cam.C[6] * u + cam.C[7] * v + cam.C[8];
    const float n = sqrtf(dx * dx + dy * dy + dz * dz);
    dx /= n; dy /= n; dz /= n;
}

// local ray (o_l = R^T (o - mu), d_l = R^T d) and the slab test against |local| <= 3 s
__device__ __forceinline__ bool ray_box(const Prim& P, const Cam& cam, float dx, float dy, float dz,
                                        float ol[3], float dl[3], float& t0, float& t1) {
    const float qx = cam.cx - P.mu[0], qy = cam.cy - P.mu[1], qz = cam.cz - P.mu[2];
    float lo = -1e30f, hi = 1e30f;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        ol[b] = qx * P.R[b] + qy * P.R[3 + b] + qz * P.R[6 + b];
        dl[b] = dx * P.R[b] + dy * P.R[3 + b] + dz * P.R[6 + b];
        const float e = 3.f * P.s[b];
        const float inv = 1.f / (fabsf(dl[b]) < 1e-9f ? 1e-9f : dl[b]);
        const float a = (-e - ol[b]) * inv, c = (e - ol[b]) * inv;
        lo = fmaxf(lo, fminf(a, c));
        hi = fminf(hi, fmaxf(a, c));
    }
    t0 = fmaxf(lo, 0.01f);
    t1 = hi;
    return t1 > t0;
}

// One depth logit l_k = c_k + h . A[:, k] (P.A holds A^T, (K, H), so this is a contiguous dot product).
__device__ __forceinline__ float logit(const Prim& P, const float h[HD], int k) {
    const float4* AT4 = reinterpret_cast<const float4*>(P.A) + k * (HD / 4);
    float l = P.c[k];
#pragma unroll
    for (int q = 0; q < HD / 4; ++q) {
        const float4 a4 = AT4[q];
        l += h[4 * q] * a4.x + h[4 * q + 1] * a4.y + h[4 * q + 2] * a4.z + h[4 * q + 3] * a4.w;
    }
    return l;
}

struct Smp {                  // one sample's density and the intermediate values its gradient needs
    bool inside;
    int j0;
    float g, a, m, inv, P0, P1, p, cell, sigma;   // P_k = exp(l_k - m) * inv
};

// Density at one sample from local normalised coordinates (eqs. F2-F7). The K logits are streamed through
// an online softmax (max m and normaliser kept, logits not stored): no per-thread array of K values, which
// would push the kernels into register spills and low occupancy. h (the hidden layer) is returned.
__device__ __forceinline__ Smp sample(const Prim& P, float hu, float hv, float hw, bool valid, float h[HD]) {
    Smp r;
    r.inside = valid && fabsf(hu) <= 1.f && fabsf(hv) <= 1.f && fabsf(hw) <= 1.f;
    r.g = expf(-4.5f * profile_e(P.beta, hu * hu + hv * hv));
#pragma unroll
    for (int j = 0; j < HD; ++j) h[j] = tanhf(P.w1u[j] * hu + P.w1v[j] * hv + P.b1[j]);
    const float f = (fminf(fmaxf(hw, -1.f), 1.f) + 1.f) * (0.5f * (KB - 1));
    const float j0f = fminf(floorf(f), (float)(KB - 2));
    r.a = f - j0f;
    r.j0 = (int)j0f;
    float m = __int_as_float(0xff800000), sum = 0.f, l0 = 0.f, l1 = 0.f;
#pragma unroll 4
    for (int k = 0; k < KB; ++k) {
        const float l = logit(P, h, k);
        l0 = k == r.j0 ? l : l0;
        l1 = k == r.j0 + 1 ? l : l1;
        if (l > m) { sum = sum * expf(m - l) + 1.f; m = l; }
        else sum += expf(l - m);
    }
    r.m = m;
    r.inv = 1.f / sum;
    r.P0 = expf(l0 - m) * r.inv;
    r.P1 = expf(l1 - m) * r.inv;
    r.p = r.P0 * (1.f - r.a) + r.P1 * r.a;
    r.cell = (2.f / (KB - 1)) * 3.f * P.s[2];
    r.sigma = r.inside ? P.rho * r.g * r.p / r.cell : 0.f;
    return r;
}

// ---------------------------------------------------------------------------------------------- forward
__global__ void __launch_bounds__(NPIX, 2) fwd_kernel(
    const int64_t* __restrict__ ranges, const int64_t* __restrict__ tprims, Params prm, Cam cam,
    float bg0, float bg1, float bg2, float jitter, float amin, float amax, float tmin, int S, bool color_uv,
    bool store, float* __restrict__ out, float* __restrict__ tfin, int* __restrict__ lastb,
    float* __restrict__ abuf, float* __restrict__ cbuf) {
    __shared__ Prim sp[BATCH];
    const int tile = blockIdx.x, pix = threadIdx.x;
    const int px = (tile % cam.ntx) * TILE + pix % TILE, py = (tile / cam.ntx) * TILE + pix / TILE;
    const bool valid = px < cam.W && py < cam.Hh;
    float dx, dy, dz;
    pixel_ray(cam, px, py, dx, dy, dz);
    const int64_t start = ranges[tile], end = ranges[tile + 1];
    float T = 1.f, acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    bool done = !valid;
    int last = 0;
    float h[HD];
    for (int64_t b0 = start; b0 < end; b0 += BATCH) {
        if (__syncthreads_count(!done) == 0) break;          // every pixel of the tile has stopped
        const int nb = (int)min((int64_t)BATCH, end - b0);
        for (int k = 0; k < nb; ++k) load_prim(sp[k], prm, tprims[b0 + k], threadIdx.x, NPIX, color_uv, true);
        __syncthreads();
        for (int k = 0; k < nb; ++k) {
            if (done) continue;
            const int64_t i = b0 + k;
            const Prim& P = sp[k];
            float ol[3], dl[3], t0, t1;
            float alpha = 0.f, cb0 = 0.f, cb1 = 0.f, cb2 = 0.f;
            if (ray_box(P, cam, dx, dy, dz, ol, dl, t0, t1)) {
                const float dt = (t1 - t0) / S;
                float tau = 0.f, den = 0.f, n0 = 0.f, n1 = 0.f, n2 = 0.f;
                for (int si = 0; si < S; ++si) {
                    const float t = t0 + (t1 - t0) * ((si + 0.5f + jitter) / S);
                    const float hu = (ol[0] + t * dl[0]) / (3.f * P.s[0]);
                    const float hv = (ol[1] + t * dl[1]) / (3.f * P.s[1]);
                    const float hw = (ol[2] + t * dl[2]) / (3.f * P.s[2]);
                    const float sigma = sample(P, hu, hv, hw, true, h).sigma;
                    tau += sigma * dt;
                    if (color_uv && sigma > 0.f) {        // colour head: density-weighted mean of h @ Wc
                        float d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
                        for (int j = 0; j < HD; ++j) {
                            d0 += h[j] * P.cw[j * 3]; d1 += h[j] * P.cw[j * 3 + 1]; d2 += h[j] * P.cw[j * 3 + 2];
                        }
                        den += sigma; n0 += sigma * d0; n1 += sigma * d1; n2 += sigma * d2;
                    }
                }
                if (den > 0.f) { cb0 = n0 / den; cb1 = n1 / den; cb2 = n2 / den; }
                alpha = fminf(1.f - expf(-tau), amax);
                if (!(alpha >= amin)) alpha = 0.f;            // 3DGS: skip alpha < 1/255
            }
            const float test_T = T * (1.f - alpha);
            if (alpha > 0.f && test_T < tmin) { done = true; continue; }   // 3DGS early stop
            if (alpha > 0.f) {
                const float w = T * alpha;
                acc0 += w * (P.col[0] + cb0); acc1 += w * (P.col[1] + cb1); acc2 += w * (P.col[2] + cb2);
                T = test_T;
                if (store) {
                    abuf[i * NPIX + pix] = alpha;
                    if (color_uv) {
                        float* cbo = cbuf + (i * NPIX + pix) * 3;
                        cbo[0] = cb0; cbo[1] = cb1; cbo[2] = cb2;
                    }
                }
            }
            last = (int)(i - start + 1);
        }
        __syncthreads();
    }
    if (valid) {
        const int off = py * cam.W + px, plane = cam.W * cam.Hh;
        out[off] = acc0 + T * bg0;
        out[plane + off] = acc1 + T * bg1;
        out[2 * plane + off] = acc2 + T * bg2;
        tfin[off] = T;
        lastb[off] = last;
    }
}

// ---------------------------------------------------------------------- backward 1: dL/dtau per pair
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(NPIX) dtau_kernel(
    const int64_t* __restrict__ ranges, const int64_t* __restrict__ tprims, const float* __restrict__ gout,
    const float* __restrict__ tfin, const int* __restrict__ lastb, float* __restrict__ abuf,
    float* __restrict__ cbuf, const float* __restrict__ col, float* __restrict__ gcol, Cam cam,
    float bg0, float bg1, float bg2, float amax, bool color_uv) {
    __shared__ int nmax;
    const int tile = blockIdx.x, pix = threadIdx.x;
    const int px = (tile % cam.ntx) * TILE + pix % TILE, py = (tile / cam.ntx) * TILE + pix / TILE;
    const bool valid = px < cam.W && py < cam.Hh;
    const int off = py * cam.W + px, plane = cam.W * cam.Hh;
    const int64_t start = ranges[tile];
    const float g0 = valid ? gout[off] : 0.f, g1 = valid ? gout[plane + off] : 0.f,
                g2 = valid ? gout[2 * plane + off] : 0.f;
    const float T_fin = valid ? tfin[off] : 1.f;
    const int last = valid ? lastb[off] : 0;
    if (threadIdx.x == 0) nmax = 0;
    __syncthreads();
    atomicMax(&nmax, last);
    __syncthreads();
    const int n = nmax;                      // entries at or after every pixel's stop have alpha = 0
    const float bg_dot = bg0 * g0 + bg1 * g1 + bg2 * g2;
    float T = T_fin, ar0 = 0.f, ar1 = 0.f, ar2 = 0.f, la = 0.f, lc0 = 0.f, lc1 = 0.f, lc2 = 0.f;
    for (int j = n - 1; j >= 0; --j) {
        const int64_t i = start + j;
        const float alpha = valid ? abuf[i * NPIX + pix] : 0.f;
        const int64_t pid = tprims[i];
        float wg0 = 0.f, wg1 = 0.f, wg2 = 0.f;
        if (alpha > 0.f) {
            float c0 = col[pid * 3], c1 = col[pid * 3 + 1], c2 = col[pid * 3 + 2];
            float* cbo = cbuf + (i * NPIX + pix) * 3;
            if (color_uv) { c0 += cbo[0]; c1 += cbo[1]; c2 += cbo[2]; }
            // 3DGS: recover this layer's transmittance from the final one; colour accumulated behind it
            T = T / (1.f - alpha);
            ar0 = la * lc0 + (1.f - la) * ar0;
            ar1 = la * lc1 + (1.f - la) * ar1;
            ar2 = la * lc2 + (1.f - la) * ar2;
            const float dalpha = ((c0 - ar0) * g0 + (c1 - ar1) * g1 + (c2 - ar2) * g2) * T
                                 - T_fin / (1.f - alpha) * bg_dot;
            const float wcol = alpha * T;
            wg0 = wcol * g0; wg1 = wcol * g1; wg2 = wcol * g2;
            la = alpha; lc0 = c0; lc1 = c1; lc2 = c2;
            // alpha = min(amax, 1 - exp(-tau)): d alpha / d tau = 1 - alpha below the clamp, else 0
            abuf[i * NPIX + pix] = alpha < amax ? dalpha * (1.f - alpha) : 0.f;
            if (color_uv) { cbo[0] = wg0; cbo[1] = wg1; cbo[2] = wg2; }      // dL/d(pair colour)
        }
        wg0 = warp_sum(wg0); wg1 = warp_sum(wg1); wg2 = warp_sum(wg2);
        if ((threadIdx.x & 31) == 0 && (wg0 != 0.f || wg1 != 0.f || wg2 != 0.f)) {
            atomicAdd(gcol + pid * 3, wg0); atomicAdd(gcol + pid * 3 + 1, wg1); atomicAdd(gcol + pid * 3 + 2, wg2);
        }
    }
}

// ------------------------------------------------------- backward 2: per-primitive parameter gradients
__global__ void __launch_bounds__(NT) pgrad_kernel(
    const int64_t* __restrict__ chunk_prim, const int64_t* __restrict__ chunk_start,
    const int64_t* __restrict__ chunk_end, const int* __restrict__ pair_tile, const int* __restrict__ pair_pix,
    const float* __restrict__ pair_dtau, const float* __restrict__ pair_gc, Params prm, Grads gr, Cam cam,
    float jitter, int S, bool color_uv) {
    __shared__ Prim P;
    __shared__ __align__(16) float sh_h[NT][HD];
    __shared__ __align__(16) float sh_gl[NT][KB];
    __shared__ float sh_gz[NT][HD], sh_u[NT], sh_v[NT], sh_gd[NT][3];
    __shared__ float red[NT / 32][17];
    const int tid = threadIdx.x;
    const int64_t pid = chunk_prim[blockIdx.x], a_ = chunk_start[blockIdx.x], b_ = chunk_end[blockIdx.x];
    load_prim(P, prm, pid, tid, NT, color_uv, true);
    __syncthreads();
    // this thread's share of the network-parameter gradients: 2 x 4 blocks b = tid + NT i of dL/dA (rows
    // 2 jj, 2 jj + 1, columns 4 kq .. 4 kq + 3 with jj = b / (K/4), kq = b % (K/4)), and outputs tid + NT i of
    // the other NEXTRA (c, w1u, w1v, b1, cw)
    float oA[NBI][8], oE[NEI];
#pragma unroll
    for (int i = 0; i < NBI; ++i)
#pragma unroll
        for (int m = 0; m < 8; ++m) oA[i][m] = 0.f;
#pragma unroll
    for (int i = 0; i < NEI; ++i) oE[i] = 0.f;
    float sc[17];                            // mu (3), R (9, row-major), s (3), rho, beta
#pragma unroll
    for (int q = 0; q < 17; ++q) sc[q] = 0.f;
    float h[HD], gz[HD];
    for (int64_t r0 = a_; r0 < b_; r0 += NT) {
        const int64_t r = r0 + tid;
        const bool rv = r < b_;
        const int nrows = (int)min((int64_t)NT, b_ - r0);
        int tile = 0, pix = 0;
        float dtau = 0.f, gc0 = 0.f, gc1 = 0.f, gc2 = 0.f;
        if (rv) {
            tile = pair_tile[r]; pix = pair_pix[r]; dtau = pair_dtau[r];
            if (color_uv) { gc0 = pair_gc[r * 3]; gc1 = pair_gc[r * 3 + 1]; gc2 = pair_gc[r * 3 + 2]; }
        }
        const int px = (tile % cam.ntx) * TILE + pix % TILE, py = (tile / cam.ntx) * TILE + pix / TILE;
        float dx, dy, dz;
        pixel_ray(cam, px, py, dx, dy, dz);
        float ol[3], dl[3], t0, t1;
        const bool used = ray_box(P, cam, dx, dy, dz, ol, dl, t0, t1) && rv;
        const float dt = (t1 - t0) / S;
        // colour head: first pass for the mean cbar = sum sigma dc / sum sigma
        float den = 1.f, cm0 = 0.f, cm1 = 0.f, cm2 = 0.f;
        if (color_uv) {
            float sden = 0.f;
            for (int si = 0; si < S; ++si) {
                const float t = t0 + (t1 - t0) * ((si + 0.5f + jitter) / S);
                const float sigma = sample(P, (ol[0] + t * dl[0]) / (3.f * P.s[0]), (ol[1] + t * dl[1]) / (3.f * P.s[1]),
                                           (ol[2] + t * dl[2]) / (3.f * P.s[2]), used, h).sigma;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
                for (int j = 0; j < HD; ++j) {
                    d0 += h[j] * P.cw[j * 3]; d1 += h[j] * P.cw[j * 3 + 1]; d2 += h[j] * P.cw[j * 3 + 2];
                }
                sden += sigma; cm0 += sigma * d0; cm1 += sigma * d1; cm2 += sigma * d2;
            }
            den = sden > 0.f ? sden : 1.f;
            cm0 /= den; cm1 /= den; cm2 /= den;
        }
        for (int si = 0; si < S; ++si) {
            const float t = t0 + (t1 - t0) * ((si + 0.5f + jitter) / S);
            const float hu = (ol[0] + t * dl[0]) / (3.f * P.s[0]);
            const float hv = (ol[1] + t * dl[1]) / (3.f * P.s[1]);
            const float hw = (ol[2] + t * dl[2]) / (3.f * P.s[2]);
            const Smp sm = sample(P, hu, hv, hw, used, h);
            const float g = sm.g, a = sm.a, p = sm.p, cell = sm.cell, sigma = sm.sigma;
            const int j0 = sm.j0;
            // B7-B6: sigma = rho g p / cell; sigma enters tau and (colour head) the weights sigma / den
            float gsig = dtau * dt, gd0 = 0.f, gd1 = 0.f, gd2 = 0.f;
            if (color_uv) {
                float d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
                for (int j = 0; j < HD; ++j) {
                    d0 += h[j] * P.cw[j * 3]; d1 += h[j] * P.cw[j * 3 + 1]; d2 += h[j] * P.cw[j * 3 + 2];
                }
                gsig += (gc0 * (d0 - cm0) + gc1 * (d1 - cm1) + gc2 * (d2 - cm2)) / den;
                const float wgt = sigma / den;
                gd0 = wgt * gc0; gd1 = wgt * gc1; gd2 = wgt * gc2;
            }
            if (!sm.inside) gsig = 0.f;
            sc[15] += gsig * g * p / cell;
            const float gg = gsig * P.rho * p / cell, gp = gsig * P.rho * g / cell;
            sc[14] += -gsig * sigma / P.s[2];
            const float ghw = fabsf(hw) < 1.f ? gp * (sm.P1 - sm.P0) * (0.5f * (KB - 1)) : 0.f;
            // B3: dL/dh from the colour head (h @ Wc) ...
#pragma unroll
            for (int j = 0; j < HD; ++j)
                gz[j] = color_uv ? gd0 * P.cw[j * 3] + gd1 * P.cw[j * 3 + 1] + gd2 * P.cw[j * 3 + 2] : 0.f;
            // B5-B4: dL/dlogits gl_k = P_k (gP_k - sum P gP); gP is nonzero only at bins j0, j0 + 1, and
            // sum P gP = gp p. The logits are recomputed (not stored); gl goes to shared memory for the
            // reduction below, and B3: dL/dh += gl A^T. Skipped when the sample has no gradient (gp = 0).
            if (gp != 0.f) {
                const float4* AT4 = reinterpret_cast<const float4*>(P.A);
                const float gpp = gp * p, g0 = gp * (1.f - a), g1 = gp * a;
#pragma unroll 4
                for (int k = 0; k < KB; ++k) {
                    const float Pk = expf(logit(P, h, k) - sm.m) * sm.inv;
                    const float glk = Pk * ((k == j0 ? g0 : 0.f) + (k == j0 + 1 ? g1 : 0.f) - gpp);
                    sh_gl[tid][k] = glk;
#pragma unroll
                    for (int q = 0; q < HD / 4; ++q) {
                        const float4 a4 = AT4[k * (HD / 4) + q];
                        gz[4 * q] += glk * a4.x; gz[4 * q + 1] += glk * a4.y;
                        gz[4 * q + 2] += glk * a4.z; gz[4 * q + 3] += glk * a4.w;
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < KB; ++k) sh_gl[tid][k] = 0.f;
            }
            // B2: h = tanh(W1 (u, v) + b1)
            float ghu, ghv;
            if (!gr.beta) {       // Gaussian profile
                ghu = -9.f * hu * g * gg; ghv = -9.f * hv * g * gg;
            } else if (g * gg != 0.f) {   // dg/dr2 = -4.5 g (beta / 2) e / r2 (0 below the clamp); dg/dbeta = -4.5 g e ln(r2) / 2
                // Only when the weight g gg is nonzero: on padding rows and rays that miss the box a sample can
                // lie ~1e8 box widths out, where e = r^beta overflows to inf and 0 * inf would give NaN.
                const float r2 = hu * hu + hv * hv, r2c = fmaxf(r2, 1e-12f), lr = logf(r2c);
                const float e = expf(0.5f * P.beta * lr);
                const float gr2 = r2 >= 1e-12f ? -4.5f * g * gg * 0.5f * P.beta * e / r2c : 0.f;
                ghu = 2.f * hu * gr2; ghv = 2.f * hv * gr2;
                sc[16] += -4.5f * g * gg * e * 0.5f * lr;
            } else {
                ghu = 0.f; ghv = 0.f;
            }
#pragma unroll
            for (int j = 0; j < HD; ++j) {
                gz[j] *= 1.f - h[j] * h[j];
                ghu += gz[j] * P.w1u[j];
                ghv += gz[j] * P.w1v[j];
            }
            // B1: local normalised coords -> centre, rotation, scales (the sample point is a constant)
            const float gl0 = ghu / (3.f * P.s[0]), gl1 = ghv / (3.f * P.s[1]), gl2 = ghw / (3.f * P.s[2]);
            sc[12] += -ghu * hu / P.s[0];
            sc[13] += -ghv * hv / P.s[1];
            sc[14] += -ghw * hw / P.s[2];
            const float dw[3] = {cam.cx + t * dx - P.mu[0], cam.cy + t * dy - P.mu[1], cam.cz + t * dz - P.mu[2]};
            const float glv[3] = {gl0, gl1, gl2};
#pragma unroll
            for (int aa = 0; aa < 3; ++aa) {
#pragma unroll
                for (int bb = 0; bb < 3; ++bb) sc[3 + aa * 3 + bb] += dw[aa] * glv[bb];
                sc[aa] += -(P.R[aa * 3] * gl0 + P.R[aa * 3 + 1] * gl1 + P.R[aa * 3 + 2] * gl2);
            }
            // network-parameter gradients are outer products summed over the chunk's pairs: stage the
            // per-pair factors in shared memory, then each thread reduces its own outputs over the rows
            const float msk = used ? 1.f : 0.f;
#pragma unroll
            for (int j = 0; j < HD; ++j) { sh_h[tid][j] = h[j] * msk; sh_gz[tid][j] = gz[j] * msk; }
            sh_u[tid] = hu * msk; sh_v[tid] = hv * msk;
            sh_gd[tid][0] = gd0 * msk; sh_gd[tid][1] = gd1 * msk; sh_gd[tid][2] = gd2 * msk;
            __syncthreads();
            // dL/dA += h^T gl: register-tiled, 8 multiply-adds per two (vector) shared-memory loads
#pragma unroll
            for (int i = 0; i < NBI; ++i) {
                const int b = tid + NT * i;
                if (b >= NBLK) break;
                const int jj = b / (KB / 4), kq = b % (KB / 4);
                float* o8 = oA[i];
                for (int row = 0; row < nrows; ++row) {
                    const float2 h2 = *reinterpret_cast<const float2*>(&sh_h[row][2 * jj]);
                    const float4 g4 = *reinterpret_cast<const float4*>(&sh_gl[row][4 * kq]);
                    o8[0] += h2.x * g4.x; o8[1] += h2.x * g4.y; o8[2] += h2.x * g4.z; o8[3] += h2.x * g4.w;
                    o8[4] += h2.y * g4.x; o8[5] += h2.y * g4.y; o8[6] += h2.y * g4.z; o8[7] += h2.y * g4.w;
                }
            }
#pragma unroll
            for (int m = 0; m < NEI; ++m) {
                const int o = tid + NT * m;
                float v = 0.f;
                if (o >= NEXTRA) {
                } else if (o < KB) {
                    for (int row = 0; row < nrows; ++row) v += sh_gl[row][o];
                } else if (o < KB + HD) {
                    for (int row = 0; row < nrows; ++row) v += sh_gz[row][o - KB] * sh_u[row];
                } else if (o < KB + 2 * HD) {
                    for (int row = 0; row < nrows; ++row) v += sh_gz[row][o - KB - HD] * sh_v[row];
                } else if (o < KB + 3 * HD) {
                    for (int row = 0; row < nrows; ++row) v += sh_gz[row][o - KB - 2 * HD];
                } else if (color_uv) {
                    const int q = o - KB - 3 * HD, j = q / 3, c = q % 3;
                    for (int row = 0; row < nrows; ++row) v += sh_h[row][j] * sh_gd[row][c];
                }
                oE[m] += v;
            }
            __syncthreads();
        }
    }
    // network parameters: one atomicAdd per output per chunk
#pragma unroll
    for (int i = 0; i < NBI; ++i) {
        const int b = tid + NT * i;
        if (b >= NBLK) break;
        const int jj = b / (KB / 4), kq = b % (KB / 4);
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (oA[i][m] != 0.f)
                atomicAdd(gr.A + pid * HD * KB + (2 * jj + m / 4) * KB + 4 * kq + m % 4, oA[i][m]);
    }
#pragma unroll
    for (int m = 0; m < NEI; ++m) {
        const int o = tid + NT * m;
        const float v = oE[m];
        if (o >= NEXTRA || v == 0.f) continue;
        if (o < KB) atomicAdd(gr.c + pid * KB + o, v);
        else if (o < KB + HD) atomicAdd(gr.w1 + pid * 2 * HD + (o - KB), v);
        else if (o < KB + 2 * HD) atomicAdd(gr.w1 + pid * 2 * HD + HD + (o - KB - HD), v);
        else if (o < KB + 3 * HD) atomicAdd(gr.b1 + pid * HD + (o - KB - 2 * HD), v);
        else if (color_uv) atomicAdd(gr.cw + pid * HD * 3 + (o - KB - 3 * HD), v);
    }
    // geometry, opacity and profile exponent: block reduction of the 17 per-thread sums
#pragma unroll
    for (int q = 0; q < 17; ++q) {
        const float v = warp_sum(sc[q]);
        if ((tid & 31) == 0) red[tid >> 5][q] = v;
    }
    __syncthreads();
    if (tid < 17) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NT / 32; ++w) v += red[w][tid];
        float* dst = tid < 3 ? gr.mu + pid * 3 + tid
                   : tid < 12 ? gr.R + pid * 9 + (tid - 3)
                   : tid < 15 ? gr.s + pid * 3 + (tid - 12)
                   : tid < 16 ? gr.rho + pid
                   : (gr.beta ? gr.beta + pid : nullptr);
        if (v != 0.f && dst) atomicAdd(dst, v);
    }
}

// ------------------------------------------------------------------------------------- host side
static Cam make_cam(const std::vector<double>& c, int64_t W, int64_t Hh, int64_t ntx) {
    TORCH_CHECK(c.size() == 14, "cam: cx, cy, cz, C (9), fx, fy");
    Cam cam;
    cam.cx = (float)c[0]; cam.cy = (float)c[1]; cam.cz = (float)c[2];
    for (int q = 0; q < 9; ++q) cam.C[q] = (float)c[3 + q];
    cam.fx = (float)c[12]; cam.fy = (float)c[13];
    cam.W = (int)W; cam.Hh = (int)Hh; cam.ntx = (int)ntx;
    return cam;
}

static Params make_params(const std::vector<torch::Tensor>& p) {
    TORCH_CHECK(p.size() == 11, "params: mu, R, s, rho, w1, b1, A, c, color, cw, beta (empty: Gaussian)");
    for (const auto& t : p) TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat);
    TORCH_CHECK(p[6].size(1) == HD && p[6].size(2) == KB, "built for another hidden width / number of depth bins");
    return Params{p[0].data_ptr<float>(), p[1].data_ptr<float>(), p[2].data_ptr<float>(), p[3].data_ptr<float>(),
                  p[4].data_ptr<float>(), p[5].data_ptr<float>(), p[6].data_ptr<float>(), p[7].data_ptr<float>(),
                  p[8].data_ptr<float>(), p[9].data_ptr<float>(),
                  p[10].numel() ? p[10].data_ptr<float>() : nullptr};
}

std::vector<torch::Tensor> fwd(torch::Tensor ranges, torch::Tensor tprims, std::vector<torch::Tensor> params,
                               std::vector<double> cam_v, int64_t W, int64_t Hh, int64_t ntx, int64_t nty,
                               std::vector<double> bg, double jitter, double amin, double amax, double tmin,
                               int64_t S, bool color_uv, bool store) {
    const Cam cam = make_cam(cam_v, W, Hh, ntx);
    const Params prm = make_params(params);
    auto fopt = params[0].options();
    const int64_t entries = tprims.size(0);
    auto out = torch::empty({3, Hh, W}, fopt);
    auto tfin = torch::empty({Hh, W}, fopt);
    auto last = torch::empty({Hh, W}, fopt.dtype(torch::kInt32));
    auto abuf = torch::zeros({store ? entries * NPIX : 1}, fopt);
    auto cbuf = torch::zeros({(store && color_uv) ? entries * NPIX * 3 : 1}, fopt);
    const int ntiles = (int)(ntx * nty);
    if (ntiles > 0)
        fwd_kernel<<<ntiles, NPIX, 0, at::cuda::getCurrentCUDAStream()>>>(
            ranges.data_ptr<int64_t>(), tprims.data_ptr<int64_t>(), prm, cam, (float)bg[0], (float)bg[1],
            (float)bg[2], (float)jitter, (float)amin, (float)amax, (float)tmin, (int)S, color_uv, store,
            out.data_ptr<float>(), tfin.data_ptr<float>(), last.data_ptr<int>(), abuf.data_ptr<float>(),
            cbuf.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, tfin, last, abuf, cbuf};
}

void dtau(torch::Tensor ranges, torch::Tensor tprims, torch::Tensor gout, torch::Tensor tfin, torch::Tensor last,
          torch::Tensor abuf, torch::Tensor cbuf, torch::Tensor col, torch::Tensor gcol, std::vector<double> cam_v,
          int64_t W, int64_t Hh, int64_t ntx, int64_t nty, std::vector<double> bg, double amax, bool color_uv) {
    const Cam cam = make_cam(cam_v, W, Hh, ntx);
    const int ntiles = (int)(ntx * nty);
    if (ntiles > 0)
        dtau_kernel<<<ntiles, NPIX, 0, at::cuda::getCurrentCUDAStream()>>>(
            ranges.data_ptr<int64_t>(), tprims.data_ptr<int64_t>(), gout.data_ptr<float>(), tfin.data_ptr<float>(),
            last.data_ptr<int>(), abuf.data_ptr<float>(), cbuf.data_ptr<float>(), col.data_ptr<float>(),
            gcol.data_ptr<float>(), cam, (float)bg[0], (float)bg[1], (float)bg[2], (float)amax, color_uv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pgrad(torch::Tensor chunk_prim, torch::Tensor chunk_start, torch::Tensor chunk_end, torch::Tensor pair_tile,
           torch::Tensor pair_pix, torch::Tensor pair_dtau, torch::Tensor pair_gc, std::vector<torch::Tensor> params,
           std::vector<torch::Tensor> grads, std::vector<double> cam_v, int64_t W, int64_t Hh, int64_t ntx,
           double jitter, int64_t S, bool color_uv) {
    const Cam cam = make_cam(cam_v, W, Hh, ntx);
    const Params prm = make_params(params);
    TORCH_CHECK(grads.size() == 10, "grads: mu, R, s, rho, w1, b1, A, c, cw, beta");
    Grads gr{grads[0].data_ptr<float>(), grads[1].data_ptr<float>(), grads[2].data_ptr<float>(),
             grads[3].data_ptr<float>(), grads[4].data_ptr<float>(), grads[5].data_ptr<float>(),
             grads[6].data_ptr<float>(), grads[7].data_ptr<float>(), grads[8].data_ptr<float>(),
             grads[9].numel() ? grads[9].data_ptr<float>() : nullptr};
    const int nch = (int)chunk_prim.size(0);
    if (nch > 0)
        pgrad_kernel<<<nch, NT, 0, at::cuda::getCurrentCUDAStream()>>>(
            chunk_prim.data_ptr<int64_t>(), chunk_start.data_ptr<int64_t>(), chunk_end.data_ptr<int64_t>(),
            pair_tile.data_ptr<int>(), pair_pix.data_ptr<int>(), pair_dtau.data_ptr<float>(),
            pair_gc.data_ptr<float>(), prm, gr, cam, (float)jitter, (int)S, color_uv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
