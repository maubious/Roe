// optim.cu — AdamW, ShrinkPerturb, Net, and NorMuon kernels & host drivers.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#include "cache.h"
#include "nn.cuh"

__global__ void k_to_act(const float* x, act_t* y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2act(x[i]);
}

__global__ void k_sumsq_part(const float* g, long n, float* part, int* step) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *step += 1;
    float s = 0.0f;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
        s += g[i] * g[i];
    s = warp_sum(s);
    __shared__ float sh[NN_BLOCK / WARP_SIZE];
    int w = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) sh[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < NN_BLOCK / WARP_SIZE; i++) t += sh[i];
        part[blockIdx.x] = t;
    }
}

__device__ __forceinline__ float shrink_perturb(const ShrinkPerturb& sp, float a, uint32_t t, long i) {
    float w0 = sp.c[i];
    if (sp.u[i] != 0.0f) w0 += sp.u[i] * (2.0f * uniform01(sp.key, t, (uint32_t)i) - 1.0f);
    else if (sp.s[i] != 0.0f) w0 += sp.s[i] * normal01(sp.key, t, (uint32_t)i);
    float d = __fmul_rn(sp.beta, w0 - a), r = __fadd_rn(a, d);
    float bb = r - a, e = (a - (r - bb)) + (d - bb);
    if (e != 0.0f) {
        float nb = nextafterf(r, e > 0.0f ? INFINITY : -INFINITY);
        if (uniform01(pcg_hash(sp.key + 1u), t, (uint32_t)i) < e / (nb - r)) r = nb;
    }
    return r;
}

__global__ void k_adam(float* w, act_t* wa, const float* g, float* m, float* v, long n,
                       const float* sumsq_part, const float* lr_ptr, const int* step, float beta1,
                       float beta2, float eps, float max_norm,
                       const unsigned char* mask, float wd, float out_mult, ShrinkPerturb sp) {
    __shared__ float total;
    if (threadIdx.x < WARP_SIZE) {
        float s = 0.0f;
        for (int k = threadIdx.x; k < SUMSQ_BLOCKS; k += WARP_SIZE) s += sumsq_part[k];
        s = warp_sum(s);
        if (threadIdx.x == 0) total = s;
    }
    __syncthreads();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int t = *step;
    if (i >= n || (mask && mask[i] == 1)) return;
    float norm = sqrtf(total);
    float clip = (max_norm > 0.0f && norm > max_norm) ? max_norm / (norm + 1e-6f) : 1.0f;
    float gi = g[i] * clip;
    assert(isfinite(gi));
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    float lr = *lr_ptr * (mask && mask[i] == 2 ? out_mult : 1.0f);
    float u = (mi / bc1) / (sqrtf(vi / bc2) + eps);
    float wi = w[i] - lr * (u + (u * w[i] > 0.0f ? wd * w[i] : 0.0f));
    if (sp.beta != 0.0f) wi = shrink_perturb(sp, wi, (uint32_t)t, i);
    w[i] = wi;
    wa[i] = f2act(wi);
}

// ------------------------------------------------------------ NorMuon kernels
__global__ void k_nm_gather(float max_norm, float mu, const NmMat* mats, float* X, float* fro) {
    __shared__ float total;
    __shared__ float sh[NN_BLOCK / WARP_SIZE];
    NmMat mt = mats[blockIdx.y];
    if (threadIdx.x < WARP_SIZE) {
        float s = 0.0f;
        for (int k = threadIdx.x; k < SUMSQ_BLOCKS; k += WARP_SIZE) s += mt.sumsq[k];
        s = warp_sum(s);
        if (threadIdx.x == 0) total = s;
    }
    __syncthreads();
    float norm = sqrtf(total);
    float clip = (max_norm > 0.0f && norm > max_norm) ? max_norm / (norm + 1e-6f) : 1.0f;
    long rc = (long)mt.R * mt.C;
    float ss = 0.0f;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < rc; i += (long)gridDim.x * blockDim.x) {
        float gi = mt.g[i] * clip;
        assert(isfinite(gi));
        float mi = mu * mt.m[i] + gi;
        mt.m[i] = mi;
        float u = gi + mu * mi;
        X[mt.xoff + i] = u;
        float us = u * NM_FRO_SCALE;
        ss += us * us;
    }
    ss = warp_sum(ss);
    int w = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) sh[w] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < NN_BLOCK / WARP_SIZE; k++) t += sh[k];
        fro[blockIdx.y * NM_FRO_BLOCKS + blockIdx.x] = t;
    }
}

__global__ void k_nm_scale(const float* X, ns_t* hX, const NmMat* mats, const float* fro) {
    __shared__ float inv;
    NmMat mt = mats[blockIdx.y];
    if (threadIdx.x < WARP_SIZE) {
        float s = 0.0f;
        for (int k = threadIdx.x; k < NM_FRO_BLOCKS; k += WARP_SIZE) s += fro[blockIdx.y * NM_FRO_BLOCKS + k];
        s = warp_sum(s);
        if (threadIdx.x == 0) inv = s > NM_FRO_MIN ? rsqrtf(s) * NM_FRO_SCALE : 0.0f;
    }
    __syncthreads();
    int M = mt.M, K = mt.tall ? mt.R : mt.C;
    long hrc = (long)mt.M8 * mt.K8;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < hrc; i += (long)gridDim.x * blockDim.x) {
        int r = (int)(i / mt.K8), c = (int)(i % mt.K8);
        float v = 0.0f;
        if (r < M && c < K) {
            long src = mt.tall ? (long)c * mt.C + r : (long)r * mt.C + c;
            v = X[mt.xoff + src] * inv;
        }
        hX[mt.hxoff + i] = f2ns(v);
    }
}

__global__ void k_nm_rows(const ns_t* O, const NmMat* mats, float beta2, float eps, float* rowsq) {
    NmMat mt = mats[blockIdx.y];
    int r = blockIdx.x;
    if (r >= mt.R) return;
    const ns_t* o = O + mt.hxoff;
    float s = 0.0f;
    for (int c = threadIdx.x; c < mt.C; c += blockDim.x) {
        float v = ns2f(o[mt.tall ? (long)c * mt.K8 + r : (long)r * mt.K8 + c]);
        s += v * v;
    }
    __shared__ float sh[NN_BLOCK / WARP_SIZE];
    s = warp_sum(s);
    int w = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) sh[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < NN_BLOCK / WARP_SIZE; k++) t += sh[k];
        float* vr = mt.v + r;
        float mom = beta2 * *vr + (1.0f - beta2) * (t / mt.C);
        *vr = mom;
        float f = 1.0f / (sqrtf(mom) + eps);
        rowsq[2 * (mt.roff + r)] = t * f * f;
        rowsq[2 * (mt.roff + r) + 1] = f;
    }
}

__global__ void k_nm_apply(const ns_t* O, const NmMat* mats, const float* rowsq, float wd) {
    __shared__ float factor;
    NmMat mt = mats[blockIdx.y];
    long rc = (long)mt.R * mt.C;
    if (threadIdx.x < WARP_SIZE) {
        float s = 0.0f;
        for (int r = threadIdx.x; r < mt.R; r += WARP_SIZE) s += rowsq[2 * (mt.roff + r)];
        s = warp_sum(s);
        if (threadIdx.x == 0) factor = s > 0.0f ? NM_RMS * sqrtf((float)rc / s) : 0.0f;
    }
    __syncthreads();
    float lr = *mt.lr;
    uint32_t t = mt.sp.beta != 0.0f ? (uint32_t)*mt.step : 0u;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < rc; i += (long)gridDim.x * blockDim.x) {
        uint32_t r = (uint32_t)i / (uint32_t)mt.C, c = (uint32_t)i % (uint32_t)mt.C;
        float f = rowsq[2 * (mt.roff + r) + 1];
        long oi = mt.tall ? (long)c * mt.K8 + r : (long)r * mt.K8 + c;
        float u = factor * (ns2f(O[mt.hxoff + oi]) * f), w = mt.w[i];
        float wi = w - lr * (u + (u * w > 0.0f ? wd * w : 0.0f));
        if (mt.sp.beta != 0.0f) wi = shrink_perturb(mt.sp, wi, t, mt.sp_off + i);
        mt.w[i] = wi;
        mt.wa[i] = f2act(wi);
    }
}

#ifdef NM_USE_WMMA
#define NM_BK 32
#define NM_LD (NM_BK + 8)
#define NM_LDS (NM_BK + 4)

typedef __attribute__((ext_vector_type(16))) _Float16 nm_f16x16;
typedef __attribute__((ext_vector_type(8))) float nm_f32x8;

template <int BM, int NT>
__device__ __forceinline__ void ns_load_k(uint4* dst, const uint16_t* P, int r0, int k0, int R, int K, int tid) {
    constexpr int VPT = (BM * (NM_BK / 8)) / NT;
#pragma unroll
    for (int p = 0; p < VPT; p++) {
        int idx = tid + p * NT;
        int gr = r0 + (idx >> 2), gk = k0 + ((idx & 3) << 3);
        dst[p] = (gr < R && gk < K) ? *(const uint4*)(P + (long)gr * K + gk) : make_uint4(0, 0, 0, 0);
    }
}

template <int BM, int NT>
__device__ __forceinline__ void ns_store_k(uint16_t (*S)[NM_LD], const uint4* src, int tid) {
    constexpr int VPT = (BM * (NM_BK / 8)) / NT;
#pragma unroll
    for (int p = 0; p < VPT; p++) {
        int idx = tid + p * NT;
        *(uint4*)&S[idx >> 2][(idx & 3) << 3] = src[p];
    }
}

template <int BM, int NT>
__device__ __forceinline__ void ns_load_n(uint4* dst, const uint16_t* S, int p0, int n0, int M, int K, int tid) {
    constexpr int VPT = (NM_BK * (BM / 8)) / NT;
    constexpr int N8 = BM / 8;
#pragma unroll
    for (int p = 0; p < VPT; p++) {
        int idx = tid + p * NT;
        int gp = p0 + idx / N8, gn = n0 + (idx % N8) * 8;
        dst[p] = (gp < M && gn < K) ? *(const uint4*)(S + (long)gp * K + gn) : make_uint4(0, 0, 0, 0);
    }
}

template <int BM, int NT>
__device__ __forceinline__ void ns_store_n(uint16_t (*Ss)[NM_LDS], const uint4* src, int tid) {
    constexpr int VPT = (NM_BK * (BM / 8)) / NT;
    constexpr int N8 = BM / 8;
#pragma unroll
    for (int p = 0; p < VPT; p++) {
        int idx = tid + p * NT;
        int kp = idx / N8, nc = (idx % N8) * 8;
        const uint16_t* e = (const uint16_t*)&src[p];
#pragma unroll
        for (int j = 0; j < 8; j++) Ss[nc + j][kp] = e[j];
    }
}

template <int BM, int NW>
__global__ __launch_bounds__(NW * 32) void k_nm_sym(const NmMat* mats, const NsTask* tasks,
                                                    const ns_t* Pbuf, const ns_t* Qbuf, ns_t* Dbuf,
                                                    float alpha, float beta) {
    constexpr int NT = NW * 32;
    constexpr int VPT = (BM * (NM_BK / 8)) / NT;
    constexpr int NB = NW > 1 ? 2 : 1;
    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint16_t As[NB][BM][NM_LD];
            uint16_t Bs[NB][BM][NM_LD];
        } k;
        uint16_t Es[BM][BM + 8];
    } sm;
    NsTask tk = tasks[blockIdx.x];
    NmMat mt = mats[tk.mat];
    int M = mt.M8, K = beta == 0.0f ? mt.K8 : mt.M8;
    const uint16_t* P = (const uint16_t*)(Pbuf + (beta == 0.0f ? mt.hxoff : mt.aoff));
    const ns_t* Q = Qbuf + mt.aoff;
    ns_t* D = Dbuf + mt.aoff;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int m0 = tk.ti * BM, n0 = tk.tj * BM;
    int wm = (NW > 1 ? (warp >> 1) * 32 : 0), wn = (NW > 1 ? (warp & 1) * 32 : 0);
    bool diag = tk.ti == tk.tj;
    nm_f32x8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    uint4 va[VPT], vb[VPT];
    int buf = 0;
    if (K > 0) {
        ns_load_k<BM, NT>(va, P, m0, 0, M, K, tid);
        if (!diag) ns_load_k<BM, NT>(vb, P, n0, 0, M, K, tid);
        ns_store_k<BM, NT>(sm.k.As[0], va, tid);
        if (!diag) ns_store_k<BM, NT>(sm.k.Bs[0], vb, tid);
    }
    if constexpr (NW > 1) __syncthreads(); else __syncwarp();

    for (int k0 = 0; k0 < K; k0 += NM_BK) {
        bool more = k0 + NM_BK < K;
        if (more) {
            ns_load_k<BM, NT>(va, P, m0, k0 + NM_BK, M, K, tid);
            if (!diag) ns_load_k<BM, NT>(vb, P, n0, k0 + NM_BK, M, K, tid);
        }
        if (!(diag && NW > 1 && warp == 2)) {
            const uint16_t (*Ap)[NM_LD] = sm.k.As[buf];
            const uint16_t (*Bp)[NM_LD] = diag ? sm.k.As[buf] : sm.k.Bs[buf];
#pragma unroll
            for (int kk = 0; kk < NM_BK; kk += 16) {
                nm_f16x16 a[2], b[2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const uint16_t* ra = &Ap[wm + i * 16 + (lane & 15)][kk];
                    const uint16_t* rb = &Bp[wn + i * 16 + (lane & 15)][kk];
                    uint4 av[2] = {*(const uint4*)ra, *(const uint4*)(ra + 8)};
                    uint4 bv[2] = {*(const uint4*)rb, *(const uint4*)(rb + 8)};
                    memcpy(&a[i], av, sizeof(a[i]));
                    memcpy(&b[i], bv, sizeof(b[i]));
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++)
                        if (!(diag && wm == wn && i == 1 && j == 0))
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], acc[i][j]);
            }
        }
        if (more) {
            int nxt = NB > 1 ? (buf ^ 1) : 0;
            if constexpr (NB == 1) __syncwarp();
            ns_store_k<BM, NT>(sm.k.As[nxt], va, tid);
            if (!diag) ns_store_k<BM, NT>(sm.k.Bs[nxt], vb, tid);
            if constexpr (NW > 1) __syncthreads(); else __syncwarp();
            buf = nxt;
        }
    }
    if constexpr (NW > 1) __syncthreads(); else __syncwarp();

    if (!(diag && NW > 1 && warp == 2)) {
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                if (diag && wm == wn && i == 1 && j == 0) continue;
                int ln = wn + j * 16 + (lane & 15), gn = n0 + ln;
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    int lm = wm + i * 16 + 2 * e + (lane >> 4), gm = m0 + lm;
                    if (gm >= M || gn >= M || (diag && lm > ln)) continue;
                    float v = alpha * acc[i][j][e];
                    if (beta != 0.0f) v += beta * ns2f(Q[(long)gm * M + gn]);
                    ns_t hv = f2ns(v);
                    uint16_t raw;
                    memcpy(&raw, &hv, 2);
                    sm.Es[lm][ln] = raw;
                    if (diag && lm < ln) sm.Es[ln][lm] = raw;
                }
            }
    }
    if constexpr (NW > 1) __syncthreads(); else __syncwarp();

    constexpr int B8 = BM / 8;
    for (int idx = tid; idx < BM * B8; idx += NT) {
        int r = idx / B8, c = (idx % B8) * 8;
        int gr = m0 + r, gc = n0 + c;
        if (gr < M && gc < M) *(uint4*)(D + (long)gr * M + gc) = *(const uint4*)&sm.Es[r][c];
    }
    if (!diag) {
        for (int idx = tid; idx < BM * B8; idx += NT) {
            int r = idx / B8, c = (idx % B8) * 8;
            int gr = n0 + r, gc = m0 + c;
            alignas(16) uint16_t tv[8];
#pragma unroll
            for (int j = 0; j < 8; j++) tv[j] = sm.Es[c + j][r];
            if (gr < M && gc < M) *(uint4*)(D + (long)gr * M + gc) = *(const uint4*)tv;
        }
    }
}

template <int BM, int NW>
__global__ __launch_bounds__(NW * 32) void k_nm_upd(const NmMat* mats, const NsTask* tasks,
                                                    const ns_t* Wbuf, const ns_t* Sbuf, ns_t* Tbuf,
                                                    float a_coef) {
    constexpr int NT = NW * 32;
    constexpr int VPT = (BM * (NM_BK / 8)) / NT;
    constexpr int NB = NW > 1 ? 2 : 1;
    __shared__ __attribute__((aligned(16))) struct {
        uint16_t Ws[NB][BM][NM_LD];
        uint16_t Ss[NB][BM][NM_LDS];
    } sm;
    NsTask tk = tasks[blockIdx.x];
    NmMat mt = mats[tk.mat];
    int M = mt.M8, K = mt.K8;
    const uint16_t* W = (const uint16_t*)(Wbuf + mt.aoff);
    const ns_t* S = Sbuf + mt.hxoff;
    ns_t* T = Tbuf + mt.hxoff;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int m0 = tk.ti * BM, n0 = tk.tj * BM;
    int wm = (NW > 1 ? (warp >> 1) * 32 : 0), wn = (NW > 1 ? (warp & 1) * 32 : 0);
    nm_f32x8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    uint4 vw[VPT], vs[VPT];
    int buf = 0;
    if (M > 0) {
        ns_load_k<BM, NT>(vw, W, m0, 0, M, M, tid);
        ns_load_n<BM, NT>(vs, (const uint16_t*)S, 0, n0, M, K, tid);
        ns_store_k<BM, NT>(sm.Ws[0], vw, tid);
        ns_store_n<BM, NT>(sm.Ss[0], vs, tid);
    }
    if constexpr (NW > 1) __syncthreads(); else __syncwarp();

    for (int p0 = 0; p0 < M; p0 += NM_BK) {
        bool more = p0 + NM_BK < M;
        if (more) {
            ns_load_k<BM, NT>(vw, W, m0, p0 + NM_BK, M, M, tid);
            ns_load_n<BM, NT>(vs, (const uint16_t*)S, p0 + NM_BK, n0, M, K, tid);
        }
#pragma unroll
        for (int kk = 0; kk < NM_BK; kk += 16) {
            nm_f16x16 a[2], b[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint16_t* ra = &sm.Ws[buf][wm + i * 16 + (lane & 15)][kk];
                const uint2* rb = (const uint2*)&sm.Ss[buf][wn + i * 16 + (lane & 15)][kk];
                uint4 av[2] = {*(const uint4*)ra, *(const uint4*)(ra + 8)};
                uint2 bv[4] = {rb[0], rb[1], rb[2], rb[3]};
                memcpy(&a[i], av, sizeof(a[i]));
                memcpy(&b[i], bv, sizeof(b[i]));
            }
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 2; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], acc[i][j]);
        }
        if (more) {
            int nxt = NB > 1 ? (buf ^ 1) : 0;
            if constexpr (NB == 1) __syncwarp();
            ns_store_k<BM, NT>(sm.Ws[nxt], vw, tid);
            ns_store_n<BM, NT>(sm.Ss[nxt], vs, tid);
            if constexpr (NW > 1) __syncthreads(); else __syncwarp();
            buf = nxt;
        }
    }

#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int gn = n0 + wn + j * 16 + (lane & 15);
            if (gn >= K) continue;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                int gm = m0 + wm + i * 16 + 2 * e + (lane >> 4);
                if (gm < M) {
                    long idx = (long)gm * K + gn;
                    T[idx] = f2ns(acc[i][j][e] + a_coef * ns2f(S[idx]));
                }
            }
        }
}

void nm_newton_schulz(NorMuon* nm, gpuStream_t st, GemmLane*) {
    if (nm->nmat == 0) return;
    for (int it = 0; it < NM_ITERS; it++) {
        float a = NM_COEFFS[it][0], b = NM_COEFFS[it][1], c = NM_COEFFS[it][2];
        ns_t* S = it & 1 ? nm->hY : nm->hX;
        ns_t* T = it & 1 ? nm->hX : nm->hY;
        if (nm->sym64) {
            k_nm_sym<64, 4><<<nm->nsym, 128, 0, st>>>(nm->d_mats, nm->sym_tasks, S, nm->hA, nm->hA, 1.0f, 0.0f);
            k_nm_sym<64, 4><<<nm->nsym, 128, 0, st>>>(nm->d_mats, nm->sym_tasks, nm->hA, nm->hA, nm->hW, c, b);
        } else {
            k_nm_sym<32, 1><<<nm->nsym, 32, 0, st>>>(nm->d_mats, nm->sym_tasks, S, nm->hA, nm->hA, 1.0f, 0.0f);
            k_nm_sym<32, 1><<<nm->nsym, 32, 0, st>>>(nm->d_mats, nm->sym_tasks, nm->hA, nm->hA, nm->hW, c, b);
        }
        if (nm->upd64) k_nm_upd<64, 4><<<nm->nupd, 128, 0, st>>>(nm->d_mats, nm->upd_tasks, nm->hW, S, T, a);
        else k_nm_upd<32, 1><<<nm->nupd, 32, 0, st>>>(nm->d_mats, nm->upd_tasks, nm->hW, S, T, a);
    }
}
#else
static void nm_call_run(const NmCall* c, void* ws, gpuStream_t st, GemmLane* lane) {
    assert(lane != NULL && lane->lt != NULL);
    BLAS_CHECK(ltMatmul(lane->lt, c->desc, &c->alpha, c->A, c->la, c->B, c->lb, &c->beta, c->Cin, c->lc, c->D,
                        c->lc, &c->algo, ws, GEMM_WS_BYTES, st));
}

void nm_newton_schulz(NorMuon* nm, gpuStream_t st, GemmLane* lane) {
    for (int i = 0; i < nm->ncalls; i++) nm_call_run(&nm->calls[i], nm->ws, st, lane);
}

static ltLayout_t nm_layout(int rows, int cols, long ld, int batch, long stride) {
    ltLayout_t l;
    ltLayoutCreate(&l, LT_NS, rows, cols, ld);
    if (batch > 1) {
        int32_t bc = batch;
        int64_t st = stride;
        ltLayoutSet(l, LT_BATCH_COUNT, &bc, sizeof(bc));
        ltLayoutSet(l, LT_BATCH_STRIDE, &st, sizeof(st));
    }
    return l;
}

static void nm_call_add(NorMuon* nm, int ta, int tb, int m, int n, int k, const ns_t* A, long lda, long sa,
                        const ns_t* B, long ldb, long sb, const ns_t* Cin, ns_t* D, long ldc, long sc, int batch,
                        float alpha, float beta) {
    NmCall* c = &nm->calls[nm->ncalls++];
    memset(c, 0, sizeof(*c));
    if (ltDescCreate(&c->desc) != 0) {
        fprintf(stderr, "normuon: BLASLt descriptor creation failed\n");
        exit(1);
    }
    ltOp_t oa = ta ? LT_OP_T : LT_OP_N, ob = tb ? LT_OP_T : LT_OP_N;
    ltDescSet(c->desc, LT_TRANSA, &oa, sizeof(oa));
    ltDescSet(c->desc, LT_TRANSB, &ob, sizeof(ob));
    c->la = nm_layout(ta ? k : m, ta ? m : k, lda, batch, sa);
    c->lb = nm_layout(tb ? n : k, tb ? k : n, ldb, batch, sb);
    c->lc = nm_layout(m, n, ldc, batch, sc);
    c->A = A, c->B = B, c->Cin = Cin, c->D = D, c->alpha = alpha, c->beta = beta;
    int sig[7] = {ta, tb, m, n, k, batch, beta != 0.0f};
    memcpy(c->sig, sig, sizeof(sig));
}
#endif

NmMat* nm_add_matrix(NorMuon* nm, int R, int C) {
    assert(nm->nmat < NM_MAX);
    NmMat* mt = &nm->mats[nm->nmat++];
    memset(mt, 0, sizeof(*mt));
    mt->R = R, mt->C = C;
    mt->tall = R > C;
    mt->M = R < C ? R : C;
    int K = R < C ? C : R;
    mt->M8 = (mt->M + 7) & ~7;
    mt->K8 = (K + 7) & ~7;
    return mt;
}

void nm_finalize(NorMuon* nm, GemmLane* lane) {
    gemm_init();
    long xs = 0, hxs = 0, as = 0, rs = 0;
    for (int j = 0; j < nm->nmat; j++) {
        NmMat* mt = &nm->mats[j];
        mt->xoff = xs, mt->hxoff = hxs, mt->aoff = as, mt->roff = rs;
        long rc = (long)mt->R * mt->C;
        long hrc = (long)mt->M8 * mt->K8;
        xs += rc, hxs += hrc, as += (long)mt->M8 * mt->M8, rs += mt->R;
        if (rc > nm->max_rc) nm->max_rc = rc;
        if (hrc > nm->max_hrc) nm->max_hrc = hrc;
    }
    nm->x_total = xs;
    nm->hx_total = hxs;
    xs = xs ? xs : 1, hxs = hxs ? hxs : 1, as = as ? as : 1, rs = rs ? rs : 1;
    GPU_CHECK(gpuMalloc(&nm->X, sizeof(float) * xs));
    GPU_CHECK(gpuMalloc(&nm->hX, sizeof(ns_t) * hxs));
    GPU_CHECK(gpuMalloc(&nm->hY, sizeof(ns_t) * hxs));
    GPU_CHECK(gpuMalloc(&nm->hA, sizeof(ns_t) * as));
    GPU_CHECK(gpuMalloc(&nm->hW, sizeof(ns_t) * as));
    GPU_CHECK(gpuMemset(nm->hX, 0, sizeof(ns_t) * hxs));
    GPU_CHECK(gpuMemset(nm->hY, 0, sizeof(ns_t) * hxs));
    GPU_CHECK(gpuMemset(nm->hA, 0, sizeof(ns_t) * as));
    GPU_CHECK(gpuMemset(nm->hW, 0, sizeof(ns_t) * as));
    GPU_CHECK(gpuMalloc(&nm->rowsq, sizeof(float) * 2 * rs));
    GPU_CHECK(gpuMalloc(&nm->fro, sizeof(float) * NM_FRO_BLOCKS * (nm->nmat ? nm->nmat : 1)));
    GPU_CHECK(gpuMalloc(&nm->d_mats, sizeof(NmMat) * (nm->nmat ? nm->nmat : 1)));
    if (nm->nmat) GPU_CHECK(gpuMemcpy(nm->d_mats, nm->mats, sizeof(NmMat) * nm->nmat, gpuMemcpyHostToDevice));
#ifdef NM_USE_WMMA
    (void)lane;
    int nsym64 = 0, nupd64 = 0;
    for (int j = 0; j < nm->nmat; j++) {
        int tm64 = (nm->mats[j].M8 + 63) / 64, tk64 = (nm->mats[j].K8 + 63) / 64;
        nsym64 += tm64 * (tm64 + 1) / 2;
        nupd64 += tm64 * tk64;
    }
    nm->sym64 = nsym64 >= 48;
    nm->upd64 = nupd64 >= 48;
    int sbm = nm->sym64 ? 64 : 32, ubm = nm->upd64 ? 64 : 32;
    int nsym = 0, nupd = 0;
    for (int j = 0; j < nm->nmat; j++) {
        int M = nm->mats[j].M8, K = nm->mats[j].K8;
        int stm = (M + sbm - 1) / sbm, utm = (M + ubm - 1) / ubm, utk = (K + ubm - 1) / ubm;
        nsym += stm * (stm + 1) / 2;
        nupd += utm * utk;
    }
    nm->nsym = nsym, nm->nupd = nupd;
    NsTask* hsym = (NsTask*)malloc(sizeof(NsTask) * (nsym ? nsym : 1));
    NsTask* hupd = (NsTask*)malloc(sizeof(NsTask) * (nupd ? nupd : 1));
    int si = 0, ui = 0;
    for (int j = 0; j < nm->nmat; j++) {
        int M = nm->mats[j].M8, K = nm->mats[j].K8;
        int stm = (M + sbm - 1) / sbm, utm = (M + ubm - 1) / ubm, utk = (K + ubm - 1) / ubm;
        for (int bi = 0; bi < stm; bi += 4)
            for (int bj = bi; bj < stm; bj += 4)
                for (int ti = bi; ti < bi + 4 && ti < stm; ti++)
                    for (int tj = bj; tj < bj + 4 && tj < stm; tj++)
                        if (tj >= ti) hsym[si++] = {(uint16_t)j, (uint16_t)ti, (uint16_t)tj, 0};
        for (int bi = 0; bi < utm; bi += 4)
            for (int bj = 0; bj < utk; bj += 4)
                for (int ti = bi; ti < bi + 4 && ti < utm; ti++)
                    for (int tj = bj; tj < bj + 4 && tj < utk; tj++)
                        hupd[ui++] = {(uint16_t)j, (uint16_t)ti, (uint16_t)tj, 0};
    }
    GPU_CHECK(gpuMalloc(&nm->sym_tasks, sizeof(NsTask) * (nsym ? nsym : 1)));
    GPU_CHECK(gpuMalloc(&nm->upd_tasks, sizeof(NsTask) * (nupd ? nupd : 1)));
    if (nsym) GPU_CHECK(gpuMemcpy(nm->sym_tasks, hsym, sizeof(NsTask) * nsym, gpuMemcpyHostToDevice));
    if (nupd) GPU_CHECK(gpuMemcpy(nm->upd_tasks, hupd, sizeof(NsTask) * nupd, gpuMemcpyHostToDevice));
    free(hsym), free(hupd);
#else
    assert(lane != NULL && lane->lt != NULL);
    GPU_CHECK(gpuMalloc(&nm->ws, GEMM_WS_BYTES));
    nm->ncalls = 0;
    for (int it = 0; it < NM_ITERS; it++) {
        float a = NM_COEFFS[it][0], b = NM_COEFFS[it][1], c = NM_COEFFS[it][2];
        ns_t* S = it & 1 ? nm->hY : nm->hX;
        ns_t* T = it & 1 ? nm->hX : nm->hY;
        for (int j = 0, e; j < nm->nmat; j = e) {
            int M = nm->mats[j].M8, K = nm->mats[j].K8;
            e = j + 1;
            while (e < nm->nmat && nm->mats[e].M8 == M && nm->mats[e].K8 == K) e++;
            ns_t* s = S + nm->mats[j].hxoff;
            ns_t* A = nm->hA + nm->mats[j].aoff;
            nm_call_add(nm, 1, 0, M, M, K, s, K, (long)M * K, s, K, (long)M * K, A, A, M, (long)M * M, e - j, 1.0f, 0.0f);
        }
        for (int j = 0, e; j < nm->nmat; j = e) {
            int M = nm->mats[j].M8;
            e = j + 1;
            while (e < nm->nmat && nm->mats[e].M8 == M) e++;
            ns_t* A = nm->hA + nm->mats[j].aoff;
            ns_t* W = nm->hW + nm->mats[j].aoff;
            nm_call_add(nm, 0, 0, M, M, M, A, M, (long)M * M, A, M, (long)M * M, A, W, M, (long)M * M, e - j, c, b);
        }
        for (int j = 0, e; j < nm->nmat; j = e) {
            int M = nm->mats[j].M8, K = nm->mats[j].K8;
            e = j + 1;
            while (e < nm->nmat && nm->mats[e].M8 == M && nm->mats[e].K8 == K) e++;
            ns_t* s = S + nm->mats[j].hxoff;
            ns_t* t = T + nm->mats[j].hxoff;
            ns_t* W = nm->hW + nm->mats[j].aoff;
            nm_call_add(nm, 0, 0, K, M, M, s, K, (long)M * K, W, M, (long)M * M, s, t, K, (long)M * K, e - j, 1.0f, a);
        }
    }
    int ver = 0;
    GPU_CHECK(gpuRuntimeGetVersion(&ver));
    std::string cache_path = roe_cache_dir() + "/ns_tune.txt";
    const char* dev_name = gemm_device_name();
    ltPref_t pref;
    ltPrefCreate(&pref);
    uint64_t wsz = GEMM_WS_BYTES;
    ltPrefSet(pref, LT_PREF_WORKSPACE, &wsz, sizeof(wsz));
    gpuEvent_t e0, e1;
    GPU_CHECK(gpuEventCreateTimed(&e0));
    GPU_CHECK(gpuEventCreateTimed(&e1));
    for (int i = 0; i < nm->ncalls; i++) {
        NmCall* c = &nm->calls[i];
        int j = 0;
        while (j < i && memcmp(nm->calls[j].sig, c->sig, sizeof(c->sig)) != 0) j++;
        if (j < i) {
            c->algo = nm->calls[j].algo;
            continue;
        }
        ltResult_t res[GEMM_MAX_ALGOS];
        int n = 0;
        ltHeuristic(lane->lt, c->desc, c->la, c->lb, c->lc, c->lc, pref, GEMM_MAX_ALGOS, res, &n);
        if (n == 0) {
            fprintf(stderr, "normuon: no BLASLt algorithm for %d x %d x %d\n", c->sig[2], c->sig[3], c->sig[4]);
            exit(1);
        }
        int idx = -1;
        if (FILE* f = fopen(cache_path.c_str(), "r")) {
            char line[512];
            while (fgets(line, sizeof(line), f)) {
                char dev[256];
                int v, s[7], ci;
                if (sscanf(line, "%255[^|]|%d|%d %d %d %d %d %d %d %d", dev, &v, &s[0], &s[1], &s[2], &s[3], &s[4],
                           &s[5], &s[6], &ci) == 10 &&
                    strcmp(dev, dev_name) == 0 && v == ver && memcmp(s, c->sig, sizeof(s)) == 0)
                    idx = ci;
            }
            fclose(f);
        }
        if (idx < 0 || idx >= n) {
            float best = 1e30f;
            idx = 0;
            for (int a = 0; a < n; a++) {
                c->algo = res[a].algo;
                if (ltMatmul(lane->lt, c->desc, &c->alpha, c->A, c->la, c->B, c->lb, &c->beta, c->Cin, c->lc, c->D,
                             c->lc, &c->algo, nm->ws, GEMM_WS_BYTES, 0) != 0)
                    continue;
                GPU_CHECK(gpuEventRecord(e0, 0));
                for (int r = 0; r < 20; r++) nm_call_run(c, nm->ws, 0, lane);
                GPU_CHECK(gpuEventRecord(e1, 0));
                GPU_CHECK(gpuEventSynchronize(e1));
                float ms;
                GPU_CHECK(gpuEventElapsedTime(&ms, e0, e1));
                if (ms < best) best = ms, idx = a;
            }
            if (FILE* f = fopen(cache_path.c_str(), "a")) {
                fprintf(f, "%s|%d|%d %d %d %d %d %d %d %d\n", dev_name, ver, c->sig[0], c->sig[1], c->sig[2], c->sig[3],
                        c->sig[4], c->sig[5], c->sig[6], idx);
                fclose(f);
            }
        }
        c->algo = res[idx].algo;
    }
    ltPrefDestroy(pref);
    GPU_CHECK(gpuEventDestroy(e0));
    GPU_CHECK(gpuEventDestroy(e1));
#endif
}

void nm_step(NorMuon* nm, float max_norm, gpuStream_t st, GemmLane* lane) {
    if (nm->nmat == 0) return;
    int eb = nm_blocks(nm->max_rc);
    k_nm_gather<<<dim3(NM_FRO_BLOCKS, nm->nmat), NN_BLOCK, 0, st>>>(max_norm, nm->mu, nm->d_mats, nm->X, nm->fro);
    k_nm_scale<<<dim3(nm_blocks(nm->max_hrc), nm->nmat), NN_BLOCK, 0, st>>>(nm->X, nm->hX, nm->d_mats, nm->fro);
    nm_newton_schulz(nm, st, lane);
    int maxR = 0;
    for (int j = 0; j < nm->nmat; j++) maxR = nm->mats[j].R > maxR ? nm->mats[j].R : maxR;
    const ns_t* O = nm_result(nm);
    k_nm_rows<<<dim3(maxR, nm->nmat), NN_BLOCK, 0, st>>>(O, nm->d_mats, nm->beta2, nm->eps, nm->rowsq);
    k_nm_apply<<<dim3(eb, nm->nmat), NN_BLOCK, 0, st>>>(O, nm->d_mats, nm->rowsq, nm->wd);
}

void nm_free(NorMuon* nm) {
    for (void* p : {(void*)nm->X, (void*)nm->hX, (void*)nm->hY, (void*)nm->hA, (void*)nm->hW, (void*)nm->rowsq,
                    (void*)nm->fro, (void*)nm->d_mats})
        if (p) GPU_CHECK(gpuFree(p));
#ifdef NM_USE_WMMA
    if (nm->sym_tasks) GPU_CHECK(gpuFree(nm->sym_tasks));
    if (nm->upd_tasks) GPU_CHECK(gpuFree(nm->upd_tasks));
#else
    if (nm->ws) GPU_CHECK(gpuFree(nm->ws));
#endif
    memset(nm, 0, sizeof(*nm));
}

// ---------------------------------------------------------------------- Net
void net_normuon_add(NorMuon* nm, Net* n, long off, int R, int C) {
    if (!n->h_nm_mask) n->h_nm_mask = (unsigned char*)calloc(n->ps.n, 1);
    NmMat* mt = nm_add_matrix(nm, R, C);
    mt->w = n->ps.w + off, mt->wa = n->ps.wa + off, mt->g = n->ps.g + off;
    mt->m = n->ps.m + off, mt->v = n->ps.v + off;
    mt->sumsq = n->sumsq + 1, mt->lr = n->lr;
    mt->sp = n->sp, mt->sp_off = off, mt->step = n->step;
    memset(n->h_nm_mask + off, 1, (long)R * C);
}

void net_lr_mult(Net* n, long off, long len) {
    if (!n->h_nm_mask) n->h_nm_mask = (unsigned char*)calloc(n->ps.n, 1);
    memset(n->h_nm_mask + off, 2, len);
}

void net_nm_mask_upload(Net* n) {
    if (!n->h_nm_mask) return;
    GPU_CHECK(gpuMalloc(&n->nm_mask, n->ps.n));
    GPU_CHECK(gpuMemcpy(n->nm_mask, n->h_nm_mask, n->ps.n, gpuMemcpyHostToDevice));
}

void net_alloc(Net* n, long count) {
    memset(n, 0, sizeof(*n));
    n->out_mult = 1.0f;
    n->ps.n = count;
    GPU_CHECK(gpuMalloc(&n->ps.w, sizeof(float) * count));
    GPU_CHECK(gpuMalloc(&n->ps.wa, sizeof(act_t) * count));
    GPU_CHECK(gpuMalloc(&n->ps.g, sizeof(float) * count));
    GPU_CHECK(gpuMalloc(&n->ps.m, sizeof(float) * count));
    GPU_CHECK(gpuMalloc(&n->ps.v, sizeof(float) * count));
    GPU_CHECK(gpuMalloc(&n->sumsq, sizeof(float) * (1 + SUMSQ_BLOCKS)));
    GPU_CHECK(gpuMalloc(&n->step, sizeof(int)));
    GPU_CHECK(gpuMalloc(&n->lr, sizeof(float)));
    GPU_CHECK(gpuMemset(n->ps.g, 0, sizeof(float) * count));
    GPU_CHECK(gpuMemset(n->ps.m, 0, sizeof(float) * count));
    GPU_CHECK(gpuMemset(n->ps.v, 0, sizeof(float) * count));
    GPU_CHECK(gpuMemset(n->step, 0, sizeof(int)));
}

void net_free(Net* n) {
    for (void* p : {(void*)n->ps.w, (void*)n->ps.wa, (void*)n->ps.g, (void*)n->ps.m, (void*)n->ps.v,
                    (void*)n->sumsq, (void*)n->step, (void*)n->lr, (void*)n->nm_mask,
                    (void*)n->sp.c, (void*)n->sp.u, (void*)n->sp.s})
        if (p) GPU_CHECK(gpuFree(p));
    free(n->h_nm_mask);
    memset(n, 0, sizeof(*n));
}

void net_sync_shadow(Net* n) {
    k_to_act<<<nn_grid(n->ps.n), NN_BLOCK>>>(n->ps.w, n->ps.wa, n->ps.n);
    GPU_CHECK(gpuDeviceSynchronize());
}

void net_shrink_perturb_init(Net* n, const float* host, const InitDist* d, float beta, uint32_t key) {
    if (beta == 0.0f) return;
    n->sp.beta = beta;
    n->sp.key = key;
    long N = n->ps.n;
    float* c = (float*)malloc(sizeof(float) * N);
    for (long i = 0; i < N; i++) c[i] = d->u[i] != 0.0f || d->s[i] != 0.0f ? 0.0f : host[i];
    GPU_CHECK(gpuMalloc(&n->sp.c, sizeof(float) * N));
    GPU_CHECK(gpuMalloc(&n->sp.u, sizeof(float) * N));
    GPU_CHECK(gpuMalloc(&n->sp.s, sizeof(float) * N));
    GPU_CHECK(gpuMemcpy(n->sp.c, c, sizeof(float) * N, gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(n->sp.u, d->u, sizeof(float) * N, gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(n->sp.s, d->s, sizeof(float) * N, gpuMemcpyHostToDevice));
    free(c);
}

void net_zero_grad(Net* n, gpuStream_t st) {
    GPU_CHECK(gpuMemsetAsync(n->ps.g, 0, sizeof(float) * n->ps.n, st));
}

void net_adam_step(Net* n, float beta1, float beta2, float eps, float max_norm, gpuStream_t st) {
    k_sumsq_part<<<SUMSQ_BLOCKS, NN_BLOCK, 0, st>>>(n->ps.g, n->ps.n, n->sumsq + 1, n->step);
    k_adam<<<nn_grid(n->ps.n), NN_BLOCK, 0, st>>>(n->ps.w, n->ps.wa, n->ps.g, n->ps.m, n->ps.v, n->ps.n,
                                                  n->sumsq + 1, n->lr, n->step, beta1, beta2, eps, max_norm,
                                                  n->nm_mask, n->wd, n->out_mult, n->sp);
}
