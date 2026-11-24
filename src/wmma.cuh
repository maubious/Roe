// wmma.cuh — matrix-core GEMM for RDNA3 (gfx11, wave32, bf16 operands).
// C[m,n] = beta*C + bias[n] + sum_k A(m,k) B(k,n), fp32 accumulate.
// Operand layout of v_wmma_f32_16x16x16_bf16 (wave32):
//   A: lane l holds row l%16, k = 0..15     B: lane l holds column l%16, k = 0..15
//   D: element i of lane l is (row 2i + l/16, column l%16)
#pragma once

#include "gpu.h"

#if defined(ROE_HIP) && !defined(ROE_FP32)
#define ROE_HAS_WMMA 1

#define WM_BM 64
#define WM_BN 64
#define WM_BK 32
#define WM_PAD 8  // bf16 elements of row padding in LDS (keeps 16 B alignment)
#define WM_LD (WM_BK + WM_PAD)

typedef __attribute__((ext_vector_type(16))) __bf16 wm_bf16x16;
typedef __attribute__((ext_vector_type(8))) float wm_f32x8;

// Stage a ROWS x WM_BK tile of X (element (r,k) = X[(r0+r)*sr + (k0+k)*sk])
// into LDS as [r][k]. Each thread moves 8 consecutive elements along the
// dimension that is contiguous in memory (vector load when aligned).
template <int ROWS>
__device__ __forceinline__ void wm_stage(uint16_t (*S)[WM_LD], const uint16_t* X, long sr, long sk,
                                         int r0, int k0, int R, int K, int tid, int nthreads) {
    if (sk == 1) {  // k contiguous: 8 k-values per thread
        for (int idx = tid; idx < ROWS * (WM_BK / 8); idx += nthreads) {
            int r = idx / (WM_BK / 8), kc = (idx % (WM_BK / 8)) * 8;
            int gr = r0 + r, gk = k0 + kc;
            const uint16_t* src = X + (long)gr * sr + gk;
            uint16_t v[8];
            if (gr < R && gk + 8 <= K && (((uintptr_t)src) & 15) == 0) {
                *(uint4*)v = *(const uint4*)src;
            } else {
                for (int j = 0; j < 8; j++) v[j] = (gr < R && gk + j < K) ? src[j] : 0;
            }
            *(uint4*)&S[r][kc] = *(uint4*)v;
        }
    } else {  // r contiguous (sr == 1) or neither: 8 r-values per thread
        for (int idx = tid; idx < (ROWS / 8) * WM_BK; idx += nthreads) {
            int k = idx / (ROWS / 8), rc = (idx % (ROWS / 8)) * 8;
            int gr = r0 + rc, gk = k0 + k;
            const uint16_t* src = X + (long)gr * sr + (long)gk * sk;
            uint16_t v[8];
            if (sr == 1 && gk < K && gr + 8 <= R && (((uintptr_t)src) & 15) == 0) {
                *(uint4*)v = *(const uint4*)src;
            } else {
                for (int j = 0; j < 8; j++)
                    v[j] = (gr + j < R && gk < K) ? X[(long)(gr + j) * sr + (long)gk * sk] : 0;
            }
            for (int j = 0; j < 8; j++) S[rc + j][k] = v[j];
        }
    }
}

template <typename TC>
__global__ __launch_bounds__(128) void k_gemm_wmma(const uint16_t* A, long sam, long sak,
                                                   const uint16_t* Bm, long sbk, long sbn, TC* C,
                                                   long ldc, long slice_stride, int M, int N,
                                                   int K, int k_per_slice, float beta,
                                                   const float* bias) {
    __shared__ __attribute__((aligned(16))) uint16_t As[WM_BM][WM_LD];
    __shared__ __attribute__((aligned(16))) uint16_t Bs[WM_BN][WM_LD];  // [n][k]
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int m0 = blockIdx.x * WM_BM, n0 = blockIdx.y * WM_BN;
    int wm = (warp / 2) * 32, wn = (warp % 2) * 32;  // warp's 32x32 sub-tile
    int kb = blockIdx.z * k_per_slice, ke = min(K, kb + k_per_slice);
    wm_f32x8 acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) acc[i][j] = (wm_f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = kb; k0 < ke; k0 += WM_BK) {
        // A tile: rows m, cols k ; B tile staged as [n][k]
        wm_stage<WM_BM>(As, A, sam, sak, m0, k0, M, ke, tid, 128);
        wm_stage<WM_BN>(Bs, Bm, sbn, sbk, n0, k0, N, ke, tid, 128);
        __syncthreads();
        for (int kk = 0; kk < WM_BK; kk += 16) {
            wm_bf16x16 a[2], b[2];
            for (int i = 0; i < 2; i++) {
                const uint16_t* ra = &As[wm + i * 16 + lane % 16][kk];
                const uint16_t* rb = &Bs[wn + i * 16 + lane % 16][kk];
                uint4 a0 = *(const uint4*)ra, a1 = *(const uint4*)(ra + 8);
                uint4 b0 = *(const uint4*)rb, b1 = *(const uint4*)(rb + 8);
                uint4 av[2] = {a0, a1}, bv[2] = {b0, b1};
                a[i] = *(wm_bf16x16*)av;
                b[i] = *(wm_bf16x16*)bv;
            }
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    TC* Cz = C + blockIdx.z * slice_stride;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            int gn = n0 + wn + j * 16 + lane % 16;
            if (gn >= N) continue;
            float bn = bias ? bias[gn] : 0.0f;
            for (int e = 0; e < 8; e++) {
                int gm = m0 + wm + i * 16 + 2 * e + lane / 16;
                if (gm >= M) continue;
                long o = (long)gm * ldc + gn;
                float v = acc[i][j][e] + bn;
                Cz[o] = beta == 0.0f ? v : beta * Cz[o] + v;
            }
        }
}

// Pipelined double-buffered variant; requires contiguous extent % 8 == 0 and 16-byte aligned rows.
template <bool KC>
struct WmTile {  // 64 x 32 tile, 128 threads, 2 x 16-byte vectors per thread
    uint4 v[2];
    __device__ __forceinline__ void load(const uint16_t* X, long sr, long sk, int r0, int k0, int R,
                                         int K, int tid) {
        for (int p = 0; p < 2; p++) {
            int idx = tid + p * 128;
            int r, k;
            if (KC) r = idx / 4, k = (idx % 4) * 8;
            else k = idx / 8, r = (idx % 8) * 8;
            int gr = r0 + r, gk = k0 + k;
            bool ok = gr < R && gk < K;
            v[p] = ok ? *(const uint4*)(X + (long)gr * sr + (long)gk * sk) : make_uint4(0, 0, 0, 0);
        }
    }
    __device__ __forceinline__ void store(uint16_t (*S)[WM_LD], int tid) const {
        for (int p = 0; p < 2; p++) {
            int idx = tid + p * 128;
            if (KC) {
                int r = idx / 4, k = (idx % 4) * 8;
                *(uint4*)&S[r][k] = v[p];
            } else {
                int k = idx / 8, r = (idx % 8) * 8;
                const uint16_t* e = (const uint16_t*)&v[p];
                for (int j = 0; j < 8; j++) S[r + j][k] = e[j];
            }
        }
    }
};

template <typename TC, bool AKC, bool BKC>
__global__ __launch_bounds__(128) void k_gemm_wmma2(const uint16_t* A, long sam, long sak,
                                                    const uint16_t* Bm, long sbk, long sbn, TC* C,
                                                    long ldc, long slice_stride, int M, int N,
                                                    int K, int k_per_slice, float beta,
                                                    const float* bias) {
    __shared__ __attribute__((aligned(16))) uint16_t As[2][WM_BM][WM_LD];
    __shared__ __attribute__((aligned(16))) uint16_t Bs[2][WM_BN][WM_LD];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int m0 = blockIdx.x * WM_BM, n0 = blockIdx.y * WM_BN;
    int wm = (warp / 2) * 32, wn = (warp % 2) * 32;
    int kb = blockIdx.z * k_per_slice, ke = min(K, kb + k_per_slice);
    wm_f32x8 acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) acc[i][j] = (wm_f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    WmTile<AKC> ta;
    WmTile<BKC> tb;
    int buf = 0;
    if (kb < ke) {
        ta.load(A, sam, sak, m0, kb, M, ke, tid);
        tb.load(Bm, sbn, sbk, n0, kb, N, ke, tid);
        ta.store(As[0], tid);
        tb.store(Bs[0], tid);
    }
    __syncthreads();
    for (int k0 = kb; k0 < ke; k0 += WM_BK) {
        bool more = k0 + WM_BK < ke;
        if (more) {
            ta.load(A, sam, sak, m0, k0 + WM_BK, M, ke, tid);
            tb.load(Bm, sbn, sbk, n0, k0 + WM_BK, N, ke, tid);
        }
        for (int kk = 0; kk < WM_BK; kk += 16) {
            wm_bf16x16 a[2], b[2];
            for (int i = 0; i < 2; i++) {
                const uint16_t* ra = &As[buf][wm + i * 16 + lane % 16][kk];
                const uint16_t* rb = &Bs[buf][wn + i * 16 + lane % 16][kk];
                uint4 av[2] = {*(const uint4*)ra, *(const uint4*)(ra + 8)};
                uint4 bv[2] = {*(const uint4*)rb, *(const uint4*)(rb + 8)};
                a[i] = *(wm_bf16x16*)av;
                b[i] = *(wm_bf16x16*)bv;
            }
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
        }
        if (more) {
            ta.store(As[buf ^ 1], tid);
            tb.store(Bs[buf ^ 1], tid);
        }
        __syncthreads();
        buf ^= 1;
    }
    TC* Cz = C + blockIdx.z * slice_stride;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            int gn = n0 + wn + j * 16 + lane % 16;
            if (gn >= N) continue;
            float bn = bias ? bias[gn] : 0.0f;
            for (int e = 0; e < 8; e++) {
                int gm = m0 + wm + i * 16 + 2 * e + lane / 16;
                if (gm >= M) continue;
                long o = (long)gm * ldc + gn;
                float v = acc[i][j][e] + bn;
                Cz[o] = beta == 0.0f ? v : beta * Cz[o] + v;
            }
        }
}

static inline bool wm_vec_ok(const void* p, long contig_extent, long other_stride) {
    return ((uintptr_t)p & 15) == 0 && contig_extent % 8 == 0 && other_stride % 8 == 0;
}

template <typename TC>
static void gemm_wmma(int kind, int B, int in, int out, int S, const act_t* p0, const act_t* p1,
                      TC* C, float beta, gpuStream_t st, const float* bias = NULL) {
    dim3 blk(128);
    const uint16_t* a0 = (const uint16_t*)p0;
    const uint16_t* a1 = (const uint16_t*)p1;
    if (kind == GEMM_FWD && wm_vec_ok(a0, in, in) && wm_vec_ok(a1, in, in)) {
        dim3 g((B + WM_BM - 1) / WM_BM, (out + WM_BN - 1) / WM_BN, 1);
        k_gemm_wmma2<TC, true, true><<<g, blk, 0, st>>>(a0, in, 1, a1, 1, in, C, out, 0, B,
                                                        out, in, in, beta, bias);
        return;
    }
    if (kind == GEMM_DX && wm_vec_ok(a0, out, out) && wm_vec_ok(a1, in, in)) {
        dim3 g((B + WM_BM - 1) / WM_BM, (in + WM_BN - 1) / WM_BN, 1);
        k_gemm_wmma2<TC, true, false><<<g, blk, 0, st>>>(a0, out, 1, a1, in, 1, C, in, 0, B,
                                                         in, out, out, beta, NULL);
        return;
    }
    if (kind == GEMM_DW && wm_vec_ok(a0, out, out) && wm_vec_ok(a1, in, in)) {
        int kps = (B + S - 1) / S;
        dim3 g((out + WM_BM - 1) / WM_BM, (in + WM_BN - 1) / WM_BN, S);
        k_gemm_wmma2<TC, false, false><<<g, blk, 0, st>>>(a0, 1, out, a1, in, 1, C, in,
                                                          (long)in * out, out, in, B, kps,
                                                          S > 1 ? 0.0f : beta, NULL);
        return;
    }
    if (kind == GEMM_FWD) {  // Y[B,out] = X[B,in] W[out,in]^T
        dim3 g((B + WM_BM - 1) / WM_BM, (out + WM_BN - 1) / WM_BN, 1);
        k_gemm_wmma<<<g, blk, 0, st>>>(a0, in, 1, a1, 1, in, C, out, 0, B, out, in, in, beta, bias);
    } else if (kind == GEMM_DX) {  // dX[B,in] = dY[B,out] W[out,in]
        dim3 g((B + WM_BM - 1) / WM_BM, (in + WM_BN - 1) / WM_BN, 1);
        k_gemm_wmma<<<g, blk, 0, st>>>(a0, out, 1, a1, in, 1, C, in, 0, B, in, out, out, beta, NULL);
    } else {  // dW[out,in] = dY[B,out]^T X[B,in]; S slices of the batch -> partials
        int kps = (B + S - 1) / S;  // exactly S slices (empty ones write zeros)
        dim3 g((out + WM_BM - 1) / WM_BM, (in + WM_BN - 1) / WM_BN, S);
        k_gemm_wmma<<<g, blk, 0, st>>>(a0, 1, out, a1, in, 1, C, in, (long)in * out, out, in, B,
                                       kps, S > 1 ? 0.0f : beta, NULL);
    }
}
#endif
