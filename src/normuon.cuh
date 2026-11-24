// normuon.cuh — NorMuon optimizer declarations (implemented in optim.cu).
#pragma once

#include <stdint.h>

#include "gemm.cuh"
#include "gpu.h"

#define NM_MAX 32
#define NM_FRO_BLOCKS 64
#define NM_FRO_SCALE 0x1p32f
#define NM_FRO_MIN 1e-30f
#define NM_RMS 0.2f
#define NM_ITERS 5
#define NM_MAX_CALLS (NM_ITERS * 3 * NM_MAX)

static const float NM_COEFFS[5][3] = {
    {4.0848f, -6.8946f, 2.9270f}, {3.9505f, -6.3029f, 2.6377f}, {3.7418f, -5.5913f, 2.3037f},
    {2.8769f, -3.1427f, 1.2046f}, {2.8366f, -3.0525f, 1.2012f},
};

struct ShrinkPerturb;

struct NmMat {
    float *w, *g, *m, *v;
    act_t* wa;
    const float* sumsq;
    const float* lr;
    long xoff, hxoff, aoff, roff;
    int R, C, M, M8, K8, tall;
    ShrinkPerturb sp;
    long sp_off;
    const int* step;
};

#ifdef ROE_FP32
typedef float ns_t;
#define LT_NS LT_R_32F
__device__ __forceinline__ ns_t f2ns(float x) { return x; }
__device__ __forceinline__ float ns2f(ns_t x) { return x; }
#elif defined(ROE_CUDA)
#include <cuda_fp16.h>
typedef __half ns_t;
#define LT_NS LT_R_16F
__device__ __forceinline__ ns_t f2ns(float x) { return __float2half(x); }
__device__ __forceinline__ float ns2f(ns_t x) { return __half2float(x); }
#else
typedef _Float16 ns_t;
#define LT_NS LT_R_16F
__device__ __forceinline__ ns_t f2ns(float x) { return (ns_t)x; }
__device__ __forceinline__ float ns2f(ns_t x) { return (float)x; }
#endif

struct NmCall {
    ltDesc_t desc;
    ltLayout_t la, lb, lc;
    ltAlgo_t algo;
    const ns_t *A, *B, *Cin;
    ns_t* D;
    float alpha, beta;
    int sig[7];
};

#if defined(ROE_HIP) && !defined(ROE_FP32)
#define NM_USE_WMMA 1
#endif

struct NsTask {
    uint16_t mat, ti, tj, pad;
};

struct NorMuon {
    float mu, beta2, eps, wd;
    int nmat;
    NmMat mats[NM_MAX];
    NmMat* d_mats;
    float *X, *rowsq, *fro;
    ns_t *hX, *hY, *hA, *hW;
    long max_rc, max_hrc, x_total, hx_total;
#ifdef NM_USE_WMMA
    NsTask *sym_tasks, *upd_tasks;
    int nsym, nupd;
    bool sym64, upd64;
#else
    void* ws;
    int ncalls;
    NmCall calls[NM_MAX_CALLS];
#endif
};

static inline int nm_blocks(long n) {
    int b = (int)((n + NN_BLOCK - 1) / NN_BLOCK);
    return b < 1 ? 1 : b > 256 ? 256 : b;
}

static inline ns_t* nm_result(NorMuon* nm) { return NM_ITERS % 2 ? nm->hY : nm->hX; }

__global__ void k_nm_scale(const float* X, ns_t* hX, const NmMat* mats, const float* fro);
NmMat* nm_add_matrix(NorMuon* nm, int R, int C);
void nm_finalize(NorMuon* nm, GemmLane* lane);
void nm_newton_schulz(NorMuon* nm, gpuStream_t st, GemmLane* lane);
void nm_step(NorMuon* nm, float max_norm, gpuStream_t st, GemmLane* lane);
void nm_free(NorMuon* nm);
