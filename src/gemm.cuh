// gemm.cuh — BLASLt / WMMA / generic GEMMs with explicit per-stream GemmLane.
#pragma once

#include <stdint.h>
#include <string.h>

#include "gpu.h"

#ifdef ROE_FP32
typedef float act_t;
#define LT_ACT LT_R_32F
__host__ __device__ __forceinline__ float act2f(act_t x) { return x; }
__host__ __device__ __forceinline__ act_t f2act(float x) { return x; }
#else
typedef uint16_t act_t;
#define LT_ACT LT_R_16BF
__host__ __device__ __forceinline__ float act2f(act_t x) {
    uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
__host__ __device__ __forceinline__ act_t f2act(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (act_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (act_t)(u >> 16);
}
#endif

#if defined(ROE_HIP) && !defined(ROE_FP32)
#define ROE_HAS_WMMA 1
#endif

enum GemmKind { GEMM_FWD = 0, GEMM_DX = 1, GEMM_DW = 2, GEMM_FWD16 = 3 };

#define GEMM_MAX_PLANS 1024
#define GEMM_MAX_ALGOS 16
#define GEMM_WS_BYTES (32l << 20)
#define GEMM_LANES 2

struct GemmLane {
    int lane;
    ltHandle_t lt;
    void* ws;
    float* partial;
};

struct GemmPlan {
    int kind, B, in, out, S;
    int lane;
    int algo_idx;
    ltDesc_t desc;
    ltLayout_t la, lb, lc;
    ltAlgo_t algo;
    int ready;
};

void gemm_init();
GemmLane* gemm_lane(int lane);
const char* gemm_device_name();
GemmPlan* gemm_plan(GemmLane* lane, int kind, int B, int in, int out, const act_t* p0, const act_t* p1);
void gemm_fwd(GemmLane* lane, const act_t* X, const act_t* W, const float* bias, float* Y, int B, int in, int out,
              gpuStream_t st);
void gemm_fwd16(GemmLane* lane, const act_t* X, const act_t* W, const float* bias, act_t* Y, int B, int in, int out,
                gpuStream_t st);
void gemm_dx(GemmLane* lane, const act_t* dY, const act_t* W, float* dX, int B, int in, int out, float beta,
             gpuStream_t st);
void gemm_dw(GemmLane* lane, const act_t* dY, const act_t* X, float* dW, int B, int in, int out, float beta,
             gpuStream_t st);
void gemm_generic(int kind, int B, int in, int out, int S, const act_t* p0, const act_t* p1, float* C, float beta,
                  gpuStream_t st, const float* bias = NULL);
#ifdef ROE_HAS_WMMA
void gemm_wmma_f32(int kind, int B, int in, int out, int S, const act_t* p0, const act_t* p1, float* C, float beta,
                   gpuStream_t st, const float* bias = NULL);
#endif
