// gemm.cuh — BLASLt / WMMA / generic GEMMs with explicit per-stream GemmLane.
#pragma once

#include <stdint.h>
#include <string.h>

#include "gpu.h"

#ifdef ROE_FP32
typedef float Type;
#define LT_TYPE LT_R_32F
__host__ __device__ __forceinline__ float type2f(Type x) { return x; }
__host__ __device__ __forceinline__ Type f2type(float x) { return x; }
#else
typedef uint16_t Type;
#define LT_TYPE LT_R_16BF
__host__ __device__ __forceinline__ float type2f(Type x) {
    uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
__host__ __device__ __forceinline__ Type f2type(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (Type)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (Type)(u >> 16);
}
#endif

#if defined(ROE_HIP) && !defined(ROE_FP32)
#define ROE_HAS_WMMA 1
#endif

enum GemmKind { GEMM_FWD = 0, GEMM_DX = 1, GEMM_DW = 2 };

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
GemmPlan* gemm_plan(GemmLane* lane, int kind, int B, int in, int out, const Type* p0, const Type* p1);
void gemm_fwd(GemmLane* lane, const Type* X, const Type* W, Type* Y, int B, int in, int out, gpuStream_t st);
void gemm_dx(GemmLane* lane, const Type* dY, const Type* W, Type* dX, int B, int in, int out, gpuStream_t st);
void gemm_dw(GemmLane* lane, const Type* dY, const Type* X, float* dW, int B, int in, int out, float beta,
             gpuStream_t st);
void gemm_generic(int kind, int B, int in, int out, int S, const Type* p0, const Type* p1, float* C, float beta,
                  gpuStream_t st);
#ifdef ROE_HAS_WMMA
void gemm_wmma_f32(int kind, int B, int in, int out, int S, const Type* p0, const Type* p1, float* C, float beta,
                   gpuStream_t st);
#endif
