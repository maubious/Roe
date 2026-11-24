// nn.cuh — parameter store, RNG helpers, AdamW, ShrinkPerturb, and Net declarations.
#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "gemm.cuh"
#include "gpu.h"

#define NN_BLOCK 256
#define SUMSQ_BLOCKS 64

static inline int nn_grid(long n) { return (int)((n + NN_BLOCK - 1) / NN_BLOCK); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) v += SHFL_XOR(v, o);
    return v;
}

__device__ __forceinline__ uint32_t pcg_hash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline uint32_t pcg_hash_host(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float uniform01(uint32_t seed, uint32_t a, uint32_t b) {
    uint32_t h = pcg_hash(seed ^ pcg_hash(a ^ pcg_hash(b)));
    return (h >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float normal01(uint32_t seed, uint32_t a, uint32_t b) {
    float u1 = uniform01(seed, a, 2u * b) + 1e-7f;
    float u2 = uniform01(seed, a, 2u * b + 1u);
    return sqrtf(-2.0f * __logf(u1)) * __cosf(6.283185307f * u2);
}

static inline uint64_t nn_rng_next(uint64_t* s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

struct ParamStore {
    long n;
    float* w;
    act_t* wa;
    float* g;
    float* m;
    float* v;
};

struct InitDist {
    float* u;
    float* s;
};

struct ShrinkPerturb {
    float *c, *u, *s;
    uint32_t key;
    float beta;
};

__global__ void k_to_act(const float* x, act_t* y, long n);
__global__ void k_sumsq_part(const float* g, long n, float* part, int* step);
__global__ void k_adam(float* w, act_t* wa, const float* g, float* m, float* v, long n,
                       const float* sumsq_part, const float* lr_ptr, const int* step, float beta1,
                       float beta2, float eps, float max_norm,
                       const unsigned char* mask = NULL, float wd = 0.0f, float out_mult = 1.0f,
                       ShrinkPerturb sp = {});

#include "normuon.cuh"

struct Net {
    ParamStore ps;
    float* sumsq;
    int* step;
    float* lr;
    unsigned char* nm_mask;
    float wd;
    float out_mult;
    unsigned char* h_nm_mask;
    ShrinkPerturb sp;
};

void net_alloc(Net* n, long count);
void net_free(Net* n);
void net_sync_shadow(Net* n);
void net_shrink_perturb_init(Net* n, const float* host, const InitDist* d, float beta, uint32_t key);
void net_zero_grad(Net* n, gpuStream_t st);
void net_adam_step(Net* n, float beta1, float beta2, float eps, float max_norm, gpuStream_t st);
void net_normuon_add(NorMuon* nm, Net* n, long off, int R, int C);
void net_lr_mult(Net* n, long off, long len);
void net_nm_mask_upload(Net* n);
