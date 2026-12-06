// pqn/kernels.cuh — PQN GPU kernels, ObsNorm, Explorer, Rollout, Minibatch declarations.
#pragma once

#include <assert.h>
#include <math.h>
#include <stdint.h>

#include "nn.cuh"
#include "pqn/model.h"

struct BinSpec {
    int K;
    float R;
};

// ------------------------------------------------------------ observation norm
struct ObsNorm {
    int D;
    double* mean;
    double* var;
    double* count;
    float* scale;
    float* shift;
    float* bsum;
    float* bsumsq;
    float* bcount;
    float* part;
    unsigned* done;
    int max_blocks;
};

#define NORM_LANES 8
#define NORM_ROWS 64
static inline int obs_norm_blocks(int rows) { return (rows + NORM_ROWS - 1) / NORM_ROWS; }

__device__ __forceinline__ void obs_lane_sum(float sh_s[NORM_LANES][128], float sh_ss[NORM_LANES][128],
                                            float& s, float& ss, int tx, int ty, bool active) {
    sh_s[ty][tx] = s, sh_ss[ty][tx] = ss;
    __syncthreads();
    if (ty == 0 && active) {
        for (int l = 1; l < NORM_LANES; l++) s += sh_s[l][tx], ss += sh_ss[l][tx];
    }
}

template <typename Raw>
__global__ void k_obs_normalize(const Raw* raw, act_t* out, const float* shift, const float* scale, float clip,
                                int rows, int D, float* bsum, float* bsumsq, float* bcount, float* part,
                                unsigned* done) {
    __shared__ float sh_s[NORM_LANES][128], sh_ss[NORM_LANES][128];
    __shared__ bool last;
    int tx = threadIdx.x, ty = threadIdx.y;
    int d = tx + blockIdx.y * blockDim.x;
    int r0 = blockIdx.x * NORM_ROWS;
    int r1 = min(rows, r0 + NORM_ROWS);
    float s = 0.0f, ss = 0.0f;
    float mu = d < D ? shift[d] : 0.0f, sc = d < D ? scale[d] : 0.0f;
    for (int r = r0 + ty; r < r1 && d < D; r += NORM_LANES) {
        Raw rx = raw[(long)r * D + d];
        float x;
        if constexpr (sizeof(Raw) == 2) x = act2f(rx);
        else x = (float)rx;
        s += x;
        ss += x * x;
        float y = (x - mu) * sc;
        out[(long)r * D + d] = f2act(fminf(fmaxf(y, -clip), clip));
    }
    if (!bsum) return;
    long nb = gridDim.x;
    obs_lane_sum(sh_s, sh_ss, s, ss, tx, ty, d < D);
    if (ty == 0 && d < D) {
        part[blockIdx.x * (long)D + d] = s;
        part[(nb + blockIdx.x) * (long)D + d] = ss;
    }
    __threadfence();
    __syncthreads();
    if (tx == 0 && ty == 0) last = atomicAdd(&done[blockIdx.y], 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    float ts = 0.0f, tss = 0.0f;
    if (d < D)
        for (long b = ty; b < nb; b += NORM_LANES) {
            ts += ((volatile float*)part)[b * D + d];
            tss += ((volatile float*)part)[(nb + b) * D + d];
        }
    obs_lane_sum(sh_s, sh_ss, ts, tss, tx, ty, d < D);
    if (ty == 0 && d < D) {
        bsum[d] += ts;
        bsumsq[d] += tss;
        if (d == 0) *bcount += (float)rows;
    }
    if (tx == 0 && ty == 0) done[blockIdx.y] = 0;
}

template <typename Raw>
static inline void obs_normalize(const Raw* raw, act_t* out, const float* shift, const float* scale, float clip,
                                 int rows, int D, float* bsum, float* bsumsq, float* bcount, float* part,
                                 unsigned* done, gpuStream_t st) {
    dim3 grid(obs_norm_blocks(rows), (D + 127) / 128);
    k_obs_normalize<<<grid, dim3(128, NORM_LANES), 0, st>>>(raw, out, shift, scale, clip, rows, D, bsum, bsumsq, bcount,
                                                            part, done);
}

__global__ void k_obs_merge(ObsNorm n, float var_eps);
__global__ void k_obs_merge_count(ObsNorm n);
void obsnorm_create(ObsNorm* n, int D);
void obsnorm_free(ObsNorm* n);
void obsnorm_merge(ObsNorm* n, float var_eps, gpuStream_t st);

template <typename Raw>
inline void obsnorm_apply(ObsNorm* n, int enabled, float clip, const Raw* raw, act_t* out, int rows, int accumulate,
                          gpuStream_t st) {
    int D = n->D;
    if (!enabled) {
        if constexpr (sizeof(Raw) == sizeof(act_t)) {
            if ((const void*)raw != (const void*)out)
                GPU_CHECK(gpuMemcpyAsync(out, raw, sizeof(act_t) * (long)rows * D, gpuMemcpyDeviceToDevice, st));
        } else {
            k_to_act<<<nn_grid((long)rows * D), NN_BLOCK, 0, st>>>(raw, out, (long)rows * D);
        }
        return;
    }
    int nb = obs_norm_blocks(rows);
    if (accumulate && nb > n->max_blocks) {
        GPU_CHECK(gpuStreamSynchronize(st));
        if (n->part) GPU_CHECK(gpuFree(n->part));
        n->max_blocks = nb;
        GPU_CHECK(gpuMalloc(&n->part, sizeof(float) * 2 * (long)nb * D));
    }
    obs_normalize(raw, out, n->shift, n->scale, clip, rows, D, accumulate ? n->bsum : NULL, n->bsumsq, n->bcount,
                  n->part, n->done, st);
}

// -------------------------------------------------------------- exploration
#define EZ_MAX 10000
#define DEPTH_OCTAVE_BINS 4

__host__ __device__ __forceinline__ int depth_bin(int t, int bins) {
    int b = (int)(log2f((float)t + 1.0f) * DEPTH_OCTAVE_BINS);
    return b < bins - 1 ? b : bins - 1;
}

struct ExploreParams {
    float eps_max = 0.0f;
    float eps_ratio = 1.0f;
    uint32_t seed = 0;
    uint32_t step = 0;
    int* ez_left = NULL;
    int* ez_act = NULL;
    const unsigned char* ended_d = NULL;
    const unsigned char* ended_t = NULL;
    float ez_depth = 0.0f;
    int ez_ladder = 0;
    const int* ep_step = NULL;
    const float* depth_w = NULL;
    int depth_bins = 0;
};

__global__ void k_eps_act(const float* q, const unsigned char* mask, int rows, ActionHeads heads, ExploreParams p,
                          int* act_dev, int* act_host, unsigned char* expl, float* mu);
__global__ void k_depth_hist(const int* ep_step, long n, int bins, unsigned int* hist);
void depth_bin_widths(int bins, double* width);
void host_depth_weights(const double* v, const double* width, int bins, float alpha, float* w);

struct Explorer {
    float eps_max, eps_ratio;
    float ez_depth;
    int ez_ladder;
    int *ez_left, *ez_act;
    float depth_alpha, depth_decay;
    int depth_bins;
    double *depth_v, *depth_width;
    float *depth_w_h, *depth_w;
    unsigned int *depth_hist, *depth_hist_h;
};

struct Config;
void explorer_create(Explorer* ex, const Config* c, int N);
void explorer_destroy(Explorer* ex);
ExploreParams explorer_params(const Explorer* ex, uint32_t seed, uint32_t step, const unsigned char* ended_d,
                              const unsigned char* ended_t, const int* ep_step);
void explorer_update_depth(Explorer* ex, const int* ep_step_buf, long total_rows, gpuStream_t st);

// ------------------------------------------------------ Q / targets / buffers
__global__ void k_retrace_q(const float* q, const unsigned char* mask, int rows, ActionHeads heads, float* V,
                            const int* act, float* q_act, float* gap, float* pi, float target_tau);

__host__ __device__ __forceinline__ float enc_unbiased(const float* tab, const BinSpec& b, float G) {
    if (G <= tab[0]) return -b.R;
    if (G >= tab[ENC_N - 1]) return b.R;
    int lo = 0, hi = ENC_N - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (tab[mid] <= G) lo = mid; else hi = mid;
    }
    float t = (G - tab[lo]) / fmaxf(tab[hi] - tab[lo], 1e-30f);
    return -b.R + (lo + t) * (2.0f * b.R / (ENC_N - 1));
}
void hl_gauss_host(float y, BinSpec b, float sigma_ratio, float* out);
void enc_table_host(BinSpec b, float sigma_ratio, float* tab);

__global__ void k_retrace_returns(const float* rew, const float* done, const float* trunc, const float* V,
                                  const float* q_act, const float* gap, const float* pi, const float* mu,
                                  float* ret, int T, int N, float gamma, float lam, float alpha);

struct Rollout {
    int T, N, obs_row_bytes, action_dim, mask_bytes, H;
    unsigned char* obs;
    unsigned char* mask;
    int* act;
    float* V;
    float* q_act;
    float* rew;
    float* done;
    float* trunc;
    float* ret;
    float* gap;
    float* pi;
    float* mu;
    unsigned char* expl;
    int* ep_step;
    int GL;
    float* h0;
};

struct Minibatch {
    int M;
    unsigned char* obs;
    unsigned char* mask;
    unsigned char* expl;
    int* act;
    float* ret;
    float* done;
    float* trunc;
    int* env;
};

void rollout_alloc(Rollout* r, int T, int N, int obs_row_bytes, int action_dim, int mask_bytes, int H, int GL);
void rollout_free(Rollout* r);

__global__ void k_gather(Rollout r, Minibatch mb, int offset, uint32_t total, int half_bits, const uint32_t* key_ptr);
__global__ void k_gather_seq(Rollout r, Minibatch mb, int env_off, int E, int half_bits, const uint32_t* key_ptr);
__global__ void k_store_step(const float* rew_h, const unsigned char* done_h, const unsigned char* trunc_h, float* rew,
                             float* done, float* trunc, int* ep_step_cur, int* ep_step_slot, int n, float clip,
                             float scale);
__global__ void k_add(float* dst, const float* src, int n);
__global__ void k_bn_move(const float* mean, const float* var, float* run_mean, float* run_var, float mom, int D);

template <typename F>
__global__ void k_gru_reset(float* h, const F* done, const F* trunc, int L, int B, int H) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)L * B * H) return;
    int row = (i / H) % B;
    if (done[row] || trunc[row]) h[i] = 0.0f;
}
