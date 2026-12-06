// pqn/kernels.cu — PQN CUDA/HIP kernels and host drivers.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ad/program.h"
#include "config.h"
#include "pqn/kernels.cuh"

// ------------------------------------------------------------ observation norm
__global__ void k_obs_merge(ObsNorm n, float var_eps) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n.D) return;
    double bc = (double)*n.bcount;
    if (bc > 0) {
        double bm = (double)n.bsum[d] / bc;
        double bv = fmax((double)n.bsumsq[d] / bc - bm * bm, 0.0);
        double c = *n.count;
        double tot = c + bc;
        double delta = bm - n.mean[d];
        double m2 = n.var[d] * c + bv * bc + delta * delta * c * bc / tot;
        n.mean[d] += delta * bc / tot;
        n.var[d] = m2 / tot;
    }
    n.shift[d] = (float)n.mean[d];
    n.scale[d] = (float)(1.0 / sqrt(n.var[d] + var_eps));
    n.bsum[d] = 0.0f;
    n.bsumsq[d] = 0.0f;
}

__global__ void k_obs_merge_count(ObsNorm n) {
    *n.count += (double)*n.bcount;
    *n.bcount = 0.0f;
}

static void gpu_alloc_zero(void** p, size_t bytes) {
    GPU_CHECK(gpuMalloc(p, bytes));
    GPU_CHECK(gpuMemset(*p, 0, bytes));
}

template <typename T>
static void gpu_alloc_fill(T** p, int n, T val) {
    T* host = (T*)malloc(sizeof(T) * n);
    for (int i = 0; i < n; i++) host[i] = val;
    GPU_CHECK(gpuMalloc(p, sizeof(T) * n));
    GPU_CHECK(gpuMemcpy(*p, host, sizeof(T) * n, gpuMemcpyHostToDevice));
    free(host);
}

void obsnorm_create(ObsNorm* n, int D) {
    memset(n, 0, sizeof(*n));
    n->D = D;
    gpu_alloc_zero((void**)&n->mean, sizeof(double) * D);
    gpu_alloc_fill(&n->var, D, 1.0);
    gpu_alloc_zero((void**)&n->count, sizeof(double));
    gpu_alloc_fill(&n->scale, D, 1.0f);
    gpu_alloc_zero((void**)&n->shift, sizeof(float) * D);
    gpu_alloc_zero((void**)&n->bsum, sizeof(float) * D);
    gpu_alloc_zero((void**)&n->bsumsq, sizeof(float) * D);
    gpu_alloc_zero((void**)&n->bcount, sizeof(float));
    gpu_alloc_zero((void**)&n->done, sizeof(unsigned) * (D / 128 + 1));
}

void obsnorm_free(ObsNorm* n) {
    for (void* p : {(void*)n->mean, (void*)n->var, (void*)n->count, (void*)n->scale, (void*)n->shift, (void*)n->bsum,
                    (void*)n->bsumsq, (void*)n->bcount, (void*)n->part, (void*)n->done})
        if (p) GPU_CHECK(gpuFree(p));
    memset(n, 0, sizeof(*n));
}

void obsnorm_merge(ObsNorm* n, float var_eps, gpuStream_t st) {
    k_obs_merge<<<(n->D + 127) / 128, 128, 0, st>>>(*n, var_eps);
    k_obs_merge_count<<<1, 1, 0, st>>>(*n);
}

// -------------------------------------------------------------- exploration
__device__ __forceinline__ int head_argmax(const float* q, const unsigned char* m, int sz) {
    int g = -1;
    for (int k = 0; k < sz; k++) {
        if (m && !m[k]) continue;
        if (g < 0 || q[k] > q[g]) g = k;
    }
    return g;
}

__global__ void k_eps_act(const float* q, const unsigned char* mask, int rows, ActionHeads heads, ExploreParams p,
                          int* act_dev, int* act_host, unsigned char* expl, float* mu) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* qr = q + (long)row * heads.total;
    const unsigned char* mr = mask ? mask + (long)row * heads.total : NULL;
    assert(p.eps_max >= 0.0f && p.eps_max <= 1.0f);
    assert(p.eps_ratio > 0.0f && p.eps_ratio <= 1.0f);
    float e = p.eps_max;
    if (p.eps_ratio < 1.0f && rows > 1) e *= powf(p.eps_ratio, (float)row / (float)(rows - 1));
    if (p.depth_w) e = fminf(e * p.depth_w[depth_bin(p.ep_step[row], p.depth_bins)], 1.0f);
    int left = 0;
    if (p.ez_left) {
        assert(heads.n == 1 && !mr);
        left = p.ez_left[row];
        if ((p.ended_d && p.ended_d[row]) || (p.ended_t && p.ended_t[row])) left = 0;
    }
    bool was_sticky = (left > 0);
    bool explore = false;
    float u0 = 0.0f;
    if (left == 0 && e > 0.0f) {
        u0 = uniform01(p.seed, p.step, (uint32_t)row);
        explore = u0 < e;
    }
    bool deviated = false;
    float inv_prod_legal = 1.0f;
    for (int h = 0; h < heads.n; h++) {
        int off = heads.offs[h], sz = heads.sizes[h];
        const unsigned char* mh = mr ? mr + off : NULL;
        int g = head_argmax(qr + off, mh, sz);
        assert(g >= 0);
        int legal_n = sz;
        if (mh) {
            legal_n = 0;
            for (int k = 0; k < sz; k++) legal_n += mh[k] != 0;
            assert(legal_n > 0);
        }
        inv_prod_legal *= 1.0f / (float)legal_n;
        int a = g;
        if (left > 0) {
            a = p.ez_act[row];
            left--;
        } else if (explore) {
            float u = h == 0 ? (u0 / e) : uniform01(p.seed ^ (0x9E3779B9u * (uint32_t)h), p.step, (uint32_t)row);
            if (!mh) {
                a = min((int)(u * sz), sz - 1);
            } else {
                int pick = min((int)(u * legal_n), legal_n - 1);
                for (int k = 0; k < sz; k++) {
                    if (mh[k] && pick-- == 0) {
                        a = k;
                        break;
                    }
                }
            }
            if (p.ez_left) {
                float d = p.ez_ladder && rows > 1 ? p.ez_depth * (float)row / (float)(rows - 1) : p.ez_depth;
                float u2 = uniform01(p.seed ^ 0x2C1B3C6Du, p.step, (uint32_t)row) + 2.9802322e-8f;
                float n = d > 0.0f ? floorf(powf(u2, -d)) : 1.0f;
                left = (int)fminf(n, (float)EZ_MAX) - 1;
                p.ez_act[row] = a;
            }
        }
        if (a != g) deviated = true;
        if (act_dev) act_dev[(long)row * heads.n + h] = a;
        if (act_host) act_host[(long)row * heads.n + h] = a;
    }
    if (p.ez_left) p.ez_left[row] = left;
    if (expl) expl[row] = deviated ? 1 : 0;
    if (mu) {
        if (was_sticky) {
            mu[row] = 1.0f;
        } else {
            mu[row] = deviated ? (e * inv_prod_legal) : ((1.0f - e) + e * inv_prod_legal);
        }
    }
}

__global__ void k_depth_hist(const int* ep_step, long n, int bins, unsigned int* hist) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&hist[depth_bin(ep_step[i], bins)], 1u);
}

void depth_bin_widths(int bins, double* width) {
    for (int b = 0; b < bins; b++) width[b] = 0.0;
    for (int t = 0; t < (1 << 16); t++) width[depth_bin(t, bins)] += 1.0;
}

void host_depth_weights(const double* v, const double* width, int bins, float alpha, float* w) {
    double tot = 0.0, wid = 0.0;
    for (int b = 0; b < bins; b++)
        if (v[b] > 0.0) tot += v[b], wid += width[b];
    double floor_d = wid > 0.0 ? 0.01 * tot / wid : 1e-12, num = 0.0;
    for (int b = 0; b < bins; b++) {
        double d = width[b] > 0.0 ? v[b] / width[b] : 0.0;
        w[b] = (float)pow(d + floor_d + 1e-30, -(double)alpha);
        num += v[b] * w[b];
    }
    double k = num > 0.0 ? tot / num : 1.0;
    for (int b = 0; b < bins; b++) w[b] = (float)(w[b] * k);
}

void explorer_create(Explorer* ex, const Config* c, int N) {
    memset(ex, 0, sizeof(*ex));
    ex->eps_max = cfg_float(c, "pqn.eps_max");
    ex->eps_ratio = cfg_float(c, "pqn.eps_ratio");
    assert(ex->eps_max >= 0.0f && ex->eps_max <= 1.0f);
    assert(ex->eps_ratio > 0.0f && ex->eps_ratio <= 1.0f);
    ex->ez_depth = cfg_float(c, "pqn.ez_depth");
    ex->ez_ladder = cfg_int(c, "pqn.ez_ladder");
    ex->depth_alpha = cfg_float(c, "pqn.depth_alpha");
    ex->depth_bins = cfg_int(c, "pqn.depth_bins");
    ex->depth_decay = cfg_float(c, "pqn.depth_decay");
    if (!(ex->depth_alpha >= 0.0f) || ex->depth_bins < 1 || !(ex->depth_decay >= 0.0f && ex->depth_decay < 1.0f)) {
        fprintf(stderr, "pqn.depth_alpha >= 0, depth_bins >= 1 and depth_decay in [0, 1) required\n");
        exit(1);
    }
    if (!(ex->ez_depth >= 0.0f)) {
        fprintf(stderr, "pqn.ez_depth must be >= 0\n");
        exit(1);
    }
    if (ex->depth_alpha > 0.0f) {
        int nb = ex->depth_bins;
        ex->depth_v = (double*)calloc(nb, sizeof(double));
        ex->depth_width = (double*)calloc(nb, sizeof(double));
        depth_bin_widths(nb, ex->depth_width);
        GPU_CHECK(gpuHostAlloc((void**)&ex->depth_w_h, sizeof(float) * nb));
        GPU_CHECK(gpuHostAlloc((void**)&ex->depth_hist_h, sizeof(unsigned int) * nb));
        GPU_CHECK(gpuMalloc(&ex->depth_w, sizeof(float) * nb));
        GPU_CHECK(gpuMalloc(&ex->depth_hist, sizeof(unsigned int) * nb));
        for (int b = 0; b < nb; b++) ex->depth_w_h[b] = 1.0f;
        GPU_CHECK(gpuMemcpy(ex->depth_w, ex->depth_w_h, sizeof(float) * nb, gpuMemcpyHostToDevice));
    }
    if (ex->ez_depth > 0.0f) {
        gpu_alloc_zero((void**)&ex->ez_left, sizeof(int) * N);
        GPU_CHECK(gpuMalloc(&ex->ez_act, sizeof(int) * N));
    }
}

void explorer_destroy(Explorer* ex) {
    for (void* p : {(void*)ex->ez_left, (void*)ex->ez_act, (void*)ex->depth_w, (void*)ex->depth_hist})
        if (p) GPU_CHECK(gpuFree(p));
    for (void* p : {(void*)ex->depth_w_h, (void*)ex->depth_hist_h})
        if (p) GPU_CHECK(gpuFreeHost(p));
    free(ex->depth_v);
    free(ex->depth_width);
    memset(ex, 0, sizeof(*ex));
}

ExploreParams explorer_params(const Explorer* ex, uint32_t seed, uint32_t step, const unsigned char* ended_d,
                              const unsigned char* ended_t, const int* ep_step) {
    return {ex->eps_max, ex->eps_ratio, seed, step, ex->ez_left, ex->ez_act, ended_d, ended_t,
            ex->ez_depth, ex->ez_ladder, ep_step, ex->depth_w, ex->depth_bins};
}

void explorer_update_depth(Explorer* ex, const int* ep_step_buf, long total_rows, gpuStream_t st) {
    if (!ex->depth_w) return;
    int nb = ex->depth_bins;
    GPU_CHECK(gpuMemsetAsync(ex->depth_hist, 0, sizeof(unsigned int) * nb, st));
    k_depth_hist<<<(unsigned)((total_rows + NN_BLOCK - 1) / NN_BLOCK), NN_BLOCK, 0, st>>>(ep_step_buf, total_rows, nb,
                                                                                          ex->depth_hist);
    GPU_CHECK(gpuMemcpyAsync(ex->depth_hist_h, ex->depth_hist, sizeof(unsigned int) * nb, gpuMemcpyDeviceToHost, st));
    GPU_CHECK(gpuStreamSynchronize(st));
    for (int b = 0; b < nb; b++) ex->depth_v[b] = ex->depth_decay * ex->depth_v[b] + ex->depth_hist_h[b];
    host_depth_weights(ex->depth_v, ex->depth_width, nb, ex->depth_alpha, ex->depth_w_h);
    GPU_CHECK(gpuMemcpyAsync(ex->depth_w, ex->depth_w_h, sizeof(float) * nb, gpuMemcpyHostToDevice, st));
}

// ------------------------------------------------------ Q / targets / buffers
__global__ void k_retrace_q(const float* q, const unsigned char* mask, int rows, ActionHeads heads, float* V,
                            const int* act, float* q_act, float* gap, float* pi, float target_tau) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* qr = q + (long)row * heads.total;
    const unsigned char* mr = mask ? mask + (long)row * heads.total : NULL;
    float vsum = 0.0f, qsum = 0.0f, gsum = 0.0f, pi_prod = 1.0f;
    for (int h = 0; h < heads.n; h++) {
        int off = heads.offs[h], sz = heads.sizes[h];
        const float* qh = qr + off;
        const unsigned char* mh = mr ? mr + off : NULL;
        int g = head_argmax(qh, mh, sz);
        float m = g >= 0 ? qh[g] : -INFINITY;
        int ah = act ? act[(long)row * heads.n + h] : g;
        float qa = (ah >= 0 && ah < sz) ? qh[ah] : m;
        if (target_tau <= 0.0f) {
            vsum += m;
            qsum += qa;
            gsum += m - qa;
            if (act) pi_prod *= (ah == g) ? 1.0f : 0.0f;
        } else {
            float Z = 0.0f, eq_sum = 0.0f;
            for (int k = 0; k < sz; k++) {
                if (mh && !mh[k]) continue;
                float w = expf((qh[k] - m) / target_tau);
                Z += w;
                eq_sum += w * qh[k];
            }
            float z_safe = fmaxf(Z, 1e-30f);
            float vh = eq_sum / z_safe;
            float pih = expf((qa - m) / target_tau) / z_safe;
            vsum += vh;
            qsum += qa;
            gsum += m - qa;
            if (act) pi_prod *= pih;
        }
    }
    float inv = 1.0f / (float)heads.n;
    V[row] = vsum * inv;
    if (act && q_act) q_act[row] = qsum * inv;
    if (act && gap) gap[row] = gsum * inv;
    if (act && pi) pi[row] = pi_prod;
}

void hl_gauss_host(float y, BinSpec b, float sigma_ratio, float* out) {
    float w = 2.0f * b.R / (b.K - 1), sigma = sigma_ratio * w;
    float inv = 1.0f / (sqrtf(2.0f) * sigma);
    float Z = erff((b.R + 0.5f * w - y) * inv) - erff((-b.R - 0.5f * w - y) * inv);
    for (int k = 0; k < b.K; k++) {
        float e0 = -b.R + (k - 0.5f) * w, e1 = e0 + w;
        out[k] = (erff((e1 - y) * inv) - erff((e0 - y) * inv)) / Z;
    }
}

void enc_table_host(BinSpec b, float sigma_ratio, float* tab) {
    float* p = (float*)malloc(sizeof(float) * b.K);
    double w = 2.0 * b.R / (b.K - 1);
    for (int j = 0; j < ENC_N; j++) {
        hl_gauss_host(-b.R + j * (2.0f * b.R / (ENC_N - 1)), b, sigma_ratio, p);
        double m = 0.0;
        for (int k = 0; k < b.K; k++) {
            double c = -b.R + k * w;
            m += p[k] * (c < 0 ? -expm1(-c) : expm1(c));
        }
        tab[j] = (float)m;
    }
    for (int j = 1; j < ENC_N; j++) assert(tab[j] > tab[j - 1]);
    free(p);
}

__global__ void k_retrace_returns(const float* rew, const float* done, const float* trunc, const float* V,
                                  const float* q_act, const float* gap, const float* pi, const float* mu,
                                  float* ret, int T, int N, float gamma, float lam, float alpha) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float G = 0.0f;
    for (int t = T - 1; t >= 0; t--) {
        long i = (long)t * N + n, j = (long)(t + 1) * N + n;
        float c = (t == T - 1 || trunc[j] > 0.0f) ? 0.0f : lam * fminf(1.0f, pi[j] / fmaxf(mu[j], 1e-8f));
        float boot = V[j] + c * (G - q_act[j]);
        G = rew[i] + gamma * (1.0f - done[i]) * boot;
        ret[i] = G - alpha * gap[i];
    }
}

__device__ __forceinline__ uint32_t feistel(uint32_t x, int half_bits, uint32_t key) {
    uint32_t mask = (1u << half_bits) - 1u;
    uint32_t L = x >> half_bits, R = x & mask;
    for (int r = 0; r < 4; r++) {
        uint32_t F = pcg_hash(R ^ (key + r * 0x9E3779B9u)) & mask;
        uint32_t nl = R;
        R = L ^ F;
        L = nl;
    }
    return (L << half_bits) | R;
}

__device__ __forceinline__ uint32_t shuffle_index(uint32_t i, uint32_t n, int half_bits, uint32_t key) {
    uint32_t x = feistel(i, half_bits, key);
    while (x >= n) x = feistel(x, half_bits, key);
    return x;
}

__device__ __forceinline__ void warp_copy(void* dst, const void* src, long n, int lane) {
    uintptr_t a = (uintptr_t)dst | (uintptr_t)src;
    long off = 0;
    if ((a & 15) == 0 && n >= 16) {
        long nv = n >> 4;
        for (long i = lane; i < nv; i += WARP_SIZE) ((uint4*)dst)[i] = ((const uint4*)src)[i];
        off = nv << 4;
    } else if ((a & 7) == 0 && n >= 8) {
        long nv = n >> 3;
        for (long i = lane; i < nv; i += WARP_SIZE) ((uint2*)dst)[i] = ((const uint2*)src)[i];
        off = nv << 3;
    } else if ((a & 3) == 0 && n >= 4) {
        long nv = n >> 2;
        for (long i = lane; i < nv; i += WARP_SIZE) ((uint32_t*)dst)[i] = ((const uint32_t*)src)[i];
        off = nv << 2;
    }
    for (long i = off + lane; i < n; i += WARP_SIZE) ((char*)dst)[i] = ((const char*)src)[i];
}

__device__ __forceinline__ void gather_row(const Rollout& r, const Minibatch& mb, int m, int t, int n, int lane) {
    long i = (long)t * r.N + n;
    warp_copy(mb.obs + (long)m * r.obs_row_bytes, r.obs + i * r.obs_row_bytes, r.obs_row_bytes, lane);
    if (r.mask_bytes > 0)
        warp_copy(mb.mask + (long)m * r.mask_bytes, r.mask + i * r.mask_bytes, r.mask_bytes, lane);
    if (r.action_dim == 1) {
        if (lane == 0) mb.act[m] = r.act[i];
    } else {
        warp_copy(mb.act + (long)m * r.action_dim, r.act + i * r.action_dim, sizeof(int) * r.action_dim, lane);
    }
    if (lane == 0) {
        if (mb.expl) mb.expl[m] = r.expl[i];
        mb.ret[m] = r.ret[i];
        mb.done[m] = r.done[i];
        mb.trunc[m] = r.trunc[i];
    }
}

__global__ void k_gather(Rollout r, Minibatch mb, int offset, uint32_t total, int half_bits, const uint32_t* key_ptr) {
    int m = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (m >= mb.M) return;
    uint32_t src = shuffle_index((uint32_t)(offset + m), total, half_bits, *key_ptr);
    gather_row(r, mb, m, src / r.N, src % r.N, lane);
}

__global__ void k_gather_seq(Rollout r, Minibatch mb, int env_off, int E, int half_bits, const uint32_t* key_ptr) {
    int m = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (m >= mb.M) return;
    int t = m / E, j = m % E;
    int n = (int)shuffle_index((uint32_t)(env_off + j), (uint32_t)r.N, half_bits, *key_ptr);
    gather_row(r, mb, m, t, n, lane);
    if (t == 0 && lane == 0) mb.env[j] = n;
}

__global__ void k_store_step(const float* rew_h, const unsigned char* done_h, const unsigned char* trunc_h, float* rew,
                             float* done, float* trunc, int* ep_step_cur, int* ep_step_slot, int n, float clip,
                             float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = rew_h[i];
    if (clip > 0.0f) x = fminf(fmaxf(x, -clip), clip);
    rew[i] = scale * x;
    float d = (float)done_h[i], tc = (float)trunc_h[i];
    done[i] = d;
    trunc[i] = tc;
    int s = ep_step_cur[i];
    ep_step_slot[i] = s;
    ep_step_cur[i] = (d > 0.0f || tc > 0.0f) ? 0 : (s + 1);
}

__global__ void k_add(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_bn_move(const float* mean, const float* var, float* run_mean, float* run_var, float mom, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    run_mean[d] = mom * run_mean[d] + (1.0f - mom) * mean[d];
    run_var[d] = mom * run_var[d] + (1.0f - mom) * var[d];
}

void rollout_alloc(Rollout* r, int T, int N, int obs_row_bytes, int action_dim, int mask_bytes, int H, int GL) {
    memset(r, 0, sizeof(*r));
    r->T = T, r->N = N, r->obs_row_bytes = obs_row_bytes, r->action_dim = action_dim, r->mask_bytes = mask_bytes;
    r->H = H;
    long S = (long)(T + 1) * N;
    r->GL = GL;
    if (GL) gpu_alloc_zero((void**)&r->h0, sizeof(float) * (long)GL * N * H);
    GPU_CHECK(gpuMalloc(&r->obs, S * obs_row_bytes));
    if (mask_bytes > 0) GPU_CHECK(gpuMalloc(&r->mask, S * mask_bytes));
    GPU_CHECK(gpuMalloc(&r->act, sizeof(int) * S * action_dim));
    GPU_CHECK(gpuMalloc(&r->V, sizeof(float) * S));
    GPU_CHECK(gpuMalloc(&r->q_act, sizeof(float) * S));
    GPU_CHECK(gpuMalloc(&r->rew, sizeof(float) * (long)T * N));
    GPU_CHECK(gpuMalloc(&r->done, sizeof(float) * (long)T * N));
    GPU_CHECK(gpuMalloc(&r->trunc, sizeof(float) * (long)T * N));
    GPU_CHECK(gpuMalloc(&r->ret, sizeof(float) * (long)T * N));
    GPU_CHECK(gpuMalloc(&r->gap, sizeof(float) * S));
    GPU_CHECK(gpuMalloc(&r->pi, sizeof(float) * S));
    GPU_CHECK(gpuMalloc(&r->mu, sizeof(float) * S));
    GPU_CHECK(gpuMalloc(&r->expl, S));
    GPU_CHECK(gpuMalloc(&r->ep_step, sizeof(int) * (long)T * N));
}

void rollout_free(Rollout* r) {
    for (void* p : {(void*)r->h0, (void*)r->obs, (void*)r->mask, (void*)r->act, (void*)r->V, (void*)r->q_act,
                    (void*)r->rew, (void*)r->done, (void*)r->trunc, (void*)r->ret, (void*)r->gap, (void*)r->pi,
                    (void*)r->mu, (void*)r->expl, (void*)r->ep_step})
        if (p) GPU_CHECK(gpuFree(p));
    memset(r, 0, sizeof(*r));
}

void FlatQDecoder::act(const void* prog, const unsigned char* mask_dev, int B, const void* explore, int* act_dev,
                       int* act_host, unsigned char* expl, float* mu_dev, void* stream) const {
    const float* q = (const float*)static_cast<const ad::Program*>(prog)->output("q");
    const ExploreParams& p = *static_cast<const ExploreParams*>(explore);
    k_eps_act<<<nn_grid(B), NN_BLOCK, 0, (gpuStream_t)stream>>>(q, mask_dev, B, heads, p, act_dev, act_host, expl,
                                                                mu_dev);
}

void FlatQDecoder::value(const void* prog, const unsigned char* mask_dev, int B, const int* act_dev, float* V_dev,
                         float* q_act_dev, float* gap_dev, float* pi_dev, float target_tau, void* stream) const {
    const float* q = (const float*)static_cast<const ad::Program*>(prog)->output("q");
    k_retrace_q<<<nn_grid(B), NN_BLOCK, 0, (gpuStream_t)stream>>>(q, mask_dev, B, heads, V_dev, act_dev, q_act_dev,
                                                                  gap_dev, pi_dev, target_tau);
}
