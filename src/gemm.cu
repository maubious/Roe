// gemm.cu — BLASLt / WMMA / generic GEMM kernels and per-shape autotuner.
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#include "cache.h"
#include "gemm.cuh"

static inline bool gemm_is_fwd(int kind) { return kind == GEMM_FWD || kind == GEMM_FWD16; }

struct GemmCtx {
    GemmLane lanes[GEMM_LANES];
    long partial_cap;
    float* tune_out;
    long tune_cap;
    act_t* tune_ops;
    long tune_ops_cap;
    GemmPlan plans[GEMM_MAX_PLANS];
    int nplans;
    char device[256];
    int initialized;
};

static GemmCtx g_gemm;
static pthread_mutex_t g_plan_mu = PTHREAD_MUTEX_INITIALIZER;

__global__ void k_reduce_partials(const float* P, float* out, long n, int S, float beta) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    int k = 0;
    for (; k + 8 <= S; k += 8) {
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; j++) x[j] = P[(long)(k + j) * n + i];
#pragma unroll
        for (int j = 0; j < 8; j++) s += x[j];
    }
    for (; k < S; k++) s += P[(long)k * n + i];
    out[i] = beta != 0.0f ? beta * out[i] + s : s;
}

#define GG_TM 64
#define GG_TN 64
#define GG_TK 16
__global__ void k_gemm_generic(const act_t* A, long sam, long sak, const act_t* Bm, long sbk,
                               long sbn, float* C, long ldc, long slice_stride, int M, int N, int K,
                               int k_per_slice, float beta, const float* bias) {
    __shared__ float As[GG_TK][GG_TM + 1];
    __shared__ float Bs[GG_TK][GG_TN + 1];
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    int m0 = blockIdx.x * GG_TM, n0 = blockIdx.y * GG_TN;
    int kb = blockIdx.z * k_per_slice, ke = min(K, kb + k_per_slice);
    float acc[4][4] = {{0}};
    for (int k0 = kb; k0 < ke; k0 += GG_TK) {
        for (int i = threadIdx.x; i < GG_TK * GG_TM; i += blockDim.x) {
            int kk = i / GG_TM, mm = i % GG_TM;
            int gm = m0 + mm, gk = k0 + kk;
            As[kk][mm] = (gm < M && gk < ke) ? act2f(A[gm * sam + gk * sak]) : 0.0f;
        }
        for (int i = threadIdx.x; i < GG_TK * GG_TN; i += blockDim.x) {
            int kk = i / GG_TN, nn = i % GG_TN;
            int gn = n0 + nn, gk = k0 + kk;
            Bs[kk][nn] = (gn < N && gk < ke) ? act2f(Bm[gk * sbk + gn * sbn]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < GG_TK; kk++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
            for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx + 16 * j];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    float* Cz = C + blockIdx.z * slice_stride;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            int gm = m0 + ty + 16 * i, gn = n0 + tx + 16 * j;
            if (gm < M && gn < N) {
                long o = (long)gm * ldc + gn;
                float v = acc[i][j] + (bias ? bias[gn] : 0.0f);
                Cz[o] = beta == 0.0f ? v : beta * Cz[o] + v;
            }
        }
}

void gemm_generic(int kind, int B, int in, int out, int S, const act_t* p0, const act_t* p1, float* C, float beta,
                  gpuStream_t st, const float* bias) {
    dim3 blk(256);
    if (kind == GEMM_FWD) {
        dim3 g((B + GG_TM - 1) / GG_TM, (out + GG_TN - 1) / GG_TN, 1);
        k_gemm_generic<<<g, blk, 0, st>>>(p0, in, 1, p1, 1, in, C, out, 0, B, out, in, in, beta, bias);
    } else if (kind == GEMM_DX) {
        dim3 g((B + GG_TM - 1) / GG_TM, (in + GG_TN - 1) / GG_TN, 1);
        k_gemm_generic<<<g, blk, 0, st>>>(p0, out, 1, p1, in, 1, C, in, 0, B, in, out, out, beta, NULL);
    } else {
        int kps = (B + S - 1) / S;
        dim3 g((out + GG_TM - 1) / GG_TM, (in + GG_TN - 1) / GG_TN, S);
        k_gemm_generic<<<g, blk, 0, st>>>(p0, 1, out, p1, in, 1, C, in, (long)in * out, out, in, B, kps,
                                          S > 1 ? 0.0f : beta, NULL);
    }
}

#include "wmma.cuh"

#ifdef ROE_HAS_WMMA
void gemm_wmma_f32(int kind, int B, int in, int out, int S, const act_t* p0, const act_t* p1, float* C, float beta,
                   gpuStream_t st, const float* bias) {
    gemm_wmma(kind, B, in, out, S, p0, p1, C, beta, st, bias);
}
#endif

static void gemm_custom(const GemmPlan* pl, int S, const act_t* p0, const act_t* p1, float* C, float beta,
                        gpuStream_t st, const float* bias = NULL) {
#ifdef ROE_HAS_WMMA
    if (pl->algo_idx == -2) {
        gemm_wmma(pl->kind, pl->B, pl->in, pl->out, S, p0, p1, C, beta, st, bias);
        return;
    }
#endif
    gemm_generic(pl->kind, pl->B, pl->in, pl->out, S, p0, p1, C, beta, st, bias);
}

static int gemm_heuristics(GemmLane* lane, GemmPlan* pl, ltResult_t* res) {
    assert(lane != NULL && lane->lt != NULL);
    ltOp_t ta, tb;
    int m, n, k, lda, ldb, ldc;
    long sa = 0, sb = 0, sc = 0;
    if (gemm_is_fwd(pl->kind)) {
        ta = LT_OP_T, tb = LT_OP_N, m = pl->out, n = pl->B, k = pl->in, lda = pl->in, ldb = pl->in, ldc = pl->out;
    } else if (pl->kind == GEMM_DX) {
        ta = LT_OP_N, tb = LT_OP_N, m = pl->in, n = pl->B, k = pl->out, lda = pl->in, ldb = pl->out, ldc = pl->in;
    } else {
        int chunk = pl->B / pl->S;
        ta = LT_OP_N, tb = LT_OP_T, m = pl->in, n = pl->out, k = chunk, lda = pl->in, ldb = pl->out, ldc = pl->in;
        sa = (long)chunk * pl->in, sb = (long)chunk * pl->out, sc = (long)pl->in * pl->out;
    }
    if (ltDescCreate(&pl->desc) != 0) {
        fprintf(stderr, "BLASLt descriptor creation failed\n");
        exit(1);
    }
    ltDescSet(pl->desc, LT_TRANSA, &ta, sizeof(ta));
    ltDescSet(pl->desc, LT_TRANSB, &tb, sizeof(tb));
    if (gemm_is_fwd(pl->kind)) {
        uint32_t epi = LT_EPI_BIAS;
        int32_t bt = LT_R_32F;
        ltDescSet(pl->desc, LT_EPILOGUE, &epi, sizeof(epi));
        ltDescSet(pl->desc, LT_BIAS_TYPE, &bt, sizeof(bt));
    }
    ltLayoutCreate(&pl->la, LT_ACT, ta == LT_OP_N ? m : k, ta == LT_OP_N ? k : m, lda);
    ltLayoutCreate(&pl->lb, LT_ACT, tb == LT_OP_N ? k : n, tb == LT_OP_N ? n : k, ldb);
    ltLayoutCreate(&pl->lc, pl->kind == GEMM_FWD16 ? LT_ACT : LT_R_32F, m, n, ldc);
    if (pl->S > 1) {
        int32_t bc = pl->S;
        int64_t st[3] = {sa, sb, sc};
        ltLayout_t L[3] = {pl->la, pl->lb, pl->lc};
        for (int i = 0; i < 3; i++) {
            ltLayoutSet(L[i], LT_BATCH_COUNT, &bc, sizeof(bc));
            ltLayoutSet(L[i], LT_BATCH_STRIDE, &st[i], sizeof(st[i]));
        }
    }
    ltPref_t pref;
    BLAS_CHECK(ltPrefCreate(&pref));
    uint64_t wsz = GEMM_WS_BYTES;
    BLAS_CHECK(ltPrefSet(pref, LT_PREF_WORKSPACE, &wsz, sizeof(wsz)));
    int cnt = 0;
    ltHeuristic(lane->lt, pl->desc, pl->la, pl->lb, pl->lc, pl->lc, pref, GEMM_MAX_ALGOS, res, &cnt);
    ltPrefDestroy(pref);
    return cnt;
}

static void gemm_launch(GemmLane* lane, GemmPlan* pl, const void* A, const void* Bm, float* C, float beta,
                        gpuStream_t st) {
    assert(lane != NULL && lane->lt != NULL && lane->ws != NULL);
    const float one = 1.0f;
    BLAS_CHECK(ltMatmul(lane->lt, pl->desc, &one, A, pl->la, Bm, pl->lb, &beta, C, pl->lc, C, pl->lc, &pl->algo,
                        lane->ws, GEMM_WS_BYTES, st));
}

static float gemm_time(GemmLane* lane, GemmPlan* pl, const void* A, const void* Bm, float* C, int reps,
                       const act_t* p0 = NULL, const act_t* p1 = NULL) {
    gpuEvent_t e0, e1;
    GPU_CHECK(gpuEventCreateTimed(&e0));
    GPU_CHECK(gpuEventCreateTimed(&e1));
    long n = (long)pl->in * pl->out;
    int generic = pl->algo_idx < 0;
    const float* tb = gemm_is_fwd(pl->kind) ? C : NULL;
    for (int i = 0; i < 2; i++) {
        if (generic) gemm_custom(pl, pl->S, p0, p1, C, 0.0f, 0, tb);
        else gemm_launch(lane, pl, A, Bm, C, 0.0f, 0);
    }
    GPU_CHECK(gpuEventRecord(e0, 0));
    for (int i = 0; i < reps; i++) {
        if (generic) gemm_custom(pl, pl->S, p0, p1, C, 0.0f, 0, tb);
        else gemm_launch(lane, pl, A, Bm, C, 0.0f, 0);
        if (pl->kind == GEMM_DW && pl->S > 1)
            k_reduce_partials<<<(int)((n + 255) / 256), 256, 0, 0>>>(C, C, n, pl->S, 0.0f);
    }
    GPU_CHECK(gpuEventRecord(e1, 0));
    GPU_CHECK(gpuEventSynchronize(e1));
    float ms;
    GPU_CHECK(gpuEventElapsedTime(&ms, e0, e1));
    GPU_CHECK(gpuEventDestroy(e0));
    GPU_CHECK(gpuEventDestroy(e1));
    return ms / reps;
}

void gemm_init() {
    pthread_mutex_lock(&g_plan_mu);
    if (g_gemm.initialized) {
        pthread_mutex_unlock(&g_plan_mu);
        return;
    }
    g_gemm.partial_cap = 1l << 23;
    for (int l = 0; l < GEMM_LANES; l++) {
        g_gemm.lanes[l].lane = l;
        if (ltCreate(&g_gemm.lanes[l].lt) != 0) {
            fprintf(stderr, "BLASLt init failed\n");
            exit(1);
        }
        GPU_CHECK(gpuMalloc(&g_gemm.lanes[l].ws, GEMM_WS_BYTES));
        GPU_CHECK(gpuMalloc(&g_gemm.lanes[l].partial, sizeof(float) * g_gemm.partial_cap));
    }
    g_gemm.tune_cap = 0, g_gemm.tune_out = NULL;
    g_gemm.tune_ops_cap = 0, g_gemm.tune_ops = NULL;
#ifdef ROE_FP32
    const char* prec = "fp32";
#else
    const char* prec = "bf16";
#endif
#ifdef ROE_HIP
    hipDeviceProp_t prop;
    GPU_CHECK(hipGetDeviceProperties(&prop, 0));
    snprintf(g_gemm.device, sizeof(g_gemm.device), "%s %s %s", prop.name, prop.gcnArchName, prec);
#else
    cudaDeviceProp prop;
    GPU_CHECK(cudaGetDeviceProperties(&prop, 0));
    snprintf(g_gemm.device, sizeof(g_gemm.device), "%s sm%d%d %s", prop.name, prop.major, prop.minor, prec);
#endif
    for (char* c = g_gemm.device; *c; c++)
        if (*c == '|' || *c == '\n') *c = ' ';
    g_gemm.initialized = 1;
    pthread_mutex_unlock(&g_plan_mu);
}

GemmLane* gemm_lane(int lane) {
    assert(lane >= 0 && lane < GEMM_LANES);
    if (!g_gemm.initialized) gemm_init();
    return &g_gemm.lanes[lane];
}

const char* gemm_device_name() {
    if (!g_gemm.initialized) gemm_init();
    return g_gemm.device;
}

GemmPlan* gemm_plan(GemmLane* lane, int kind, int B, int in, int out, const act_t* p0, const act_t* p1) {
    assert(lane != NULL);
    pthread_mutex_lock(&g_plan_mu);
    for (int i = 0; i < g_gemm.nplans; i++) {
        GemmPlan* pl = &g_gemm.plans[i];
        if (pl->kind == kind && pl->B == B && pl->in == in && pl->out == out && pl->lane == lane->lane) {
            pthread_mutex_unlock(&g_plan_mu);
            return pl;
        }
    }
    assert(g_gemm.nplans < GEMM_MAX_PLANS);
    GemmPlan* pl = &g_gemm.plans[g_gemm.nplans++];
    memset(pl, 0, sizeof(*pl));
    pl->kind = kind, pl->B = B, pl->in = in, pl->out = out, pl->lane = lane->lane;
    ltResult_t res[GEMM_MAX_ALGOS];
    std::string cache_path = roe_cache_dir() + "/gemm_tune_v3.txt";
    int S_cached = 0, a_cached = 0, found = 0;
    if (FILE* f = fopen(cache_path.c_str(), "r")) {
        char line[512];
        while (fgets(line, sizeof(line), f)) {
            char dev[256];
            int k, b, i, o, s, a;
            if (sscanf(line, "%255[^|]|%d %d %d %d %d %d", dev, &k, &b, &i, &o, &s, &a) == 7 &&
                strcmp(dev, g_gemm.device) == 0 && k == kind && b == B && i == in && o == out)
                S_cached = s, a_cached = a, found = 1;
        }
        fclose(f);
    }
    if (found) {
        assert(kind != GEMM_DW || S_cached == 1 || (long)S_cached * in * out <= g_gemm.partial_cap);
        pl->S = S_cached;
        if (a_cached < 0) {
            pl->algo_idx = a_cached, pl->ready = 1;
            pthread_mutex_unlock(&g_plan_mu);
            return pl;
        }
        int n = gemm_heuristics(lane, pl, res);
        if (a_cached < n) {
            pl->algo = res[a_cached].algo, pl->algo_idx = a_cached, pl->ready = 1;
            pthread_mutex_unlock(&g_plan_mu);
            return pl;
        }
    }
    long n_out = kind == GEMM_DW ? (long)in * out : (long)B * (gemm_is_fwd(kind) ? out : in);
    int Ss[8], nS = 0;
    Ss[nS++] = 1;
    if (kind == GEMM_DW)
        for (int S = 2; S <= 128 && nS < 8; S *= 2)
            if (B % S == 0 && B / S >= 32 && (long)S * n_out <= g_gemm.partial_cap) Ss[nS++] = S;
    long need = n_out * (kind == GEMM_DW ? Ss[nS - 1] : 1);
    if (need > g_gemm.tune_cap) {
        if (g_gemm.tune_out) GPU_CHECK(gpuFree(g_gemm.tune_out));
        g_gemm.tune_cap = need;
        GPU_CHECK(gpuMalloc(&g_gemm.tune_out, sizeof(float) * need));
    }
    if (!p0 || !p1) {
        long need0 = (long)B * (in > out ? in : out), need1 = (long)B * in + (long)in * out;
        long total_ops = need0 + need1;
        if (total_ops > g_gemm.tune_ops_cap) {
            if (g_gemm.tune_ops) GPU_CHECK(gpuFree(g_gemm.tune_ops));
            g_gemm.tune_ops_cap = total_ops;
            GPU_CHECK(gpuMalloc(&g_gemm.tune_ops, sizeof(act_t) * total_ops));
            GPU_CHECK(gpuMemset(g_gemm.tune_ops, 0, sizeof(act_t) * total_ops));
        }
        p0 = g_gemm.tune_ops;
        p1 = g_gemm.tune_ops + need0;
    }
    const void *op_a = p1, *op_b = p0;
    float best = 1e30f;
    int bestS = 1, bestA = 0;
    for (int si = 0; si < nS; si++) {
        GemmPlan trial;
        memset(&trial, 0, sizeof(trial));
        trial.kind = kind, trial.B = B, trial.in = in, trial.out = out, trial.S = Ss[si];
        int n = gemm_heuristics(lane, &trial, res);
        if (gemm_is_fwd(kind)) {
            const float* zb = g_gemm.tune_out;
            ltDescSet(trial.desc, LT_BIAS_PTR, &zb, sizeof(zb));
        }
        for (int a = 0; a < n; a++) {
            trial.algo = res[a].algo, trial.algo_idx = a;
            float t = gemm_time(lane, &trial, op_a, op_b, g_gemm.tune_out, 10);
            if (t < best) best = t, bestS = Ss[si], bestA = a;
        }
        if (kind == GEMM_FWD16) {
            if (n == 0) {
                fprintf(stderr, "no BLASLt algorithm for an act_t-output GEMM (%d x %d x %d)\n", B, in, out);
                exit(1);
            }
            continue;
        }
        trial.algo_idx = -1;
        float t = gemm_time(lane, &trial, op_a, op_b, g_gemm.tune_out, 10, p0, p1);
        if (t < best) best = t, bestS = Ss[si], bestA = -1;
#ifdef ROE_HAS_WMMA
        if (strstr(g_gemm.device, "gfx11")) {
            trial.algo_idx = -2;
            t = gemm_time(lane, &trial, op_a, op_b, g_gemm.tune_out, 10, p0, p1);
            if (t < best) best = t, bestS = Ss[si], bestA = -2;
        }
#endif
    }
    pl->S = bestS;
    if (bestA < 0) {
        pl->algo_idx = bestA;
    } else {
        int n = gemm_heuristics(lane, pl, res);
        assert(n > 0);
        pl->algo_idx = bestA < n ? bestA : 0;
        pl->algo = res[pl->algo_idx].algo;
    }
    pl->ready = 1;
    if (FILE* f = fopen(cache_path.c_str(), "a")) {
        fprintf(f, "%s|%d %d %d %d %d %d\n", g_gemm.device, pl->kind, pl->B, pl->in, pl->out, pl->S, pl->algo_idx);
        fclose(f);
    }
    pthread_mutex_unlock(&g_plan_mu);
    return pl;
}

void gemm_fwd(GemmLane* lane, const act_t* X, const act_t* W, const float* bias, float* Y, int B, int in, int out,
              gpuStream_t st) {
    GemmPlan* pl = gemm_plan(lane, GEMM_FWD, B, in, out, X, W);
    if (pl->algo_idx < 0) {
        gemm_custom(pl, 1, X, W, Y, 0.0f, st, bias);
    } else {
        BLAS_CHECK(ltDescSet(pl->desc, LT_BIAS_PTR, &bias, sizeof(bias)));
        gemm_launch(lane, pl, W, X, Y, 0.0f, st);
    }
}

void gemm_fwd16(GemmLane* lane, const act_t* X, const act_t* W, const float* bias, act_t* Y, int B, int in, int out,
                gpuStream_t st) {
    GemmPlan* pl = gemm_plan(lane, GEMM_FWD16, B, in, out, X, W);
    BLAS_CHECK(ltDescSet(pl->desc, LT_BIAS_PTR, &bias, sizeof(bias)));
    gemm_launch(lane, pl, W, X, (float*)Y, 0.0f, st);
}

void gemm_dx(GemmLane* lane, const act_t* dY, const act_t* W, float* dX, int B, int in, int out, float beta,
             gpuStream_t st) {
    GemmPlan* pl = gemm_plan(lane, GEMM_DX, B, in, out, dY, W);
    if (pl->algo_idx < 0) gemm_custom(pl, 1, dY, W, dX, beta, st);
    else gemm_launch(lane, pl, W, dY, dX, beta, st);
}

void gemm_dw(GemmLane* lane, const act_t* dY, const act_t* X, float* dW, int B, int in, int out, float beta,
             gpuStream_t st) {
    GemmPlan* pl = gemm_plan(lane, GEMM_DW, B, in, out, dY, X);
    long n = (long)in * out;
    if (pl->algo_idx < 0) {
        if (pl->S == 1) {
            gemm_custom(pl, 1, dY, X, dW, beta, st);
            return;
        }
        gemm_custom(pl, pl->S, dY, X, lane->partial, 0.0f, st);
        k_reduce_partials<<<(int)((n + 255) / 256), 256, 0, st>>>(lane->partial, dW, n, pl->S, beta);
        return;
    }
    if (pl->S == 1) {
        gemm_launch(lane, pl, X, dY, dW, beta, st);
        return;
    }
    gemm_launch(lane, pl, X, dY, lane->partial, 0.0f, st);
    k_reduce_partials<<<(int)((n + 255) / 256), 256, 0, st>>>(lane->partial, dW, n, pl->S, beta);
}
