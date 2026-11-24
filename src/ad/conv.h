// conv.h — NHWC spatial primitives as extern ops using ExternOp::consts + #line.
#pragma once

#include <algorithm>
#include <cassert>
#include <map>
#include <string>
#include <vector>

#include "ad/api.h"

namespace ad {

inline constexpr const char* kConvIx =
    "template <bool B> struct IxT { typedef long T; };\n"
    "template <> struct IxT<true> { typedef int T; };\n"
    "typedef IxT<SMALL != 0>::T Ix;\n";

// obs [M, D] (leading P planes of N x N, row-major) -> [M * No * No, P * K * K] act_t.
inline Tensor im2col_grid(Tensor x, int P, int N, int K, int stride, int origin = 0, Site site = AD_SITE) {
    using HT = std::vector<HostTensor>;
    assert(x.shape().rank == 2);
    const long M = x.shape()[0], D = x.shape()[1], In = (long)N * N, PIn = P * In;
    assert(D >= PIn && K >= 1 && (K & 1) == 1 && stride >= 1);
    const long No = (N + stride - 1) / stride, Nc = No * No, KK = (long)K * K, KP = P * KK, pad = (K - 1) / 2;
    const bool small = M * std::max(D, Nc * KP) < (1L << 31);
    const bool use_lds = PIn * 4 <= 32768;
    const long KPU = (KP + 31) / 32;
    const std::map<std::string, int64_t> consts = {
        {"SMALL", small ? 1 : 0}, {"M", M},       {"D", D},       {"P", P},       {"N", N},
        {"In", In},               {"PIn", PIn},   {"K", K},       {"KK", KK},     {"KP", KP},
        {"KPU", KPU},             {"S", stride},  {"No", No},     {"Nc", Nc},     {"Org", origin},
        {"PAD", pad},             {"OUTR", Nc * KP}, {"TOT_F", M * Nc * KP}, {"TOT_B", M * D},
    };
    const Site fwd_site = AD_SITE;
    const std::string fwd_dev = std::string(kConvIx) + (use_lds ? R"(__device__ inline void im2col_grid(const act_t* x, act_t* y) {
__shared__ act_t sx[PIn];
const Ix r = blockIdx.x;
const act_t* xr = x + r * (Ix)D;
for (int i = threadIdx.x; i < PIn; i += 256) sx[i] = xr[i];
__syncthreads();
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
int kp_p[KPU], kp_di[KPU], kp_dj[KPU];
#pragma unroll
for (int u = 0; u < KPU; u++) {
const int kp = lane + u * 32;
if (kp < KP) {
const int kk = kp % KK;
kp_p[u] = (kp / KK) * In;
kp_di[u] = kk / K - PAD;
kp_dj[u] = kk % K - PAD;
}
}
act_t* yr = y + r * (Ix)OUTR;
for (int pos = warp; pos < Nc; pos += 8) {
const int bi = (pos / No) * S + Org, bj = (pos % No) * S + Org;
act_t* yp = yr + pos * KP;
#pragma unroll
for (int u = 0; u < KPU; u++) {
const int kp = lane + u * 32;
if (kp < KP) {
const int ii = bi + kp_di[u], jj = bj + kp_dj[u];
yp[kp] = ((unsigned)ii < (unsigned)N && (unsigned)jj < (unsigned)N) ? sx[kp_p[u] + ii * N + jj] : (act_t)0;
}
}
}
}
)" : R"(__device__ inline void im2col_grid(const act_t* x, act_t* y) {
const Ix idx = (Ix)blockIdx.x * 256 + threadIdx.x;
if (idx >= (Ix)TOT_F) return;
const Ix kp = idx % (Ix)KP, pos = idx / (Ix)KP, oj = pos % (Ix)No, oi = (pos / (Ix)No) % (Ix)No, r = pos / (Ix)Nc;
const int p = (int)(kp / KK), kk = (int)(kp % KK), di = kk / K, dj = kk % K;
const int ii = (int)oi * S + Org + di - PAD, jj = (int)oj * S + Org + dj - PAD;
y[idx] = ((unsigned)ii < (unsigned)N && (unsigned)jj < (unsigned)N) ? x[r * (Ix)D + (p * N + ii) * N + jj] : (act_t)0;
}
)");
    const Site dx_site = AD_SITE;
    ExternOp dx{"col2im_grid",
                {{x.shape(), DType::F32}},
                [=](const HT& in, HT& out) {
                    const auto& dy = in[0].v;
                    auto& dxv = out[0].v;
                    for (long r = 0; r < M; r++)
                        for (long oi = 0; oi < No; oi++)
                            for (long oj = 0; oj < No; oj++)
                                for (long p = 0; p < P; p++)
                                    for (long di = 0; di < K; di++) {
                                        long ii = oi * stride + origin + di - pad;
                                        if (ii < 0 || ii >= N) continue;
                                        for (long dj = 0; dj < K; dj++) {
                                            long jj = oj * stride + origin + dj - pad;
                                            if (jj < 0 || jj >= N) continue;
                                            dxv[r * D + (p * N + ii) * N + jj] +=
                                                dy[((r * Nc + oi * No + oj) * P + p) * KK + di * K + dj];
                                        }
                                    }
                },
                std::string(kConvIx) + R"(__device__ inline void col2im_grid(const float* dy, float* dx) {
const Ix idx = (Ix)blockIdx.x * 256 + threadIdx.x;
if (idx >= (Ix)TOT_B) return;
const Ix d = idx % (Ix)D, r = idx / (Ix)D;
if (d >= (Ix)PIn) { dx[idx] = 0.f; return; }
const int p = (int)(d / In), rem = (int)(d % In), ii = rem / N, jj = rem % N;
float acc = 0.f;
const int ri = ii + PAD - Org, rj = jj + PAD - Org;
const int oi0 = ri - (K - 1) > 0 ? (ri - (K - 1) + S - 1) / S : 0;
const int oi1 = ri >= 0 ? (ri / S < No ? ri / S : (int)No - 1) : -1;
const int oj0 = rj - (K - 1) > 0 ? (rj - (K - 1) + S - 1) / S : 0;
const int oj1 = rj >= 0 ? (rj / S < No ? rj / S : (int)No - 1) : -1;
for (int oi = oi0; oi <= oi1; oi++) {
const int di = ri - oi * S;
for (int oj = oj0; oj <= oj1; oj++) {
const int dj = rj - oj * S;
acc += dy[((r * (Ix)Nc + oi * No + oj) * P + p) * KK + di * K + dj];
}
}
dx[idx] = acc;
}
)",
                0,
                nullptr,
                0u,
                consts,
                dx_site};
    ExternOp fwd{"im2col_grid",
                 {{Shape{(int)(M * Nc), (int)KP}, DType::Act}},
                 [=](const HT& in, HT& out) {
                     const auto& xv = in[0].v;
                     auto& yv = out[0].v;
                     for (long r = 0; r < M; r++)
                         for (long oi = 0; oi < No; oi++)
                             for (long oj = 0; oj < No; oj++)
                                 for (long p = 0; p < P; p++)
                                     for (long di = 0; di < K; di++) {
                                         long ii = oi * stride + origin + di - pad;
                                         if (ii < 0 || ii >= N) continue;
                                         for (long dj = 0; dj < K; dj++) {
                                             long jj = oj * stride + origin + dj - pad;
                                             if (jj < 0 || jj >= N) continue;
                                             yv[((r * Nc + oi * No + oj) * P + p) * KK + di * K + dj] =
                                                 xv[r * D + (p * N + ii) * N + jj];
                                         }
                                     }
                 },
                 fwd_dev,
                 use_lds ? (int)M : 0,
                 [dx](const std::vector<Tensor>&, const std::vector<Tensor>&, const std::vector<Tensor>& dout) {
                     return std::vector<Tensor>{extern_op(dx, {dout[0]})[0]};
                 },
                 1u,
                 consts,
                 fwd_site};
    return extern_op(fwd, {x}, site)[0];
}

// NHWC depthwise K x K conv: x [M * N * N, C], w [K * K, C] -> y [M * No * No, C] f32.
inline Tensor dwconv2d(Tensor x, Tensor w, int N, int K, int stride, Site site = AD_SITE) {
    using HT = std::vector<HostTensor>;
    assert(x.shape().rank == 2 && w.shape().rank == 2);
    const long In = (long)N * N, KK = (long)K * K;
    assert(x.shape()[0] % In == 0 && w.shape()[0] == KK && x.shape()[1] == w.shape()[1]);
    assert(K >= 1 && (K & 1) == 1 && stride >= 1);
    const long M = x.shape()[0] / In, C = x.shape()[1];
    const long No = (N + stride - 1) / stride, Nc = No * No, pad = (K - 1) / 2;
    const long G = std::min<long>(M, 128);
    const long CT_F = std::min(C, std::max(1L, 32768L / ((In + KK) * 4L)));
    const long nCT_F = (C + CT_F - 1) / CT_F;
    const long CT_DX = std::min(C, std::max(1L, 32768L / ((Nc + KK) * 4L)));
    const long nCT_DX = (C + CT_DX - 1) / CT_DX;
    const long CT_DW = std::min(C, std::max(1L, 32768L / ((In + Nc) * 4L)));
    const long nCT_DW = (C + CT_DW - 1) / CT_DW;
    const long DWU = (KK * CT_DW + 255) / 256;
    const bool small = M * std::max(In, Nc) * C < (1L << 31);
    const std::map<std::string, int64_t> consts = {
        {"SMALL", small ? 1 : 0}, {"M", M},     {"C", C},     {"N", N},       {"In", In},
        {"K", K},                 {"KK", KK},   {"S", stride}, {"No", No},    {"Nc", Nc},
        {"PAD", pad},             {"G", G},     {"CT_F", CT_F}, {"nCT_F", nCT_F},
        {"CT_DX", CT_DX},         {"nCT_DX", nCT_DX}, {"CT_DW", CT_DW}, {"nCT_DW", nCT_DW}, {"DWU", DWU},
    };
    const Site dx_site = AD_SITE;
    ExternOp dx{"dwconv_dx",
                {{x.shape(), DType::F32}},
                [=](const HT& in, HT& out) {
                    const auto &dy = in[0].v, &wv = in[1].v;
                    auto& dxv = out[0].v;
                    for (long r = 0; r < M; r++)
                        for (long ii = 0; ii < N; ii++)
                            for (long jj = 0; jj < N; jj++)
                                for (long di = (ii + pad) % stride; di < K; di += stride) {
                                    long oi = (ii + pad - di) / stride;
                                    if (oi < 0 || oi >= No) continue;
                                    for (long dj = (jj + pad) % stride; dj < K; dj += stride) {
                                        long oj = (jj + pad - dj) / stride;
                                        if (oj < 0 || oj >= No) continue;
                                        long k = di * K + dj;
                                        for (long c = 0; c < C; c++)
                                            dxv[(r * In + ii * N + jj) * C + c] +=
                                                wv[k * C + c] * dy[(r * Nc + oi * No + oj) * C + c];
                                    }
                                }
                },
                std::string(kConvIx) + R"(__device__ inline void dwconv_dx(const act_t* dy, const act_t* w, float* dx) {
__shared__ act_t sdy[Nc * CT_DX], sw[KK * CT_DX];
const Ix r = (Ix)blockIdx.x / (Ix)nCT_DX;
const int c0 = (int)(blockIdx.x % nCT_DX) * (int)CT_DX;
const int cw = c0 + CT_DX <= C ? (int)CT_DX : (int)(C - c0);
const Ix dyb = r * (Ix)Nc * (Ix)C + c0, dxb = r * (Ix)In * (Ix)C + c0;
for (int t = threadIdx.x; t < Nc * cw; t += 256)
sdy[t] = (nCT_DX == 1) ? dy[dyb + t] : dy[dyb + (t / cw) * C + t % cw];
for (int t = threadIdx.x; t < KK * cw; t += 256)
sw[t] = (nCT_DX == 1) ? w[t] : w[(t / cw) * C + c0 + t % cw];
__syncthreads();
for (int t = threadIdx.x; t < In * cw; t += 256) {
const int lc = t % cw, pos = t / cw, jj = pos % N, ii = pos / N;
float acc = 0.f;
#pragma unroll
for (int di = (ii + PAD) % S; di < K; di += S) {
const int oi = (ii + PAD - di) / S;
if ((unsigned)oi < (unsigned)No) {
const int dyr = oi * No * cw + lc;
#pragma unroll
for (int dj = (jj + PAD) % S; dj < K; dj += S) {
const int oj = (jj + PAD - dj) / S;
if ((unsigned)oj < (unsigned)No)
acc += act2f(sw[(di * K + dj) * cw + lc]) * act2f(sdy[dyr + oj * cw]);
}
}
}
if (nCT_DX == 1) dx[dxb + t] = acc; else dx[dxb + pos * C + lc] = acc;
}
}
)",
                (int)(M * nCT_DX),
                nullptr,
                3u,
                consts,
                dx_site};
    const Site dw_site = AD_SITE;
    ExternOp dw{"dwconv_dw",
                {{Shape{(int)G, (int)(KK * C)}, DType::F32}},
                [=](const HT& in, HT& out) {
                    const auto &dy = in[0].v, &xv = in[1].v;
                    auto& pv = out[0].v;
                    for (long g = 0; g < G; g++)
                        for (long r = g; r < M; r += G)
                            for (long oi = 0; oi < No; oi++)
                                for (long oj = 0; oj < No; oj++)
                                    for (long di = 0; di < K; di++) {
                                        long ii = oi * stride + di - pad;
                                        if (ii < 0 || ii >= N) continue;
                                        for (long dj = 0; dj < K; dj++) {
                                            long jj = oj * stride + dj - pad;
                                            if (jj < 0 || jj >= N) continue;
                                            long k = di * K + dj;
                                            for (long c = 0; c < C; c++)
                                                pv[(g * KK + k) * C + c] +=
                                                    dy[(r * Nc + oi * No + oj) * C + c] * xv[(r * In + ii * N + jj) * C + c];
                                        }
                                    }
                },
                std::string(kConvIx) + R"(__device__ inline void dwconv_dw(const act_t* dy, const act_t* x, float* part) {
__shared__ act_t sx[In * CT_DW], sdy[Nc * CT_DW];
const Ix g = (Ix)blockIdx.x / (Ix)nCT_DW;
const int c0 = (int)(blockIdx.x % nCT_DW) * (int)CT_DW;
const int cw = c0 + CT_DW <= C ? (int)CT_DW : (int)(C - c0);
const int nkc = (int)KK * cw;
float acc[DWU];
int u_lc[DWU], u_k[DWU], u_di[DWU], u_dj[DWU], u_oi0[DWU], u_oi1[DWU], u_oj0[DWU], u_oj1[DWU];
#pragma unroll
for (int u = 0; u < DWU; u++) {
acc[u] = 0.f;
const int idx = threadIdx.x + u * 256;
if (idx < nkc) {
const int lc = idx % cw, k = idx / cw, di = k / K, dj = k % K;
const int oi0 = PAD - di > 0 ? (PAD - di + S - 1) / S : 0;
const int oi1r = N - 1 + PAD - di >= 0 ? (N - 1 + PAD - di) / S + 1 : 0;
const int oj0 = PAD - dj > 0 ? (PAD - dj + S - 1) / S : 0;
const int oj1r = N - 1 + PAD - dj >= 0 ? (N - 1 + PAD - dj) / S + 1 : 0;
u_lc[u] = lc, u_k[u] = k, u_di[u] = di, u_dj[u] = dj;
u_oi0[u] = oi0, u_oi1[u] = oi1r < No ? oi1r : (int)No;
u_oj0[u] = oj0, u_oj1[u] = oj1r < No ? oj1r : (int)No;
}
}
for (Ix r = g; r < (Ix)M; r += (Ix)G) {
const Ix xb = r * (Ix)In * (Ix)C + c0, dyb = r * (Ix)Nc * (Ix)C + c0;
for (int t = threadIdx.x; t < In * cw; t += 256)
sx[t] = (nCT_DW == 1) ? x[xb + t] : x[xb + (t / cw) * C + t % cw];
for (int t = threadIdx.x; t < Nc * cw; t += 256)
sdy[t] = (nCT_DW == 1) ? dy[dyb + t] : dy[dyb + (t / cw) * C + t % cw];
__syncthreads();
#pragma unroll
for (int u = 0; u < DWU; u++) {
const int idx = threadIdx.x + u * 256;
if (idx < nkc) {
const int lc = u_lc[u], di = u_di[u], dj = u_dj[u];
const int oi0 = u_oi0[u], oi1 = u_oi1[u], oj0 = u_oj0[u], oj1 = u_oj1[u];
float s = acc[u];
for (int oi = oi0; oi < oi1; oi++) {
const int dyr = oi * No * cw + lc, xr = (oi * S + di - PAD) * N * cw + lc;
for (int oj = oj0; oj < oj1; oj++)
s += act2f(sdy[dyr + oj * cw]) * act2f(sx[xr + (oj * S + dj - PAD) * cw]);
}
acc[u] = s;
}
}
__syncthreads();
}
#pragma unroll
for (int u = 0; u < DWU; u++) {
const int idx = threadIdx.x + u * 256;
if (idx < nkc) part[(g * KK + u_k[u]) * C + c0 + u_lc[u]] = acc[u];
}
}
)",
                (int)(G * nCT_DW),
                nullptr,
                3u,
                consts,
                dw_site};
    const Site fwd_site = AD_SITE;
    ExternOp fwd{"dwconv_fwd",
                 {{Shape{(int)(M * Nc), (int)C}, DType::F32}},
                 [=](const HT& in, HT& out) {
                     const auto &xv = in[0].v, &wv = in[1].v;
                     auto& yv = out[0].v;
                     for (long r = 0; r < M; r++)
                         for (long oi = 0; oi < No; oi++)
                             for (long oj = 0; oj < No; oj++)
                                 for (long di = 0; di < K; di++) {
                                     long ii = oi * stride + di - pad;
                                     if (ii < 0 || ii >= N) continue;
                                     for (long dj = 0; dj < K; dj++) {
                                         long jj = oj * stride + dj - pad;
                                         if (jj < 0 || jj >= N) continue;
                                         long k = di * K + dj;
                                         for (long c = 0; c < C; c++)
                                             yv[(r * Nc + oi * No + oj) * C + c] +=
                                                 wv[k * C + c] * xv[(r * In + ii * N + jj) * C + c];
                                     }
                                 }
                 },
                 std::string(kConvIx) + R"(__device__ inline void dwconv_fwd(const act_t* x, const act_t* w, float* y) {
__shared__ act_t sx[In * CT_F], sw[KK * CT_F];
const Ix r = (Ix)blockIdx.x / (Ix)nCT_F;
const int c0 = (int)(blockIdx.x % nCT_F) * (int)CT_F;
const int cw = c0 + CT_F <= C ? (int)CT_F : (int)(C - c0);
const Ix xb = r * (Ix)In * (Ix)C + c0, yb = r * (Ix)Nc * (Ix)C + c0;
for (int t = threadIdx.x; t < In * cw; t += 256)
sx[t] = (nCT_F == 1) ? x[xb + t] : x[xb + (t / cw) * C + t % cw];
for (int t = threadIdx.x; t < KK * cw; t += 256)
sw[t] = (nCT_F == 1) ? w[t] : w[(t / cw) * C + c0 + t % cw];
__syncthreads();
for (int t = threadIdx.x; t < Nc * cw; t += 256) {
const int lc = t % cw, pos = t / cw, oj = pos % No, oi = pos / No;
const int bi = oi * S - PAD, bj = oj * S - PAD;
float acc = 0.f;
#pragma unroll
for (int di = 0; di < K; di++) {
const int ii = bi + di;
if ((unsigned)ii < (unsigned)N) {
const int xr = ii * N * cw + lc;
#pragma unroll
for (int dj = 0; dj < K; dj++) {
const int jj = bj + dj;
if ((unsigned)jj < (unsigned)N)
acc += act2f(sw[(di * K + dj) * cw + lc]) * act2f(sx[xr + jj * cw]);
}
}
}
if (nCT_F == 1) y[yb + t] = acc; else y[yb + pos * C + lc] = acc;
}
}
)",
                 (int)(M * nCT_F),
                 [dx, dw, KK, C](const std::vector<Tensor>& in, const std::vector<Tensor>&, const std::vector<Tensor>& dout) {
                     Tensor dwp = extern_op(dw, {dout[0], in[0]})[0];
                     return std::vector<Tensor>{extern_op(dx, {dout[0], in[1]})[0], sum_rows(dwp).reshape({(int)KK, (int)C})};
                 },
                 3u,
                 consts,
                 fwd_site};
    return extern_op(fwd, {x, w}, site)[0];
}

}  // namespace ad
