// pqn/model.h — Composable Encoder -> Trunk -> Decoder PQN architecture on ad::Tensor.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ad/conv.h"
#include "ad/lib.h"

#define ENC_N 4097
#define BN_EPS 1e-5f
#define MAX_ACT_HEADS 32

struct ActionHeads {
    int n = 1;
    int total = 0;
    int sizes[MAX_ACT_HEADS] = {};
    int offs[MAX_ACT_HEADS] = {};
};

inline ActionHeads action_heads_from(const int* sizes, int n) {
    assert(n >= 1 && n <= MAX_ACT_HEADS);
    ActionHeads h{};
    h.n = n;
    int off = 0;
    for (int i = 0; i < n; i++) {
        assert(sizes[i] >= 1);
        h.sizes[i] = sizes[i];
        h.offs[i] = off;
        off += sizes[i];
    }
    h.total = off;
    return h;
}

// ------------------------------------------------------------------ encoders
struct EncOut {
    ad::Tensor feat;
    std::map<std::string, ad::Tensor> aux;
};

struct Encoder : ad::Module {
    using ad::Module::Module;
    virtual int out_dim() const = 0;
    virtual ad::DType input_dtype() const { return ad::DType::Act; }
    virtual EncOut encode(ad::Tensor obs) const = 0;
};

struct IdentityEncoder : Encoder {
    int D;
    IdentityEncoder(ad::Module* p, int d) : Encoder(p, "enc"), D(d) {}
    int out_dim() const override { return D; }
    EncOut encode(ad::Tensor obs) const override { return {obs, {}}; }
};

struct ConvEncoder : Encoder {
    int D, P, N, C, pk;
    bool patch;
    int out;
    std::unique_ptr<ad::Linear> stem;
    std::vector<ad::Param> dw, ddw;
    std::vector<std::unique_ptr<ad::Linear>> pw, dpw;
    std::vector<int> grid_n, dw_k, down;
    ConvEncoder(ad::Module* p, int d, int planes, int grid, int ch, int layers, bool is_patch = false, int pkernel = 3)
        : Encoder(p, "conv"), D(d), P(planes), N(grid), C(ch), pk(is_patch ? pkernel : 3), patch(is_patch) {
        stem = std::make_unique<ad::Linear>(this, "stem", pk * pk * P, C, ad::Role::InputMatrix);
        int n = (N + (patch ? 3 : 2) - 1) / (patch ? 3 : 2);
        if (!patch) {
            for (int l = 0; l < layers; l++) {
                std::string k = std::to_string(l);
                int ks = n >= 5 ? 5 : 3;
                grid_n.push_back(n);
                dw_k.push_back(ks);
                dw.push_back(param("dw" + k, ks * ks, C, ad::Role::InputMatrix,
                                   ad::Init{ad::Init::Kaiming, std::sqrt((float)C / (float)(ks * ks))}));
                pw.push_back(std::make_unique<ad::Linear>(this, "pw" + k, C, C, ad::Role::InputMatrix,
                                                          ad::Init{ad::Init::Zeros}));
                if (n > 3) {
                    down.push_back(1);
                    ddw.push_back(param("ddw" + k, 9, C, ad::Role::InputMatrix,
                                        ad::Init{ad::Init::Kaiming, std::sqrt((float)C / 9.0f)}));
                    dpw.push_back(std::make_unique<ad::Linear>(this, "dpw" + k, C, C, ad::Role::InputMatrix));
                    n = (n + 1) / 2;
                } else {
                    down.push_back(0);
                    ddw.push_back(ad::Param{});
                    dpw.push_back(nullptr);
                }
            }
        }
        out = (n * n + (patch ? 0 : 1)) * C + D - P * N * N;
    }
    int out_dim() const override { return out; }
    ad::Tensor operator()(ad::Tensor obs) const {
        ad::Graph& g = obs.graph();
        int M = obs.shape()[0], cells = P * N * N;
        ad::Tensor x = silu(rmsnorm((*stem)(ad::im2col_grid(obs, P, N, pk, patch ? 3 : 2, patch ? 1 : 0))));
        int n = (N + (patch ? 3 : 2) - 1) / (patch ? 3 : 2);
        if (!patch) {
            for (size_t l = 0; l < dw.size(); l++) {
                x = x + (*pw[l])(silu(rmsnorm(ad::dwconv2d(x, use(g, dw[l]), grid_n[l], dw_k[l], 1))));
                if (down[l]) {
                    x = (*dpw[l])(silu(rmsnorm(ad::dwconv2d(x, use(g, ddw[l]), grid_n[l], 3, 2))));
                    n = (n + 1) / 2;
                }
            }
            ad::Tensor flat = x.reshape({M, n * n * C});
            ad::Tensor gmax = amax(x.reshape({M, n * n, C}), 1).reshape({M, C});
            x = concat(flat, gmax);
        } else {
            x = x.reshape({M, n * n * C});
        }
        return cells < D ? concat(x, slice(obs, -1, cells, D)) : x;
    }
    EncOut encode(ad::Tensor obs) const override { return {(*this)(obs), {}}; }
};

// ------------------------------------------------------------------ trunks
inline ad::Tensor affine_ln(ad::Graph& g, ad::Tensor x, const ad::Param& gain, const ad::Param& shift) {
    return layernorm(x) * use(g, gain) + use(g, shift);
}

struct Trunk : ad::Module {
    using ad::Module::Module;
    virtual ad::Tensor operator()(ad::Tensor obs) const = 0;
    virtual std::vector<const ad::State*> states() const { return {}; }
};

struct ResMlpTrunk : Trunk {
    static constexpr float kMixInit = 0.25f;
    ad::Linear enc;
    int F;
    std::vector<std::unique_ptr<ad::Linear>> in, out;
    std::vector<ad::Param> gain, shift, mix;
    ResMlpTrunk(ad::Module* p, int D, int H, int L)
        : Trunk(p, "trunk"), enc(this, "enc", D, H, ad::Role::InputMatrix), F(8 * ((H + 23) / 24)) {
        for (int l = 0; l < L; l++) {
            std::string k = std::to_string(l);
            in.push_back(std::make_unique<ad::Linear>(this, "in" + k, H, 2 * F, ad::Role::Matrix, ad::Init{},
                                                      ad::LrMult::One, ad::Init{ad::Init::Zeros}, 2));
            out.push_back(std::make_unique<ad::Linear>(this, "out" + k, F, H, ad::Role::Matrix));
            gain.push_back(param("gain" + k, 1, F, ad::Role::Vector, ad::Init{ad::Init::Ones}));
            shift.push_back(param("shift" + k, 1, F, ad::Role::Vector, ad::Init{ad::Init::Zeros}));
            mix.push_back(param("mix" + k, 1, H, ad::Role::Vector, ad::Init{ad::Init::Constant, kMixInit}));
        }
    }
    ad::Tensor operator()(ad::Tensor obs) const override { return layers(enc(obs)); }
    ad::Tensor layers(ad::Tensor x) const {
        ad::Graph& g = x.graph();
        x = rmsnorm(x);
        for (size_t l = 0; l < in.size(); l++) {
            ad::Tensor gu = (*in[l])(x);
            ad::Tensor ng = affine_ln(g, slice(gu, -1, 0, F), gain[l], shift[l]);
            ad::Tensor y = rmsnorm((*out[l])(silu(ng) * slice(gu, -1, F, 2 * F)));
            x = rmsnorm(x + use(g, mix[l]) * y);
        }
        return x;
    }
};

struct TiledGluTrunk : Trunk {
    static constexpr double kGateRange = 2.0;
    ad::Linear enc;
    int F, knots;
    bool cross;
    std::vector<std::unique_ptr<ad::Linear>> in, up, out;
    std::vector<ad::Param> gain, shift;
    TiledGluTrunk(ad::Module* p, int D, int H, int L, int knots, bool cross)
        : Trunk(p, "trunk"), enc(this, "enc", D, H, ad::Role::InputMatrix),
          F(std::max(8, 8 * (int)std::nearbyint((double)H / (8.0 * (knots + 2))))), knots(knots),
          cross(cross) {
        for (int l = 0; l < L; l++) {
            std::string k = std::to_string(l);
            in.push_back(std::make_unique<ad::Linear>(this, "in" + k, H, cross ? F : 2 * F, ad::Role::Matrix,
                                                      ad::Init{}, ad::LrMult::One, ad::Init{ad::Init::Zeros},
                                                      cross ? 1 : 2));
            if (cross) up.push_back(std::make_unique<ad::Linear>(this, "up" + k, H, F));
            out.push_back(std::make_unique<ad::Linear>(this, "out" + k, F * knots, H, ad::Role::Matrix,
                                                       ad::Init{ad::Init::Zeros}));
            gain.push_back(param("gain" + k, 1, F, ad::Role::Vector, ad::Init{ad::Init::Ones}));
            shift.push_back(param("shift" + k, 1, F, ad::Role::Vector, ad::Init{ad::Init::Zeros}));
        }
    }
    ad::Tensor operator()(ad::Tensor obs) const override {
        ad::Tensor x = enc(obs);
        ad::Graph& g = x.graph();
        int rows = x.shape()[0];
        ad::Tensor x0n = cross ? rmsnorm(x) : ad::Tensor();
        ad::Tensor c = -kGateRange + iota(g, knots) * (2.0 * kGateRange / (knots - 1));
        for (size_t l = 0; l < in.size(); l++) {
            ad::Tensor gu = (*in[l])(rmsnorm(x));
            ad::Tensor gate = cross ? gu : slice(gu, -1, 0, F), u = cross ? (*up[l])(x0n) : slice(gu, -1, F, 2 * F);
            ad::Tensor n = affine_ln(g, gate, gain[l], shift[l]);
            ad::Tensor d = abs(clamp(n, -kGateRange, kGateRange).reshape({rows, F, 1}) - c);
            ad::Tensor h = max(1.0 - d * ((knots - 1) / (2.0 * kGateRange)), 0.0);
            x = x + (*out[l])((h * u.reshape({rows, F, 1})).reshape({rows, F * knots}));
        }
        return rmsnorm(x);
    }
};

struct MinGruTrunk : Trunk {
    static constexpr float kMixInit = 0.25f;
    static constexpr float kTauMin = 1.5f;
    static constexpr float kTauMax = 32.0f;
    static int state_width(int H) { return std::max(8, 8 * ((H / 2 + 4) / 8)); }
    ad::Linear enc;
    int Ds;
    std::vector<std::unique_ptr<ad::Linear>> in, out;
    std::vector<ad::Param> gain, shift, mix;
    std::vector<ad::State*> h;
    MinGruTrunk(ad::Module* p, int D, int H, int L)
        : Trunk(p, "trunk"), enc(this, "enc", D, H, ad::Role::InputMatrix), Ds(state_width(H)) {
        int ds = Ds;
        ad::Init chrono{ad::Init::Custom, 0.0f, [ds](float* w, long n, ad::Rng&) {
                            assert(n == ds);
                            double ratio = (double)kTauMax / (double)kTauMin;
                            for (int c = 0; c < ds; c++) {
                                double frac = ds > 1 ? (double)c / (ds - 1) : 0.5;
                                double tau = (double)kTauMin * std::pow(ratio, frac);
                                w[c] = (float)(-std::log(tau - 1.0));
                            }
                        }};
        for (int l = 0; l < L; l++) {
            std::string k = std::to_string(l);
            in.push_back(std::make_unique<ad::Linear>(this, "in" + k, H, 3 * Ds, ad::Role::Matrix, ad::Init{},
                                                      ad::LrMult::One, ad::Init{ad::Init::Zeros}, 3));
            out.push_back(std::make_unique<ad::Linear>(this, "out" + k, Ds, H, ad::Role::Matrix));
            gain.push_back(param("gain" + k, 1, Ds, ad::Role::Vector, ad::Init{ad::Init::Ones}));
            shift.push_back(param("shift" + k, 1, Ds, ad::Role::Vector, chrono));
            mix.push_back(param("mix" + k, 1, H, ad::Role::Vector, ad::Init{ad::Init::Constant, kMixInit}));
            h.push_back(&state("h" + k, Ds));
        }
    }
    std::vector<const ad::State*> states() const override {
        return std::vector<const ad::State*>(h.begin(), h.end());
    }
    ad::Tensor operator()(ad::Tensor obs) const override { return layers(enc(obs)); }
    ad::Tensor layers(ad::Tensor x) const {
        ad::Graph& g = x.graph();
        x = rmsnorm(x);
        for (size_t l = 0; l < in.size(); l++) {
            ad::Tensor gco = (*in[l])(x, ad::DType::F32);
            ad::Tensor gl = affine_ln(g, slice(gco, -1, 0, Ds), gain[l], shift[l]);
            ad::Tensor a = sigmoid(-gl), gate = sigmoid(gl);
            ad::Tensor b = sqrt(gate * (2.0 - gate) + 1e-8) * silu(slice(gco, -1, Ds, 2 * Ds));
            ad::Tensor hs = scan(a, b, *h[l]);
            ad::Tensor y = rmsnorm((*out[l])(silu(slice(gco, -1, 2 * Ds, 3 * Ds)) * rmsnorm(hs)));
            x = rmsnorm(x + use(g, mix[l]) * y);
        }
        return x;
    }
};

struct InputBatchNorm : ad::Module {
    struct Stats {
        ad::Tensor mean, var;
    };
    ad::Param gain, shift;
    InputBatchNorm(ad::Module* p, int D)
        : ad::Module(p, "bn"),
          gain(param("gain", 1, D, ad::Role::Vector, ad::Init{ad::Init::Ones})),
          shift(param("shift", 1, D, ad::Role::Vector, ad::Init{ad::Init::Zeros})) {}
    static Stats batch(ad::Tensor x) {
        ad::Tensor x0 = detach(slice(x, 0, 0, 1)), d = x - x0, md = detach(mean_rows(d));
        return {x0 + md, detach(mean_rows(sq(d - md)))};
    }
    ad::Tensor operator()(ad::Tensor x, const Stats& s) const {
        ad::Graph& g = x.graph();
        return (x - s.mean) * rsqrt(s.var + BN_EPS) * use(g, gain) + use(g, shift);
    }
};

// ------------------------------------------------------------------ dims & loss primitives
struct PqnDims {
    int D = 0, H = 0, L = 0, A = 0;
    bool gru = false;
    int K = 0;
    float R = 0.0f;
    float sigma_ratio = 0.0f;
    int S = 0;
    int term = 0;
    int bn = 0;
    int knots = 0;
    int cross = 0;
    int conv_planes = 0, conv_grid = 0, conv_channels = 0, conv_layers = 0, conv_patch = 0, patch_kernel = 3;
    int obs_raw = 0;
    int action_dim = 1;
    int mask_bytes = 0;
    ActionHeads heads{};
};

struct Batch {
    ad::Tensor act, ret, trunc, enc_tab;
    ad::Tensor done, mask, expl;
};

inline Batch batch_inputs(ad::Graph& g, int M, int action_dim = 1, int mask_bytes = 0) {
    using ad::DType;
    Batch b{g.input("act", {M, action_dim}, DType::I32), g.input("ret", {M, 1}, DType::F32),
            g.input("trunc", {M, 1}, DType::F32), g.input("enc_tab", {ENC_N}, DType::F32)};
    if (mask_bytes > 0) b.mask = g.input("mask", {M, mask_bytes}, DType::U8);
    return b;
}

struct QLoss {
    ad::Tensor loss, q, ce;
};

inline QLoss hl_ce_target(ad::Graph& g, ad::Tensor xt, ad::Tensor ret_val, ad::Tensor enc_tab, const ad::Bins& bins,
                          float sigma_ratio, ad::Tensor mask, const char* log_name = "ce") {
    ad::Tensor m = detach(amax(xt)), e = exp(xt - m), z = sum(e);
    ad::Tensor qt = sum(e * bins.values(g)) / z, lse = m + log(z);
    ad::Tensor y = table_lookup_monotone(enc_tab, ret_val, -bins.R, bins.R);
    ad::Tensor p = hl_gauss(y, bins, sigma_ratio);
    ad::Tensor ce = lse - sum(p * xt);
    if (log_name) g.log(log_name, g.stat(log_name, mask * ce));
    return {mean_rows(mask * ce), qt, ce};
}

inline QLoss pqn_q_loss_taken(ad::Graph& g, ad::Tensor xt, const Batch& b, const ad::Bins& bins, float sigma_ratio) {
    ad::Tensor live = 1.0 - b.trunc;
    QLoss l = hl_ce_target(g, xt, b.ret, b.enc_tab, bins, sigma_ratio, live);
    g.log("vmse", g.stat("vmse", live * sq(l.q - b.ret)));
    g.log("q", g.stat("q", live * l.q));
    return l;
}

inline ad::Tensor pqn_term_loss(ad::Graph& g, ad::Tensor xt, ad::Tensor eta, ad::Tensor T, const Batch& b,
                                const ad::Bins& bins, float sigma_ratio) {
    ad::Tensor live = 1.0 - b.trunc, d = b.done;
    QLoss c = hl_ce_target(g, xt, b.ret, b.enc_tab, bins, sigma_ratio, live * (1.0 - d));
    ad::Tensor bce = softplus(eta) - d * eta, h = sigmoid(eta);
    ad::Tensor q = h * T + (1.0 - h) * c.q;
    g.log("vmse", g.stat("vmse", live * sq(q - b.ret)));
    g.log("q", g.stat("q", live * q));
    g.log("bce", g.stat("bce", live * bce));
    g.log("hz", g.stat("hz", live * h));
    return c.loss + mean_rows(live * bce) + mean_rows(live * d * sq(T - b.ret));
}

inline ad::Tensor dueling_mean(ad::Tensor adv, ad::Tensor mask = {}) {
    if (!mask.g_) return mean(adv, 1);
    ad::Tensor m = (mask != 0.0).reshape({adv.shape()[0], adv.shape()[1], 1});
    return masked_sum(adv, m, 1) / sum(m, 1);
}

inline ad::Tensor pqn_dueling_taken(ad::Tensor v, ad::Tensor adv, ad::Tensor act, ad::Tensor mask = {}) {
    return v + at_index(adv, act) - dueling_mean(adv, mask).reshape({v.shape()[0], adv.shape()[2]});
}

inline QLoss pqn_q_loss(ad::Graph& g, ad::Tensor ql, const Batch& b, const ad::Bins& bins, float sigma_ratio) {
    int M = ql.shape()[0], A = ql.shape()[1];
    ad::Tensor m = detach(amax(ql)), e = exp(ql - m);
    ad::Tensor q = sum(e * bins.values(g)) / sum(e);
    QLoss l = pqn_q_loss_taken(g, at_index(ql, b.act), b, bins, sigma_ratio);
    return {l.loss, q.reshape({M, A}), l.ce};
}

struct TermTaken {
    ad::Tensor eta, T;
};
inline TermTaken term_taken(ad::Tensor out, ad::Tensor act, int A, int K) {
    int AK = A * K;
    return {at_index(slice(out, -1, AK, AK + A), act), at_index(slice(out, -1, AK + A, AK + 2 * A), act)};
}

struct QValues {
    ad::Tensor q, v, h;
};
inline ad::Tensor decode_bins(const ad::Bins& bins, ad::Tensor logits) {
    ad::Tensor e = exp(logits - amax(logits));
    return sum(e * bins.values(logits.graph())) / sum(e);
}
inline QValues pqn_decode(const ad::Bins& bins, int A, bool term, ad::Tensor out, ad::Tensor v = {},
                          const ActionHeads* heads = nullptr, ad::Tensor mask = {}) {
    int B = out.shape()[0], K = bins.K, AK = A * K;
    QValues r;
    ad::Tensor ql = (term ? slice(out, -1, 0, AK) : out).reshape({B, A, K});
    if (v.g_) r.v = decode_bins(bins, v);
    if (!heads || (heads->n == 1 && !mask.g_)) {
        if (v.g_) ql = v.reshape({B, 1, K}) + ql - mean(ql, 1);
        r.q = decode_bins(bins, ql).reshape({B, A});
    } else {
        ad::Tensor q_all;
        for (int h = 0; h < heads->n; h++) {
            int off = heads->offs[h], sz = heads->sizes[h];
            ad::Tensor qlh = slice(ql, 1, off, off + sz);
            if (v.g_) {
                ad::Tensor mh = mask.g_ ? slice(mask, 1, off, off + sz) : ad::Tensor();
                qlh = v.reshape({B, 1, K}) + qlh - dueling_mean(qlh, mh);
            }
            ad::Tensor qh = decode_bins(bins, qlh).reshape({B, sz});
            q_all = h == 0 ? qh : concat(q_all, qh, 1);
        }
        r.q = q_all;
    }
    if (term) {
        r.h = sigmoid(slice(out, -1, AK, AK + A));
        r.q = r.h * slice(out, -1, AK + A, AK + 2 * A) + (1.0 - r.h) * r.q;
    }
    return r;
}

// ------------------------------------------------------------------ decoders
struct Decoder : ad::Module {
    using ad::Module::Module;
    virtual ad::Tensor loss(ad::Graph& g, ad::Tensor z, const EncOut& enc, const Batch& b) const = 0;
    virtual void wire_infer(ad::Graph& g, ad::Tensor z, const EncOut& enc, ad::Tensor mask, bool diag) const = 0;
    virtual bool needs_mask_in_infer() const { return false; }
    virtual bool needs_expl_in_loss() const { return false; }
    virtual void act(const void* prog, const unsigned char* mask_dev, int B, const void* explore, int* act_dev,
                     int* act_host, unsigned char* expl, float* mu_dev, void* stream) const = 0;
    virtual void value(const void* prog, const unsigned char* mask_dev, int B, const int* act_dev, float* V_dev,
                       float* q_act_dev, float* gap_dev, float* pi_dev, float target_tau, void* stream) const = 0;
};

struct FlatQDecoder : Decoder {
    PqnDims dm;
    ad::Bins bins;
    ActionHeads heads;
    std::unique_ptr<ad::Linear> q, v, h;
    ad::Param q_gain, q_shift, v_gain, v_shift;

    FlatQDecoder(ad::Module* p, const PqnDims& m)
        : Decoder(p, "dec"), dm(m), bins{m.K, m.R} {
        heads = m.heads.total > 0 ? m.heads : action_heads_from(&m.A, 1);
        assert(heads.total == m.A);
        assert(m.mask_bytes == 0 || m.mask_bytes == m.A);
        assert(!m.term || heads.n == 1);
        int qout = m.A * m.K + (m.term ? 2 * m.A : 0);
        ad::Init q_bias{ad::Init::Zeros};
        if (m.term) {
            int A = m.A, K = m.K;
            q_bias = ad::Init{ad::Init::Custom, 0.0f, [A, K](float* w, long, ad::Rng&) {
                                  for (int a = 0; a < A; a++) w[(long)A * K + a] = -5.0f;
                              }};
        }
        if (m.S) {
            h = std::make_unique<ad::Linear>(this, "h", m.H, 2 * m.S, ad::Role::Matrix, ad::Init{}, ad::LrMult::One,
                                             ad::Init{ad::Init::Zeros}, 2);
            q_gain = param("q_gain", 1, m.S, ad::Role::Vector, ad::Init{ad::Init::Ones});
            q_shift = param("q_shift", 1, m.S, ad::Role::Vector, ad::Init{ad::Init::Zeros});
            v_gain = param("v_gain", 1, m.S, ad::Role::Vector, ad::Init{ad::Init::Ones});
            v_shift = param("v_shift", 1, m.S, ad::Role::Vector, ad::Init{ad::Init::Zeros});
            q = std::make_unique<ad::Linear>(this, "q", m.S, qout, ad::Role::OutputMatrix, ad::Init{ad::Init::Zeros},
                                             ad::LrMult::Output, q_bias);
            v = std::make_unique<ad::Linear>(this, "v", m.S, m.K, ad::Role::OutputMatrix, ad::Init{ad::Init::Zeros},
                                             ad::LrMult::Output);
        } else {
            q = std::make_unique<ad::Linear>(this, "q", m.H, qout, ad::Role::OutputMatrix, ad::Init{ad::Init::Zeros},
                                             ad::LrMult::Output, q_bias);
        }
    }
    struct Raw {
        ad::Tensor q, v;
    };
    Raw raw(ad::Tensor z) const {
        if (!v) return {(*q)(z), {}};
        ad::Graph& g = z.graph();
        ad::Tensor s = (*h)(z);
        ad::Tensor sq = slice(s, -1, 0, dm.S), sv = slice(s, -1, dm.S, 2 * dm.S);
        ad::Tensor hq = silu(affine_ln(g, sq, q_gain, q_shift));
        ad::Tensor hv = silu(affine_ln(g, sv, v_gain, v_shift));
        return {(*q)(hq), (*v)(hv)};
    }
    bool needs_mask_in_infer() const override { return v && dm.mask_bytes > 0; }
    ad::Tensor loss(ad::Graph& g, ad::Tensor z, const EncOut&, const Batch& b) const override {
        int M = z.shape()[0], A = dm.A, AK = A * dm.K;
        auto r = raw(z);
        ad::Tensor ql = (dm.term ? slice(r.q, -1, 0, AK) : r.q).reshape({M, A, dm.K});
        if (heads.n == 1) {
            ad::Tensor xt = r.v.g_ ? pqn_dueling_taken(r.v, ql, b.act, b.mask) : at_index(ql, b.act);
            if (!dm.term) return pqn_q_loss_taken(g, xt, b, bins, dm.sigma_ratio).loss;
            TermTaken t = term_taken(r.q, b.act, A, dm.K);
            return pqn_term_loss(g, xt, t.eta, t.T, b, bins, dm.sigma_ratio);
        }
        ad::Tensor live = 1.0 - b.trunc;
        ad::Tensor loss_sum, ce_sum, q_sum;
        for (int i = 0; i < heads.n; i++) {
            int off = heads.offs[i], sz = heads.sizes[i];
            ad::Tensor adv_i = slice(ql, 1, off, off + sz);
            ad::Tensor act_i = slice(b.act, 1, i, i + 1);
            ad::Tensor m_i = b.mask.g_ ? slice(b.mask, 1, off, off + sz) : ad::Tensor();
            ad::Tensor xt = r.v.g_ ? pqn_dueling_taken(r.v, adv_i, act_i, m_i) : at_index(adv_i, act_i);
            QLoss l = hl_ce_target(g, xt, b.ret, b.enc_tab, bins, dm.sigma_ratio, live, nullptr);
            loss_sum = i == 0 ? l.loss : loss_sum + l.loss;
            ce_sum = i == 0 ? l.ce : ce_sum + l.ce;
            q_sum = i == 0 ? l.q : q_sum + l.q;
        }
        double inv = 1.0 / (double)heads.n;
        ad::Tensor q_avg = q_sum * inv;
        g.log("ce", g.stat("ce", live * ce_sum * inv));
        g.log("vmse", g.stat("vmse", live * sq(q_avg - b.ret)));
        g.log("q", g.stat("q", live * q_avg));
        return loss_sum * inv;
    }
    void wire_infer(ad::Graph& g, ad::Tensor z, const EncOut&, ad::Tensor mask, bool diag) const override {
        auto r = raw(z);
        QValues qv = pqn_decode(bins, dm.A, dm.term != 0, r.q, r.v, &heads, v ? mask : ad::Tensor());
        g.output("q", qv.q);
        if (diag && v) g.output("v", qv.v);
        if (diag && dm.term) g.output("h", qv.h);
    }
#if defined(__HIPCC__) || defined(__CUDACC__)
    void act(const void* prog, const unsigned char* mask_dev, int B, const void* explore, int* act_dev,
             int* act_host, unsigned char* expl, float* mu_dev, void* stream) const override;
    void value(const void* prog, const unsigned char* mask_dev, int B, const int* act_dev, float* V_dev,
               float* q_act_dev, float* gap_dev, float* pi_dev, float target_tau, void* stream) const override;
#else
    void act(const void*, const unsigned char*, int, const void*, int*, int*, unsigned char*, float*,
             void*) const override {
        assert(false);
    }
    void value(const void*, const unsigned char*, int, const int*, float*, float*, float*, float*, float,
               void*) const override {
        assert(false);
    }
#endif
};

struct PqnHeads : ad::Module {
    FlatQDecoder dec;
    PqnHeads(ad::Registry& reg, const PqnDims& m) : ad::Module(reg, reg.group("net"), "pqn"), dec(this, m) {}
};

// ------------------------------------------------------------------ full model
struct PqnModel : ad::Module {
    PqnDims dm;
    std::unique_ptr<InputBatchNorm> bn;
    std::unique_ptr<Encoder> encoder;
    std::unique_ptr<Trunk> trunk;
    std::unique_ptr<Decoder> decoder;

    static std::unique_ptr<Trunk> build_trunk(ad::Module* p, int D, const PqnDims& m) {
        if (m.gru) return std::make_unique<MinGruTrunk>(p, D, m.H, m.L);
        if (m.knots) return std::make_unique<TiledGluTrunk>(p, D, m.H, m.L, m.knots, m.cross != 0);
        return std::make_unique<ResMlpTrunk>(p, D, m.H, m.L);
    }

    PqnModel(ad::Registry& reg, const PqnDims& m) : ad::Module(reg, reg.group("net"), "pqn"), dm(m) {
        if (m.conv_layers)
            encoder = std::make_unique<ConvEncoder>(this, m.D, m.conv_planes, m.conv_grid, m.conv_channels,
                                                    m.conv_layers, m.conv_patch != 0, m.patch_kernel);
        else
            encoder = std::make_unique<IdentityEncoder>(this, m.D);
        trunk = build_trunk(this, encoder->out_dim(), m);
        decoder = std::make_unique<FlatQDecoder>(this, m);
        if (m.bn) bn = std::make_unique<InputBatchNorm>(this, m.D);
    }

    template <class MakeEnc, class MakeDec>
    PqnModel(ad::Registry& reg, const PqnDims& m, MakeEnc&& make_enc, MakeDec&& make_dec)
        : ad::Module(reg, reg.group("net"), "pqn"), dm(m) {
        encoder = make_enc(this);
        trunk = build_trunk(this, encoder->out_dim(), m);
        decoder = make_dec(this);
        if (m.bn) {
            assert(!m.obs_raw);
            bn = std::make_unique<InputBatchNorm>(this, m.D);
        }
    }

    EncOut encode(ad::Tensor obs, const InputBatchNorm::Stats& s = {}) const {
        ad::Tensor x = bn ? (*bn)(obs, s) : obs;
        return encoder->encode(x);
    }
    ad::Tensor z(ad::Tensor obs, const InputBatchNorm::Stats& s = {}) const { return (*trunk)(encode(obs, s).feat); }
    InputBatchNorm::Stats running(ad::Graph& g, const float* mean = nullptr, const float* var = nullptr) const {
        return {g.input("bn_mean", {1, dm.D}, ad::DType::F32, mean), g.input("bn_var", {1, dm.D}, ad::DType::F32, var)};
    }
};

struct TrainGraph {
    ad::Tensor loss, obs, env;
    Batch batch;
    std::vector<ad::Tensor> h0;
};

inline TrainGraph pqn_loss(ad::Graph& g, const PqnModel& m, int M, int T, int N) {
    using ad::DType;
    const PqnDims& d = m.dm;
    TrainGraph tg;
    tg.obs = g.input("obs", {M, d.D}, m.encoder->input_dtype());
    tg.batch = batch_inputs(g, M, d.action_dim, d.mask_bytes);
    if (m.decoder->needs_expl_in_loss()) tg.batch.expl = g.input("expl", {M, 1}, DType::U8);
    auto sts = m.trunk->states();
    if (!sts.empty() || d.term) tg.batch.done = g.input("done", {M, 1}, DType::F32);
    if (!sts.empty()) {
        tg.env = g.input("env", {M / T}, DType::I32);
        g.set_seq({ad::Graph::SeqLayout::Sequences, T, M / T, N, tg.env, tg.batch.done, tg.batch.trunc});
    }
    InputBatchNorm::Stats st;
    if (m.bn) {
        st = InputBatchNorm::batch(tg.obs);
        g.output("bn_mean", st.mean), g.output("bn_var", st.var);
    }
    EncOut enc = m.encode(tg.obs, st);
    ad::Tensor z = (*m.trunk)(enc.feat);
    tg.loss = m.decoder->loss(g, z, enc, tg.batch);
    for (const ad::State* h : sts) tg.h0.push_back(g.state_input(*h));
    return tg;
}
