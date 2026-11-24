// host.h — double-precision host interpreter, HostRun and gradcheck.
// Mirror rounds where the GPU stores act_t (act inputs/outputs and GEMM operands).
#pragma once

#include <cassert>

#include "ad/autodiff.h"
#include "ad/params.h"

namespace ad {
namespace detail {

inline double bf16_round(double v) {  // f2act then act2f (round to nearest even)
    float f = (float)v;
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return v;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

// The counter-based generator of nn.cuh (PCG output hash, Box-Muller).
inline uint32_t pcg_hash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
inline double uniform01(uint32_t seed, uint32_t a, uint32_t b) {
    uint32_t h = pcg_hash(seed ^ pcg_hash(a ^ pcg_hash(b)));
    return (h >> 8) * (1.0 / 16777216.0);
}
inline double normal01(uint32_t seed, uint32_t a, uint32_t b) {
    double u1 = uniform01(seed, a, 2u * b) + 1e-7, u2 = uniform01(seed, a, 2u * b + 1u);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// Reads of x at the flat indices of an output of shape o that x broadcasts to.
struct Bcast {
    int od[kMaxRank];
    long st[kMaxRank];
    Bcast(Shape x, Shape o) {
        int xd[kMaxRank];
        pad4(x, xd), pad4(o, od);
        long acc = 1;
        for (int k = kMaxRank - 1; k >= 0; k--) st[k] = xd[k] == 1 ? 0 : acc, acc *= xd[k];
    }
    long at(long e) const {
        long r = 0;
        for (int k = kMaxRank - 1; k >= 0; k--) r += (e % od[k]) * st[k], e /= od[k];
        return r;
    }
};
// a shape as (outer, n, inner) around one axis
struct Split {
    long outer = 1, n, inner = 1;
    Split(Shape s, int axis) : n(s.d[axis]) {
        for (int k = 0; k < s.rank; k++)
            if (k < axis) outer *= s.d[k];
            else if (k > axis) inner *= s.d[k];
    }
};

inline double elementwise(const Node& n, double a, double b, double c) {
    switch (n.op) {
    case Op::Neg: return -a;
    case Op::Exp: return std::exp(a);
    case Op::Log: return std::log(a);
    case Op::Log1p: return std::log1p(a);
    case Op::Expm1: return std::expm1(a);
    case Op::Tanh: return std::tanh(a);
    case Op::Sigmoid: return 1.0 / (1.0 + std::exp(-a));
    case Op::Silu: return a / (1.0 + std::exp(-a));
    case Op::Erf: return std::erf(a);
    case Op::Abs: return std::fabs(a);
    case Op::Sqrt: return std::sqrt(a);
    case Op::Rsqrt: return 1.0 / std::sqrt(a);
    case Op::Sign: return a > 0 ? 1.0 : a < 0 ? -1.0 : 0.0;
    case Op::Sq: return a * a;
    case Op::Add: return a + b;
    case Op::Sub: return a - b;
    case Op::Mul: return a * b;
    case Op::Div: return a / b;
    case Op::Min: return a <= b ? a : b;  // the side the VJP picks
    case Op::Max: return a >= b ? a : b;
    case Op::Lt: return a < b;
    case Op::Le: return a <= b;
    case Op::Eq: return a == b;
    case Op::Ne: return a != b;
    case Op::And: return a != 0 && b != 0;
    case Op::Or: return a != 0 || b != 0;
    case Op::Not: return a == 0;
    case Op::Where: return a != 0 ? b : c;
    case Op::Clamp: return std::min(std::max(a, n.f[0]), n.f[1]);
    case Op::Detach: return a;
    case Op::Expand: return a;
    default: assert(false && "non-elementwise op"); return 0.0;
    }
}

struct HostEval {
    const GraphImpl& gi;
    Casts casts;
    std::vector<std::vector<double>> val;  // per node, row-major
    std::vector<std::vector<HostTensor>> ext;  // per extern call, its outputs

    HostEval(const GraphImpl& g, Casts c) : gi(g), casts(c), val(g.nodes.size()), ext(g.externs.size()) {}

    double rd(double v) const { return casts == Casts::Mirror ? bf16_round(v) : v; }

    void load(const HostFeed& feed) {
        for (size_t k = 0; k < gi.nodes.size(); k++) {
            const Node& n = gi.nodes[k];
            std::vector<double>& v = val[k];
            if (n.op == Op::Input) {
                const std::string& name = gi.inputs[n.i[0]].name;
                auto it = feed.v.find(name);
                if (it == feed.v.end()) fail(n.site, "input %s has no host data", name.c_str());
                if ((long)it->second.size() != n.shape.numel())
                    fail(n.site, "input %s: %zu values for %s", name.c_str(), it->second.size(), shape_str(n.shape).c_str());
                v = it->second;
                for (double& x : v) {
                    if (n.dt == DType::I32 && x != std::floor(x)) fail(n.site, "input %s: non-integer i32 value", name.c_str());
                    if (n.dt == DType::U8 && (x != std::floor(x) || x < 0.0 || x > 255.0))
                        fail(n.site, "input %s: u8 value outside [0, 255]", name.c_str());
                    if (n.dt == DType::Act) x = rd(x);
                }
            } else if (n.op == Op::Param) {
                const Param& p = gi.params[n.i[0]];
                if (!p.group->finalized) fail(n.site, "parameter values before Registry::finalize");
                if (p.group->bound) fail(n.site, "group %s is bound to a device store: no host values", p.group->name.c_str());
                const float* w = p.group->w.data() + p.group->specs[p.id].offset;
                v.assign(w, w + n.shape.numel());
            }
        }
    }

    // Every non-leaf node with live[k] (all when null), in order; pinned nodes take base values.
    void run(const std::vector<char>* live = nullptr, const std::vector<char>* pin = nullptr,
             const std::vector<std::vector<double>>* base = nullptr) {
        for (size_t k = 0; k < gi.nodes.size(); k++) {
            Op op = gi.nodes[k].op;
            if (op == Op::Input || op == Op::Param) continue;
            if (live && (k >= live->size() || !(*live)[k])) continue;
            if (pin && (*pin)[k]) val[k] = (*base)[k];
            else eval((uint32_t)k);
        }
    }

    void eval(uint32_t k) {
        const Node& n = gi.nodes[k];
        Shape o = n.shape;
        std::vector<double>& out = val[k];
        out.assign(o.numel(), 0.0);
        if (info(n.op).kind == OpKind::Elementwise) {
            const std::vector<double>* x[3] = {};
            Bcast bc[3] = {{o, o}, {o, o}, {o, o}};
            bool same[3] = {true, true, true};
            bool scalar[3] = {false, false, false};
            for (int j = 0; j < 3; j++)
                if (n.in[j] != NONE) {
                    Shape s = gi.nodes[n.in[j]].shape;
                    x[j] = &val[n.in[j]];
                    same[j] = same_shape(s, o);
                    scalar[j] = s.numel() == 1;
                    if (!same[j] && !scalar[j]) bc[j] = Bcast(s, o);
                }
            long nout = o.numel();
            for (long e = 0; e < nout; e++) {
                double a = (*x[0])[same[0] ? e : scalar[0] ? 0 : bc[0].at(e)];
                double b = x[1] ? (*x[1])[same[1] ? e : scalar[1] ? 0 : bc[1].at(e)] : 0.0;
                double c = x[2] ? (*x[2])[same[2] ? e : scalar[2] ? 0 : bc[2].at(e)] : 0.0;
                out[e] = elementwise(n, a, b, c);
            }
        } else {
            eval_other(n, o, out);
        }
        if (casts == Casts::Mirror && n.dt == DType::Act)
            for (double& x : out) x = bf16_round(x);
    }

    void eval_other(const Node& n, Shape o, std::vector<double>& out) {
        auto in = [&](int j) -> const std::vector<double>& { return val[n.in[j]]; };
        auto ins = [&](int j) { return gi.nodes[n.in[j]].shape; };
        switch (n.op) {
        case Op::Const: out[0] = n.f[0]; break;
        case Op::Iota:  // one axis of size n, all others 1
            for (long e = 0; e < o.numel(); e++) out[e] = (double)e;
            break;
        case Op::Normal: {
            uint32_t seed = (uint32_t)(int64_t)in(0)[0] ^ (uint32_t)n.i[0];
            long R = o.d[0], C = o.numel() / R;
            for (long r = 0; r < R; r++)
                for (long c = 0; c < C; c++) out[r * C + c] = normal01(seed, (uint32_t)r, (uint32_t)c);
            break;
        }
        case Op::Reshape: out = in(0); break;
        case Op::Permute: {
            Shape xs = ins(0);
            std::vector<int> p = perm_of(n);
            long xst[kMaxRank];
            xst[xs.rank - 1] = 1;
            for (int k = xs.rank - 2; k >= 0; k--) xst[k] = xst[k + 1] * xs.d[k + 1];
            for (long e = 0; e < o.numel(); e++) {
                long r = e, src = 0;
                for (int k = o.rank - 1; k >= 0; k--) src += (r % o.d[k]) * xst[p[k]], r /= o.d[k];
                out[e] = in(0)[src];
            }
            break;
        }
        case Op::Slice:
        case Op::Pad: {
            int axis = (int)n.i[0];
            long lo = n.i[1];
            Split xs(ins(0), axis), os(o, axis);
            for (long a = 0; a < xs.outer; a++)
                for (long j = 0; j < std::min(xs.n, os.n); j++)
                    for (long i = 0; i < xs.inner; i++) {
                        if (n.op == Op::Slice) out[(a * os.n + j) * os.inner + i] = in(0)[(a * xs.n + lo + j) * xs.inner + i];
                        else out[(a * os.n + lo + j) * os.inner + i] = in(0)[(a * xs.n + j) * xs.inner + i];
                    }
            break;
        }
        case Op::Concat: {
            int axis = (int)n.i[0];
            Split as(ins(0), axis), bs(ins(1), axis), os(o, axis);
            for (long a = 0; a < os.outer; a++)
                for (long i = 0; i < os.inner; i++) {
                    for (long j = 0; j < as.n; j++) out[(a * os.n + j) * os.inner + i] = in(0)[(a * as.n + j) * as.inner + i];
                    for (long j = 0; j < bs.n; j++)
                        out[(a * os.n + as.n + j) * os.inner + i] = in(1)[(a * bs.n + j) * bs.inner + i];
                }
            break;
        }
        case Op::Gather: {
            int axis = (int)n.i[0];
            Split xs(ins(0), axis);
            Bcast bi(ins(1), o);
            for (long e = 0; e < o.numel(); e++) {
                long ix = (long)in(1)[bi.at(e)];
                if (ix < 0 || ix >= xs.n) fail(n.site, "gather: index %ld outside [0, %ld)", ix, xs.n);
                long a = e / xs.inner, i = e % xs.inner;
                out[e] = in(0)[(a * xs.n + ix) * xs.inner + i];
            }
            break;
        }
        case Op::Onehot: {
            long N = o[-1], R = o.numel() / N;
            for (long r = 0; r < R; r++)
                for (long w = 0; w < N; w++) out[r * N + w] = in(0)[r] == w;
            break;
        }
        case Op::Sum:
        case Op::SumRows: {
            Split xs(ins(0), (int)n.i[0]);
            for (long a = 0; a < xs.outer; a++)
                for (long j = 0; j < xs.n; j++)
                    for (long i = 0; i < xs.inner; i++) out[a * xs.inner + i] += in(0)[(a * xs.n + j) * xs.inner + i];
            break;
        }
        case Op::ReduceMax:
        case Op::ArgMax: {  // the first maximum among the elements the mask lets in; none: 0 / -1
            Shape x = ins(0);
            Split xs(x, (int)n.i[0]);
            bool masked = n.in[1] != NONE;
            Bcast bm(masked ? ins(1) : x, x);
            for (long a = 0; a < xs.outer; a++)
                for (long i = 0; i < xs.inner; i++) {
                    long best = -1;
                    for (long j = 0; j < xs.n; j++) {
                        long e = (a * xs.n + j) * xs.inner + i;
                        if (masked && in(1)[bm.at(e)] == 0) continue;
                        if (best < 0 || in(0)[e] > in(0)[(a * xs.n + best) * xs.inner + i]) best = j;
                    }
                    double m = best < 0 ? 0.0 : in(0)[(a * xs.n + best) * xs.inner + i];
                    out[a * xs.inner + i] = n.op == Op::ReduceMax ? m : (double)best;
                }
            break;
        }
        case Op::TableLookup: {
            const std::vector<double>& tab = in(0);
            int N = (int)tab.size();
            double lo = n.f[0], step = (n.f[1] - n.f[0]) / (N - 1);
            for (long e = 0; e < o.numel(); e++) {
                double x = in(1)[e];
                if (x <= tab[0]) { out[e] = n.f[0]; continue; }
                if (x >= tab[N - 1]) { out[e] = n.f[1]; continue; }
                int a = 0, b = N - 1;
                while (b - a > 1) {
                    int m = (a + b) >> 1;
                    if (tab[m] <= x) a = m;
                    else b = m;
                }
                double t = (x - tab[a]) / std::max(tab[b] - tab[a], 1e-30);
                out[e] = lo + (a + t) * step;
            }
            break;
        }
        case Op::Extern: {
            const ExternCall& call = gi.externs[n.i[0]];
            std::vector<HostTensor> xs, ys;
            for (size_t j = 0; j < call.inputs.size(); j++) {
                uint32_t i = call.inputs[j];
                xs.push_back({gi.nodes[i].shape, val[i]});
                if ((call.op.act_mask >> j) & 1u)
                    for (double& v : xs.back().v) v = rd(v);
            }
            for (const TensorSpec& t : call.op.outputs) ys.push_back({t.shape, std::vector<double>(t.shape.numel(), 0.0)});
            call.op.host(xs, ys);
            for (size_t k = 0; k < ys.size(); k++)
                if (ys[k].v.size() != (size_t)call.op.outputs[k].shape.numel())
                    fail(n.site, "extern %s: output %zu has %zu values", call.op.name.c_str(), k, ys[k].v.size());
            ext[n.i[0]] = std::move(ys);
            break;
        }
        case Op::ExternOut: out = ext[gi.nodes[n.in[0]].i[0]][n.i[0]].v; break;
        case Op::Embed: {
            long N = ins(0).d[0], W = o[-1], R = o.numel() / W;
            for (long r = 0; r < R; r++) {
                long id = (long)in(1)[r];
                if (id < 0 || id >= N) fail(n.site, "embed: id %ld outside [0, %ld)", id, N);
                for (long w = 0; w < W; w++) out[r * W + w] = in(0)[id * W + w];
            }
            break;
        }
        case Op::EmbedGrad: {
            long W = o.d[1], R = ins(1).numel();
            for (long r = 0; r < R; r++) {
                long id = (long)in(1)[r];
                for (long w = 0; w < W; w++) out[id * W + w] += in(0)[r * W + w];
            }
            break;
        }
        case Op::Linear: {
            auto round_if = [&](const std::vector<double>& v, std::vector<double>& tmp) -> const std::vector<double>& {
                if (casts != Casts::Mirror) return v;
                tmp = v;
                for (double& x : tmp) x = bf16_round(x);
                return tmp;
            };
            std::vector<double> xr, Wr;
            const std::vector<double>& x = round_if(in(0), xr);
            const std::vector<double>& W = round_if(in(1), Wr);
            const std::vector<double>& b = in(2);
            long I = ins(0)[-1], O = o[-1], R = o.numel() / O;
            for (long r = 0; r < R; r++)
                for (long j = 0; j < O; j++) {
                    double s = b[j];
                    for (long i = 0; i < I; i++) s += W[j * I + i] * x[r * I + i];
                    out[r * O + j] = s;
                }
            break;
        }
        case Op::GemmDx: {
            auto round_if = [&](const std::vector<double>& v, std::vector<double>& tmp) -> const std::vector<double>& {
                if (casts != Casts::Mirror) return v;
                tmp = v;
                for (double& x : tmp) x = bf16_round(x);
                return tmp;
            };
            std::vector<double> dyr, Wr;
            const std::vector<double>& dy = round_if(in(0), dyr);
            const std::vector<double>& W = round_if(in(1), Wr);
            long O = ins(0)[-1], I = o[-1], R = o.numel() / I;
            for (long r = 0; r < R; r++)
                for (long i = 0; i < I; i++) {
                    double s = 0;
                    for (long j = 0; j < O; j++) s += dy[r * O + j] * W[j * I + i];
                    out[r * I + i] = s;
                }
            break;
        }
        case Op::GemmDw: {
            auto round_if = [&](const std::vector<double>& v, std::vector<double>& tmp) -> const std::vector<double>& {
                if (casts != Casts::Mirror) return v;
                tmp = v;
                for (double& x : tmp) x = bf16_round(x);
                return tmp;
            };
            std::vector<double> dyr, xr;
            const std::vector<double>& dy = round_if(in(0), dyr);
            const std::vector<double>& x = round_if(in(1), xr);
            long O = o.d[0], I = o.d[1], R = ins(0).numel() / O;
            for (long j = 0; j < O; j++)
                for (long i = 0; i < I; i++) {
                    double s = 0;
                    for (long r = 0; r < R; r++) s += dy[r * O + j] * x[r * I + i];
                    out[j * I + i] = s;
                }
            break;
        }
        case Op::Bmm: {
            bool ta = n.i[0] & 1, tb = n.i[0] & 2;
            int ad[kMaxRank], bd[kMaxRank], od[kMaxRank];
            pad4(ins(0), ad), pad4(ins(1), bd), pad4(o, od);
            long M = od[2], N = od[3], K = ta ? ad[2] : ad[3];
            auto round_if = [&](const std::vector<double>& v, std::vector<double>& tmp) -> const std::vector<double>& {
                if (casts != Casts::Mirror) return v;
                tmp = v;
                for (double& x : tmp) x = bf16_round(x);
                return tmp;
            };
            std::vector<double> ar, br;
            const std::vector<double>& a0 = round_if(in(0), ar);
            const std::vector<double>& b0v = round_if(in(1), br);
            for (long b0 = 0; b0 < od[0]; b0++)
                for (long b1 = 0; b1 < od[1]; b1++) {
                    const double* A = a0.data() + ((ad[0] == 1 ? 0 : b0) * ad[1] + (ad[1] == 1 ? 0 : b1)) * ad[2] * ad[3];
                    const double* B = b0v.data() + ((bd[0] == 1 ? 0 : b0) * bd[1] + (bd[1] == 1 ? 0 : b1)) * bd[2] * bd[3];
                    double* C = out.data() + (b0 * od[1] + b1) * M * N;
                    for (long m = 0; m < M; m++)
                        for (long j = 0; j < N; j++) {
                            double s = 0;
                            for (long k = 0; k < K; k++)
                                s += (ta ? A[k * ad[3] + m] : A[m * ad[3] + k]) * (tb ? B[j * bd[3] + k] : B[k * bd[3] + j]);
                            C[m * N + j] = s;
                        }
                }
            break;
        }
        case Op::Scan:
        case Op::ScanRev:
        case Op::ScanPrev: eval_scan(n, o, out); break;
        case Op::Output:
        case Op::StoreRows:
        case Op::LogOut: out = in(0); break;
        default: assert(false && "no host eval for op");
        }
    }

    // Sequences layout: rows t * E + j.
    void eval_scan(const Node& n, Shape o, std::vector<double>& out) {
        const Graph::SeqLayout& q = gi.seq;
        if (n.op != Op::Scan && q.kind != Graph::SeqLayout::Sequences)
            fail(n.site, "%s: gradients flow through the Sequences layout only", info(n.op).name);
        const std::vector<double>&env = val[q.env.id_], &done = val[q.done.id_], &trunc = val[q.trunc.id_];
        int T = q.T, E = q.E;
        long H = o.numel() / o.d[0];
        auto reset = [&](int t, int j) {
            long row = (long)t * E + j;
            return t > 0 && (done[row - E] != 0 || trunc[row - E] != 0);
        };
        auto h0_of = [&](uint32_t h0n, int j, long c) {
            long e = (long)env[j];
            if (e < 0 || e >= q.N) fail(n.site, "scan: env %ld outside [0, %d)", e, q.N);
            return val[h0n][e * H + c];
        };
        const std::vector<double>& x0 = val[n.in[0]];
        for (int j = 0; j < E; j++)
            for (long c = 0; c < H; c++) {
                if (n.op == Op::Scan) {
                    const std::vector<double>& b = val[n.in[1]];
                    double h = 0.0;
                    for (int t = 0; t < T; t++) {
                        long i = ((long)t * E + j) * H + c;
                        double hp = reset(t, j) ? 0.0 : t == 0 ? h0_of(n.in[2], j, c) : h;
                        out[i] = h = x0[i] * hp + b[i];
                    }
                } else if (n.op == Op::ScanRev) {  // x0 = a, in1 = dy
                    const std::vector<double>& dy = val[n.in[1]];
                    double lam = 0.0;
                    for (int t = T - 1; t >= 0; t--) {
                        long i = ((long)t * E + j) * H + c;
                        double next = t + 1 < T && !reset(t + 1, j) ? x0[i + (long)E * H] * lam : 0.0;
                        out[i] = lam = dy[i] + next;
                    }
                } else {  // ScanPrev: x0 = h
                    for (int t = 0; t < T; t++) {
                        long i = ((long)t * E + j) * H + c;
                        out[i] = reset(t, j) ? 0.0 : t == 0 ? h0_of(n.in[1], j, c) : x0[i - (long)E * H];
                    }
                }
            }
    }
};

struct HostRunImpl {
    GraphImpl* gi;
    uint32_t loss;
    Adjoints adj;
    HostEval ev;
    HostRunImpl(GraphImpl& g, uint32_t l, Casts c) : gi(&g), loss(l), adj(backward(g, l, grad_leaves(g, l))), ev(g, c) {}
};

}  // namespace detail
}  // namespace ad
