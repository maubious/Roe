// codegen.h — CUDA/HIP kernel source generation for lowered regions. Host-only.
#pragma once

#include <map>
#include <set>

#include "ad/compile.h"

namespace ad {
namespace detail {

inline std::string strf(const char* f, ...) {
    char b[2048];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}

// What every generated module starts with: act_t as the build defines it
// (gemm.cuh), the counter RNG of nn.cuh, and the fixed-order group reductions.
inline std::string rtc_prelude() {
    std::string s =
        "typedef unsigned int u32;\n"
        "#define AD_NONE 0x7fffffff\n";
#ifdef ROE_FP32
    s += "typedef float act_t;\n"
         "__device__ __forceinline__ float act2f(act_t x) { return x; }\n"
         "__device__ __forceinline__ act_t f2act(float x) { return x; }\n";
#else
    s += "typedef unsigned short act_t;\n"
         "__device__ __forceinline__ float act2f(act_t x) { return __uint_as_float((u32)x << 16); }\n"
         "__device__ __forceinline__ act_t f2act(float f) {\n"
         "    u32 u = __float_as_uint(f);\n"
         "    if ((u & 0x7fffffffu) > 0x7f800000u) return (act_t)((u >> 16) | 0x40);\n"
         "    u += 0x7fffu + ((u >> 16) & 1u);\n"
         "    return (act_t)(u >> 16);\n"
         "}\n";
#endif
    s += R"(#ifdef __CUDACC__
#define AD_SHFL_XOR(v, o) __shfl_xor_sync(0xffffffffu, v, o, 32)
#define AD_SHFL_UP(v, o) __shfl_up_sync(0xffffffffu, v, o, 32)
#else
#define AD_SHFL_XOR(v, o) __shfl_xor(v, o, 32)
#define AD_SHFL_UP(v, o) __shfl_up(v, o, 32)
#endif
__device__ __forceinline__ u32 ad_pcg(u32 v) {
    u32 state = v * 747796405u + 2891336453u;
    u32 word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ __forceinline__ float ad_uniform01(u32 seed, u32 a, u32 b) {
    return (ad_pcg(seed ^ ad_pcg(a ^ ad_pcg(b))) >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float ad_normal01(u32 seed, u32 a, u32 b) {
    float u1 = ad_uniform01(seed, a, 2u * b) + 1e-7f, u2 = ad_uniform01(seed, a, 2u * b + 1u);
    return sqrtf(-2.0f * __logf(u1)) * __cosf(6.283185307f * u2);
}
__device__ __forceinline__ float ad_lookup(const float* __restrict__ tab, int n, float x, float lo, float hi) {
    if (x <= tab[0]) return lo;
    if (x >= tab[n - 1]) return hi;
    int a = 0, b = n - 1;
    while (b - a > 1) {
        int m = (a + b) >> 1;
        if (tab[m] <= x) a = m;
        else b = m;
    }
    float t = (x - tab[a]) / fmaxf(tab[b] - tab[a], 1e-30f);
    return lo + (a + t) * ((hi - lo) / (n - 1));
}
// Sum over the T threads of a group (aligned, T a power of two); every
// thread gets the same bits.
template <int T>
__device__ __forceinline__ float ad_gsum(float v, float* scr) {
#pragma unroll
    for (int o = (T < 32 ? T : 32) / 2; o > 0; o >>= 1) v += AD_SHFL_XOR(v, o);
    if constexpr (T > 32) {
        __syncthreads();
        if ((threadIdx.x & 31) == 0) scr[threadIdx.x >> 5] = v;
        __syncthreads();
        const int w0 = (threadIdx.x / T) * (T / 32);
        v = scr[w0];
#pragma unroll
        for (int k = 1; k < T / 32; k++) v += scr[w0 + k];
    }
    return v;
}
template <int T>
__device__ __forceinline__ float ad_gmaxv(float v, float* scr) {
#pragma unroll
    for (int o = (T < 32 ? T : 32) / 2; o > 0; o >>= 1) {
        float ov = AD_SHFL_XOR(v, o);
        v = ov > v ? ov : v;
    }
    if constexpr (T > 32) {
        __syncthreads();
        if ((threadIdx.x & 31) == 0) scr[threadIdx.x >> 5] = v;
        __syncthreads();
        const int w0 = (threadIdx.x / T) * (T / 32);
        v = scr[w0];
#pragma unroll
        for (int k = 1; k < T / 32; k++) v = scr[w0 + k] > v ? scr[w0 + k] : v;
    }
    return v;
}
// Max with its index over a group, lowest index on ties; AD_NONE: no element.
template <int T>
__device__ __forceinline__ void ad_gmax(float& v, int& j, float* scr, int* scrj) {
#pragma unroll
    for (int o = (T < 32 ? T : 32) / 2; o > 0; o >>= 1) {
        float ov = AD_SHFL_XOR(v, o);
        int oj = AD_SHFL_XOR(j, o);
        if (ov > v || (ov == v && oj < j)) v = ov, j = oj;
    }
    if constexpr (T > 32) {
        __syncthreads();
        if ((threadIdx.x & 31) == 0) scr[threadIdx.x >> 5] = v, scrj[threadIdx.x >> 5] = j;
        __syncthreads();
        const int w0 = (threadIdx.x / T) * (T / 32);
        v = scr[w0], j = scrj[w0];
#pragma unroll
        for (int k = 1; k < T / 32; k++)
            if (scr[w0 + k] > v || (scr[w0 + k] == v && scrj[w0 + k] < j)) v = scr[w0 + k], j = scrj[w0 + k];
    }
}
)";
    return s;
}

// ------------------------------------------------------- index tuples
struct Ix {
    std::string s;
    int lvl = 0;
    bool lit = true;
    long c = 0;
};
inline Ix ixc(long c) {
    Ix i;
    i.s = std::to_string(c), i.c = c;
    return i;
}
inline Ix ixv(std::string s, int lvl) {
    Ix i;
    i.s = std::move(s), i.lvl = lvl, i.lit = false;
    return i;
}
inline Ix ix_add(const Ix& a, const Ix& b) {
    if (a.lit && b.lit) return ixc(a.c + b.c);
    if (a.lit && a.c == 0) return b;
    if (b.lit && b.c == 0) return a;
    return ixv("(" + a.s + " + " + b.s + ")", std::max(a.lvl, b.lvl));
}
inline Ix ix_mul(const Ix& a, long c) {
    if (a.lit || c == 0) return ixc(a.lit ? a.c * c : 0);
    return c == 1 ? a : ixv("(" + a.s + " * " + std::to_string(c) + ")", a.lvl);
}
inline Ix ix_div(const Ix& a, long c) {
    if (a.lit) return ixc(a.c / c);
    return c == 1 ? a : ixv("(" + a.s + " / " + std::to_string(c) + ")", a.lvl);
}
inline Ix ix_mod(const Ix& a, long c) {
    if (c == 1) return ixc(0);
    if (a.lit) return ixc(a.c % c);
    return ixv("(" + a.s + " % " + std::to_string(c) + ")", a.lvl);
}
inline void strides(Shape s, long st[kMaxRank]) {
    long acc = 1;
    for (int a = s.rank - 1; a >= 0; a--) st[a] = acc, acc *= s.d[a];
}
// sum of idx[a] * stride over axes >= from
inline Ix flatten(const std::vector<Ix>& idx, Shape s, int from) {
    long st[kMaxRank];
    strides(s, st);
    Ix f = ixc(0);
    for (int a = from; a < s.rank; a++) f = ix_add(f, ix_mul(idx[a], st[a]));
    return f;
}
// axes >= from of s from a flat index in [0, bound)
inline void decompose(const Ix& flat, Shape s, int from, long bound, std::vector<Ix>& idx) {
    long st[kMaxRank];
    strides(s, st);
    idx.resize(s.rank);
    for (int a = from; a < s.rank; a++) {
        if (s.d[a] == 1) {
            idx[a] = ixc(0);
            continue;
        }
        Ix q = ix_div(flat, st[a]);
        idx[a] = bound <= st[a] * s.d[a] ? q : ix_mod(q, s.d[a]);
    }
}
inline std::string flit(double v) {
    float f = (float)v;
    if (std::isinf(f)) return f > 0 ? "__int_as_float(0x7f800000)" : "__int_as_float(0xff800000)";
    if (std::isnan(f)) return "__int_as_float(0x7fc00000)";
    std::string s = strf("%af", (double)f);
    return f < 0 ? "(" + s + ")" : s;
}

// gemm.cuh's GemmKind values
enum GemmOp : int { GEMM_NONE = -1, GEMM_OP_FWD = 0, GEMM_OP_DX = 1, GEMM_OP_DW = 2, GEMM_OP_FWD16 = 3 };

struct Kernel {
    std::string name, body, src, about;
    int grid = 1, block = kBlock;
    std::vector<int> args;      // buffers, in parameter order; a GEMM: p0, p1, out[, bias]
    std::vector<char> written;  // per arg
    LaunchUse use;
    bool log = false;
    int gemm = GEMM_NONE;
    int gB = 0, gin = 0, gout = 0;
    float beta = 0.0f;
    std::function<void(const LaunchCtx&)> native;
    std::vector<int> in_bufs, out_bufs;
    int scratch_buf = -1;
};

inline int add_karg(Kernel& k, int b, bool w) {
    auto it = std::find(k.args.begin(), k.args.end(), b);
    if (it == k.args.end()) k.args.push_back(b), k.written.push_back(w);
    else k.written[it - k.args.begin()] |= w;
    (w ? k.use.writes : k.use.reads).push_back(b);
    return b;
}

inline std::string bmm_batch_off(const int* x) {
    return strf("((%s) * %d + (%s)) * %ld", x[0] == 1 ? "0" : "z0", x[1], x[1] == 1 ? "0" : "z1",
                (long)x[2] * x[3]);
}

// ------------------------------------------------------------ row kernels
struct Val {
    std::string e;
    int lvl = 0;
    bool i32 = false;
};

struct RowGen {
    Lowering& L;
    const Region& g;
    std::string name;
    int T, G;
    std::string out;                 // the row body so far
    std::vector<std::string> code[3];  // statements waiting for their scope
    std::map<std::string, Val> memo[3];
    int depth = 0, nv = 0;
    std::map<int, std::pair<bool, bool>> args;  // buffer -> (read, written)
    std::map<uint32_t, int> kind;               // local reduction -> 0 registers, 1 shared memory
    std::string shared;
    int scr_n = 0, scrj_n = 0;
    bool row_sync = false;
    std::vector<uint32_t> caches;  // graph order
    std::set<uint32_t> cready;
    std::set<uint32_t> cshared;    // caches read off their element
    bool dry = false;
    long trip[3] = {1, 1, 1};
    double work = 0;
    std::map<uint32_t, double> evals;

    RowGen(Lowering& l, const Region& r, std::string nm) : L(l), g(r), name(std::move(nm)), T(r.threads), G(r.block / r.threads) {}

    std::string bufp(int b, bool write) {
        auto& a = args[b];
        (write ? a.second : a.first) = true;
        return "b" + std::to_string(b);
    }
    Val emit(int lvl, bool i32, const std::string& expr);
    Val val(uint32_t k, const std::vector<Ix>& idx);
    Val eval_scoped(uint32_t k, const std::vector<Ix>& idx, std::vector<std::string>& stmts);
    Val compute(uint32_t k, const std::vector<Ix>& idx);
    Val load(uint32_t k, const std::vector<Ix>& idx);
    Val local(uint32_t k, const std::vector<Ix>& idx);
    Ix pin(const Ix& i);

    void open(int lvl) {
        depth = lvl;
        code[lvl].clear(), memo[lvl].clear();
    }
    std::string close(int lvl) {
        std::string s;
        for (const std::string& c : code[lvl]) s += c + "\n";
        code[lvl].clear(), memo[lvl].clear();
        depth = lvl - 1;
        return s;
    }
    void flush_row() {
        for (const std::string& c : code[0]) out += c + "\n";
        code[0].clear();
    }
    std::string lane_head(long n) const {
        long q = (n + T - 1) / T;
        std::string h = q <= 64 ? "#pragma unroll\n" : "";
        h += strf("for (int q = 0; q < %ld; q++) {\nconst int e = t + q * %d;\n", q, T);
        if (n % T) h += strf("if (e < %ld) {\n", n);
        return h;
    }

    void gen_reductions();
    void gen_lane_items();
    Kernel kernel();
    void cone(uint32_t k, bool root, std::vector<char>& seen, std::set<uint32_t>& mine, std::vector<uint32_t>& out) const;
    double trial(const std::vector<uint32_t>& cs, std::map<uint32_t, double>* ev, std::set<uint32_t>* sh = nullptr) const;
};

inline Val RowGen::emit(int lvl, bool i32, const std::string& expr) {
    Val v{"v" + std::to_string(nv++), lvl, i32};
    code[lvl].push_back(strf("const %s %s = %s;", i32 ? "int" : "float", v.e.c_str(), expr.c_str()));
    if (dry) {
        double c = 1;
        for (const char* f : {"erff(", "__expf(", "__logf(", "tanhf(", "log1pf(", "expm1f(", "sqrtf(", "powf(",
                              "ad_lookup(", "ad_normal01("})
            for (size_t p = expr.find(f); p != std::string::npos; p = expr.find(f, p + 1)) c += 8;
        for (char ch : expr) {
            if (ch == '/') c += 3;
            if (ch == '[') c += 1;
        }
        work += trip[lvl] * c;
    }
    return v;
}
inline Ix RowGen::pin(const Ix& i) {
    if (i.lit) return i;
    Val v = emit(i.lvl, true, i.s);
    return ixv(v.e, i.lvl);
}

inline Val RowGen::val(uint32_t k, const std::vector<Ix>& idx) {
    std::string key = std::to_string(k);
    for (const Ix& i : idx) key += "," + i.s;
    for (int l = 0; l <= depth; l++) {
        auto it = memo[l].find(key);
        if (it != memo[l].end()) return it->second;
    }
    Val v;
    if (cready.count(k) && idx[0].s == "r") {
        Shape sh = L.N(k).shape;
        Ix o = flatten(idx, sh, 1);
        long O = sh.numel() / sh.d[0];
        if (o.s == "e" && (O + T - 1) / T <= kCacheRegs) {
            v = {strf("cr%u[q]", k), 1, false};
        } else {
            if (dry) cshared.insert(k);
            else assert(cshared.count(k));
            v = emit(o.lvl, false, strf("c%u[g * %ld + %s]", k, O, o.s.c_str()));
        }
    } else {
        v = compute(k, idx);
    }
    if (dry) evals[k] += trip[v.lvl];
    memo[v.lvl][key] = v;
    return v;
}
inline Val RowGen::eval_scoped(uint32_t k, const std::vector<Ix>& idx, std::vector<std::string>& stmts) {
    std::vector<std::string> saved = std::move(code[depth]);
    std::map<std::string, Val> memo_saved = memo[depth];
    code[depth].clear();
    Val v = val(k, idx);
    stmts = std::move(code[depth]);
    code[depth] = std::move(saved), memo[depth] = std::move(memo_saved);
    return v;
}

// the index of x that broadcasting reads at index idx of shape o
inline std::vector<Ix> bcast_idx(Shape x, Shape o, const std::vector<Ix>& idx) {
    int off = o.rank - x.rank;
    std::vector<Ix> r(x.rank);
    for (int a = 0; a < x.rank; a++) r[a] = x.d[a] == 1 ? ixc(0) : idx[a + off];
    return r;
}

inline Val RowGen::load(uint32_t k, const std::vector<Ix>& idx) {
    int b = L.mem_buf(k);
    Ix off = flatten(idx, L.N(k).shape, 0);
    std::string p = bufp(b, false) + "[" + off.s + "]";
    DType dt = L.bufs[b].dt;
    return emit(off.lvl, dt == DType::I32, dt == DType::Act ? "act2f(" + p + ")" : dt == DType::U8 ? "(float)" + p : p);
}

inline Val RowGen::local(uint32_t k, const std::vector<Ix>& idx) {
    const Node& n = L.N(k);
    assert(idx[0].s == "r" || g.R == 1);
    long O = n.shape.numel() / n.shape.d[0];
    Ix o = flatten(idx, n.shape, 1);
    bool i32 = n.dt == DType::I32;
    std::string base = "r" + std::to_string(k) + "_";
    if (kind[k] == 1) return emit(o.lvl, i32, strf("s%u[g * %ld + %s]", k, O, o.s.c_str()));
    if (o.lit) return {base + std::to_string(o.c), 0, i32};
    std::string sel = base + std::to_string(O - 1);
    for (long i = O - 2; i >= 0; i--) sel = strf("(%s == %ld ? %s%ld : %s)", o.s.c_str(), i, base.c_str(), i, sel.c_str());
    return emit(o.lvl, i32, sel);
}

inline Val RowGen::compute(uint32_t k, const std::vector<Ix>& idx) {
    const Node& n = L.N(k);
    Shape s = n.shape;
    bool i32 = n.dt == DType::I32;
    auto in = [&](int j) { return val(n.in[j], bcast_idx(L.N(n.in[j]).shape, s, idx)); };
    auto lv = [](std::initializer_list<int> l) { return std::max(l); };
    switch (n.op) {
    case Op::Const: return {i32 ? std::to_string((long)n.f[0]) : flit(n.f[0]), 0, i32};
    case Op::Iota: {
        const Ix& i = idx[n.i[0]];
        if (i.lit) return {flit((double)i.c), 0, false};
        return emit(i.lvl, false, "(float)" + i.s);
    }
    case Op::Input: case Op::Param: case Op::SumRows: case Op::Linear: case Op::GemmDx: case Op::GemmDw:
    case Op::Bmm: case Op::EmbedGrad: case Op::ExternOut: case Op::Scan: case Op::ScanRev: return load(k, idx);
    case Op::ScanPrev: {
        const Graph::SeqLayout& q = L.gi.seq;
        if (q.kind != Graph::SeqLayout::Sequences)
            fail(n.site, "scan_prev: gradients flow through the Sequences layout only");
        Ix r_ix = pin(idx[0]);
        Val t_v = emit(r_ix.lvl, true, strf("(%s / %d)", r_ix.s.c_str(), q.E));
        Val j_v = emit(r_ix.lvl, true, strf("(%s %% %d)", r_ix.s.c_str(), q.E));
        Val prev_r = emit(r_ix.lvl, true, strf("(%s > 0 ? %s - %d : 0)", t_v.e.c_str(), r_ix.s.c_str(), q.E));
        auto seq_val = [&](uint32_t id, const Ix& ix) {
            std::vector<Ix> ii;
            decompose(ix, L.N(id).shape, 0, L.N(id).shape.numel(), ii);
            return val(id, ii);
        };
        Val dn = seq_val(q.done.id_, ixv(prev_r.e, prev_r.lvl));
        Val tr = seq_val(q.trunc.id_, ixv(prev_r.e, prev_r.lvl));
        Val cut = emit(lv({t_v.lvl, dn.lvl, tr.lvl}), true,
                       strf("(%s > 0 && (%s != 0.f || %s != 0.f))", t_v.e.c_str(), dn.e.c_str(), tr.e.c_str()));
        Val env_v = seq_val(q.env.id_, ixv(j_v.e, j_v.lvl));
        std::vector<Ix> hi = idx, h0i = idx;
        hi[0] = ixv(prev_r.e, prev_r.lvl);
        h0i[0] = ixv(env_v.e, env_v.lvl);
        std::vector<std::string> sh0, sh;
        Val h0v = eval_scoped(n.in[1], h0i, sh0);
        Val hv = eval_scoped(n.in[0], hi, sh);
        if (sh0.empty() && sh.empty())
            return emit(lv({cut.lvl, t_v.lvl, h0v.lvl, hv.lvl}), false,
                        strf("(%s ? 0.f : (%s == 0 ? %s : %s))", cut.e.c_str(), t_v.e.c_str(), h0v.e.c_str(), hv.e.c_str()));
        Val v{"v" + std::to_string(nv++), depth, false};
        std::string blk = strf("float %s;\nif (%s) {\n%s = 0.f;\n} else if (%s == 0) {\n", v.e.c_str(),
                               cut.e.c_str(), v.e.c_str(), t_v.e.c_str());
        for (const std::string& x : sh0) blk += x + "\n";
        blk += strf("%s = %s;\n} else {\n", v.e.c_str(), h0v.e.c_str());
        for (const std::string& x : sh) blk += x + "\n";
        blk += strf("%s = %s;\n}", v.e.c_str(), hv.e.c_str());
        code[depth].push_back(blk);
        return v;
    }
    case Op::Sum: case Op::ReduceMax: case Op::ArgMax:
        if (kind.count(k)) return local(k, idx);
        return load(k, idx);
    case Op::Detach: case Op::Expand: return in(0);
    case Op::Sigmoid: {
        Val a = in(0);
        return emit(a.lvl, false, strf("__fdividef(1.f, 1.f + __expf(-%s))", a.e.c_str()));
    }
    case Op::Silu: {
        Val a = in(0);
        return emit(a.lvl, false, strf("__fdividef(%s, 1.f + __expf(-%s))", a.e.c_str(), a.e.c_str()));
    }
    case Op::Sign: {
        Val a = in(0);
        return emit(a.lvl, false, strf("(%s > 0 ? 1.f : %s < 0 ? -1.f : 0.f)", a.e.c_str(), a.e.c_str()));
    }
    case Op::Sq: {
        Val a = in(0);
        return emit(a.lvl, false, strf("(%s * %s)", a.e.c_str(), a.e.c_str()));
    }
    case Op::Min: case Op::Max: {
        Val a = in(0), b = in(1);
        return emit(lv({a.lvl, b.lvl}), false, strf("(%s %s %s ? %s : %s)", a.e.c_str(), n.op == Op::Min ? "<=" : ">=",
                                                     b.e.c_str(), a.e.c_str(), b.e.c_str()));
    }
    case Op::Where: {  // a side's innermost-scope statements run only when it is taken
        Val c = in(0);
        std::vector<std::string> sa, sb;
        Val a = eval_scoped(n.in[1], bcast_idx(L.N(n.in[1]).shape, s, idx), sa);
        Val b = eval_scoped(n.in[2], bcast_idx(L.N(n.in[2]).shape, s, idx), sb);
        if (sa.empty() && sb.empty())
            return emit(lv({c.lvl, a.lvl, b.lvl}), false, strf("(%s != 0 ? %s : %s)", c.e.c_str(), a.e.c_str(), b.e.c_str()));
        Val v{"v" + std::to_string(nv++), depth, false};
        std::string blk = strf("float %s;\nif (%s != 0) {\n", v.e.c_str(), c.e.c_str());
        for (const std::string& x : sa) blk += x + "\n";
        blk += strf("%s = %s;\n} else {\n", v.e.c_str(), a.e.c_str());
        for (const std::string& x : sb) blk += x + "\n";
        blk += strf("%s = %s;\n}", v.e.c_str(), b.e.c_str());
        code[depth].push_back(blk);
        return v;
    }
    case Op::Clamp: {
        Val a = in(0);
        std::string lo = flit(n.f[0]), hi = flit(n.f[1]);
        return emit(a.lvl, false, strf("fminf(fmaxf(%s, %s), %s)", a.e.c_str(), lo.c_str(), hi.c_str()));
    }
    case Op::Reshape: {
        Shape x = L.N(n.in[0]).shape;
        std::vector<Ix> xi;
        if (x.d[0] == s.d[0]) {
            decompose(flatten(idx, s, 1), x, 1, x.numel() / x.d[0], xi);
            xi[0] = idx[0];
        } else {
            decompose(flatten(idx, s, 0), x, 0, x.numel(), xi);
        }
        return val(n.in[0], xi);
    }
    case Op::Permute: {
        std::vector<int> p = perm_of(n);
        std::vector<Ix> xi(s.rank);
        for (int a = 0; a < s.rank; a++) xi[p[a]] = idx[a];
        return val(n.in[0], xi);
    }
    case Op::Slice: {
        std::vector<Ix> xi = idx;
        xi[n.i[0]] = ix_add(idx[n.i[0]], ixc(n.i[1]));
        return val(n.in[0], xi);
    }
    case Op::Pad: {
        int a = (int)n.i[0];
        long nin = L.N(n.in[0]).shape.d[a];
        Ix p = ix_add(idx[a], ixc(-n.i[1]));
        std::vector<Ix> xi = idx;
        if (p.lit) {
            if (p.c < 0 || p.c >= nin) return {"0.f", 0, false};
            xi[a] = p;
            return val(n.in[0], xi);
        }
        p = pin(p);
        Val ok = emit(p.lvl, true, strf("((unsigned)%s < %ldu)", p.s.c_str(), nin));
        xi[a] = pin(ixv(strf("(%s ? %s : 0)", ok.e.c_str(), p.s.c_str()), p.lvl));
        std::vector<std::string> sx;
        Val x = eval_scoped(n.in[0], xi, sx);
        if (sx.empty()) return emit(lv({x.lvl, ok.lvl}), false, strf("(%s ? %s : 0.f)", ok.e.c_str(), x.e.c_str()));
        Val v{"v" + std::to_string(nv++), depth, false};
        std::string blk = strf("float %s;\nif (%s) {\n", v.e.c_str(), ok.e.c_str());
        for (const std::string& st : sx) blk += st + "\n";
        blk += strf("%s = %s;\n} else {\n%s = 0.f;\n}", v.e.c_str(), x.e.c_str(), v.e.c_str());
        code[depth].push_back(blk);
        return v;
    }
    case Op::Concat: {
        int a = (int)n.i[0];
        long na = L.N(n.in[0]).shape.d[a];
        std::vector<Ix> ai = idx, bi = idx;
        const Ix& i = idx[a];
        if (i.lit) {
            if (i.c < na) return val(n.in[0], ai);
            bi[a] = ixc(i.c - na);
            return val(n.in[1], bi);
        }
        Val c = emit(i.lvl, true, strf("(%s < %ld)", i.s.c_str(), na));
        ai[a] = pin(ixv(strf("(%s ? %s : 0)", c.e.c_str(), i.s.c_str()), i.lvl));
        bi[a] = pin(ixv(strf("(%s ? 0 : %s - %ld)", c.e.c_str(), i.s.c_str(), na), i.lvl));
        std::vector<std::string> sx, sy;
        Val x = eval_scoped(n.in[0], ai, sx);
        Val y = eval_scoped(n.in[1], bi, sy);
        bool out_i32 = x.i32 && y.i32;
        if (sx.empty() && sy.empty())
            return emit(lv({c.lvl, x.lvl, y.lvl}), out_i32, strf("(%s ? %s : %s)", c.e.c_str(), x.e.c_str(), y.e.c_str()));
        Val v{"v" + std::to_string(nv++), depth, out_i32};
        std::string blk = strf("%s %s;\nif (%s) {\n", out_i32 ? "int" : "float", v.e.c_str(), c.e.c_str());
        for (const std::string& st : sx) blk += st + "\n";
        blk += strf("%s = %s;\n} else {\n", v.e.c_str(), x.e.c_str());
        for (const std::string& st : sy) blk += st + "\n";
        blk += strf("%s = %s;\n}", v.e.c_str(), y.e.c_str());
        code[depth].push_back(blk);
        return v;
    }
    case Op::Gather: {
        int a = (int)n.i[0];
        long na = L.N(n.in[0]).shape.d[a];
        Val iv = in(1);
        Val gi = emit(iv.lvl, true, strf("min(max((int)%s, 0), %ld)", iv.e.c_str(), na - 1));
        std::vector<Ix> xi = idx;
        xi[a] = ixv(gi.e, gi.lvl);
        return val(n.in[0], xi);
    }
    case Op::Onehot: {
        Val iv = in(0);
        const Ix& w = idx[s.rank - 1];
        return emit(std::max(iv.lvl, w.lvl), false, strf("((int)%s == %s ? 1.f : 0.f)", iv.e.c_str(), w.s.c_str()));
    }
    case Op::Embed: {
        long rows = L.N(n.in[0]).shape.d[0];
        Val iv = in(1);
        Val gi = emit(iv.lvl, true, strf("min(max((int)%s, 0), %ld)", iv.e.c_str(), rows - 1));
        return val(n.in[0], {ixv(gi.e, gi.lvl), idx[s.rank - 1]});
    }
    case Op::TableLookup: {
        const Node& t = L.N(n.in[0]);
        if ((t.op != Op::Input && t.op != Op::Param) || t.dt != DType::F32)
            fail(n.site, "table_lookup_monotone: the table must be an f32 input or parameter");
        Val x = in(1);
        std::string p = bufp(L.mem_buf(n.in[0]), false);
        return emit(x.lvl, false, strf("ad_lookup(%s, %ld, %s, %s, %s)", p.c_str(), t.shape.numel(), x.e.c_str(),
                                       flit(n.f[0]).c_str(), flit(n.f[1]).c_str()));
    }
    case Op::Normal: {
        Val key = val(n.in[0], std::vector<Ix>(L.N(n.in[0]).shape.rank, ixc(0)));
        Ix col = flatten(idx, s, 1);
        return emit(std::max({key.lvl, col.lvl, idx[0].lvl}), false,
                    strf("ad_normal01((u32)%s ^ %uu, (u32)%s, (u32)%s)", key.e.c_str(), (uint32_t)n.i[0], idx[0].s.c_str(),
                         col.s.c_str()));
    }
    default: break;
    }
    const char* uf = [&]() -> const char* {
        switch (n.op) {
        case Op::Neg: return "(-%s)";
        case Op::Exp: return "__expf(%s)";
        case Op::Log: return "__logf(%s)";
        case Op::Log1p: return "log1pf(%s)";
        case Op::Expm1: return "expm1f(%s)";
        case Op::Tanh: return "tanhf(%s)";
        case Op::Erf: return "erff(%s)";
        case Op::Abs: return "fabsf(%s)";
        case Op::Sqrt: return "sqrtf(%s)";
        case Op::Rsqrt: return "rsqrtf(%s)";
        case Op::Not: return "(%s == 0 ? 1.f : 0.f)";
        default: return nullptr;
        }
    }();
    if (uf) {
        Val a = in(0);
        return emit(a.lvl, false, strf(uf, a.e.c_str()));
    }
    const char* bf = [&]() -> const char* {
        switch (n.op) {
        case Op::Add: return "(%s + %s)";
        case Op::Sub: return "(%s - %s)";
        case Op::Mul: return "(%s * %s)";
        case Op::Div: return "(%s / %s)";
        case Op::Lt: return "(%s < %s ? 1.f : 0.f)";
        case Op::Le: return "(%s <= %s ? 1.f : 0.f)";
        case Op::Eq: return "(%s == %s ? 1.f : 0.f)";
        case Op::Ne: return "(%s != %s ? 1.f : 0.f)";
        case Op::And: return "(%s != 0 && %s != 0 ? 1.f : 0.f)";
        case Op::Or: return "(%s != 0 || %s != 0 ? 1.f : 0.f)";
        default: return nullptr;
        }
    }();
    assert(bf != nullptr);
    Val a = in(0), b = in(1);
    return emit(std::max(a.lvl, b.lvl), false, strf(bf, a.e.c_str(), b.e.c_str()));
}

// Reductions in passes: a pass reads only results of earlier passes. Each
// pass is one lane loop per lane length (every reduction along the last
// axis sharing it), and one serial loop per reduction along another axis.
inline void RowGen::gen_reductions() {
    std::set<uint32_t> mine(g.reduces.begin(), g.reduces.end());
    std::map<uint32_t, int> pass;
    int npass = 0;
    if (caches.empty()) {
        for (uint32_t r : g.reduces) {
            std::vector<Dep> ds;
            L.deps(r, true, ds);
            int p = 0;
            for (const Dep& d : ds)
                if (!d.mem && mine.count(d.node)) p = std::max(p, pass[d.node] + 1);
            pass[r] = p, npass = std::max(npass, p + 1);
        }
    } else {
        // a pass writes its caches, then runs its reductions: a reduction reads
        // caches of its own pass, a cache only those of earlier passes
        std::set<uint32_t> both = mine;
        both.insert(caches.begin(), caches.end());
        std::set<uint32_t> cset(caches.begin(), caches.end());
        for (uint32_t x : both) {  // graph order: what x reads comes first
            std::vector<char> seen(L.gi.nodes.size(), 0);
            std::vector<uint32_t> reads;
            cone(x, true, seen, both, reads);
            int p = 0;
            for (uint32_t d : reads) p = std::max(p, pass[d] + (cset.count(d) && !cset.count(x) ? 0 : 1));
            pass[x] = p, npass = std::max(npass, p + 1);
        }
    }
    for (uint32_t r : g.reduces) kind[r] = lane_reduce(L.gi, L.N(r)) ? 0 : 1;
    for (int p = 0; p < npass; p++) {
        for (uint32_t c : caches)
            if (pass[c] == p) {
                std::map<long, std::vector<uint32_t>> by_len;
                for (uint32_t cc : caches)
                    if (pass[cc] == p) by_len[L.N(cc).shape.numel() / L.N(cc).shape.d[0]].push_back(cc);
                bool sync = false;
                for (auto& kv : by_len) {
                    long O = kv.first;
                    open(1);
                    trip[1] = O;
                    std::string decls;
                    for (uint32_t cc : kv.second) {
                        const Node& cn = L.N(cc);
                        bool sh = !dry && cshared.count(cc);
                        std::vector<Ix> xi;
                        decompose(ixv("e", 1), cn.shape, 1, O, xi);
                        xi[0] = ixv("r", 0);
                        Val v = val(cc, xi);
                        if ((O + T - 1) / T <= kCacheRegs) {
                            decls += strf("float cr%u[%ld];\n", cc, (O + T - 1) / T);
                            code[1].push_back(strf("cr%u[q] = %s;", cc, v.e.c_str()));
                        }
                        if (sh) {
                            shared += strf("__shared__ float c%u[%ld];\n", cc, (long)G * O);
                            code[1].push_back(strf("c%u[g * %ld + e] = %s;", cc, O, v.e.c_str()));
                            sync = true;
                        }
                    }
                    std::string body = close(1);
                    flush_row();
                    out += decls + lane_head(O) + body + (O % T ? "}\n}\n" : "}\n");
                }
                if (sync) out += "__syncthreads();\n", row_sync = true;
                for (uint32_t cc : caches)
                    if (pass[cc] == p) cready.insert(cc);
                break;
            }
        std::map<long, std::vector<uint32_t>> lanes;
        for (uint32_t r : g.reduces)
            if (pass[r] == p && kind[r] == 0) lanes[L.N(L.N(r).in[0]).shape.d[L.N(r).i[0]]].push_back(r);
        for (auto& lg : lanes) {
            long Ln = lg.first;
            std::string decl, post;
            struct Acc {
                uint32_t r;
                long o;
                Op op;
                bool idx;
                std::string a, j;
            };
            std::vector<Acc> accs;
            open(1);
            trip[1] = Ln;
            for (uint32_t r : lg.second) {
                const Node& n = L.N(r);
                Shape x = L.N(n.in[0]).shape;
                int ax = (int)n.i[0];
                long O = n.shape.numel() / n.shape.d[0];
                for (long o = 0; o < O; o++) {
                    std::string a = strf("a%u_%ld", r, o), j = strf("j%u_%ld", r, o);
                    std::vector<Ix> xi;
                    decompose(ixc(o), n.shape, 1, O, xi);
                    xi[0] = ixv("r", 0), xi[ax] = ixv("e", 1);
                    Val xv = val(n.in[0], xi);
                    if (n.op == Op::Sum) {
                        decl += strf("float %s = 0.f;\n", a.c_str());
                        code[1].push_back(strf("%s += %s;", a.c_str(), xv.e.c_str()));
                        accs.push_back({r, o, n.op, false, a, ""});
                        continue;
                    }
                    if (n.op == Op::ReduceMax && n.in[1] == NONE) {
                        decl += strf("float %s = __int_as_float(0xff800000);\n", a.c_str());
                        code[1].push_back(strf("%s = %s > %s ? %s : %s;", a.c_str(), xv.e.c_str(), a.c_str(), xv.e.c_str(), a.c_str()));
                        accs.push_back({r, o, n.op, false, a, ""});
                        continue;
                    }
                    std::string m = "1";
                    if (n.in[1] != NONE) m = val(n.in[1], bcast_idx(L.N(n.in[1]).shape, x, xi)).e + " != 0";
                    decl += strf("float %s = 0.f;\nint %s = AD_NONE;\n", a.c_str(), j.c_str());
                    code[1].push_back(strf("if ((%s) && (%s == AD_NONE || %s > %s)) %s = %s, %s = e;", m.c_str(), j.c_str(),
                                           xv.e.c_str(), a.c_str(), a.c_str(), xv.e.c_str(), j.c_str()));
                    accs.push_back({r, o, n.op, true, a, j});
                }
            }
            if (T <= 32 || accs.size() == 1) {
                const char* sp = T > 32 ? "scr" : "nullptr";
                const char* jp = T > 32 ? "scrj" : "nullptr";
                for (const Acc& ac : accs) {
                    if (T > 32) scr_n = std::max(scr_n, 1);
                    if (!ac.idx) {
                        post += strf("const float r%u_%ld = %s<%d>(%s, %s);\n", ac.r, ac.o,
                                     ac.op == Op::Sum ? "ad_gsum" : "ad_gmaxv", T, ac.a.c_str(), sp);
                    } else {
                        if (T > 32) scrj_n = std::max(scrj_n, 1);
                        post += strf("ad_gmax<%d>(%s, %s, %s, %s);\n", T, ac.a.c_str(), ac.j.c_str(), sp, jp);
                        post += ac.op == Op::ReduceMax
                                    ? strf("const float r%u_%ld = %s == AD_NONE ? 0.f : %s;\n", ac.r, ac.o, ac.j.c_str(), ac.a.c_str())
                                    : strf("const int r%u_%ld = %s == AD_NONE ? -1 : %s;\n", ac.r, ac.o, ac.j.c_str(), ac.j.c_str());
                    }
                }
            } else {
                // batch all inter-warp exchanges of this lane group behind one barrier pair
                int jc = 0;
                for (const Acc& ac : accs) {
                    if (ac.op == Op::Sum) {
                        post += strf("#pragma unroll\nfor (int o = 16; o > 0; o >>= 1) %s += AD_SHFL_XOR(%s, o);\n",
                                     ac.a.c_str(), ac.a.c_str());
                    } else if (!ac.idx) {
                        post += strf("#pragma unroll\nfor (int o = 16; o > 0; o >>= 1) { float ov = AD_SHFL_XOR(%s, o); %s = ov > %s ? ov : %s; }\n",
                                     ac.a.c_str(), ac.a.c_str(), ac.a.c_str(), ac.a.c_str());
                    } else {
                        post += strf("#pragma unroll\nfor (int o = 16; o > 0; o >>= 1) { float ov = AD_SHFL_XOR(%s, o); int oj = AD_SHFL_XOR(%s, o); if (ov > %s || (ov == %s && oj < %s)) %s = ov, %s = oj; }\n",
                                     ac.a.c_str(), ac.j.c_str(), ac.a.c_str(), ac.a.c_str(), ac.j.c_str(), ac.a.c_str(), ac.j.c_str());
                        jc++;
                    }
                }
                scr_n = std::max(scr_n, (int)accs.size());
                scrj_n = std::max(scrj_n, jc);
                post += "__syncthreads();\nif ((threadIdx.x & 31) == 0) {\nconst int wid = threadIdx.x >> 5;\n";
                int ji = 0;
                for (size_t idx = 0; idx < accs.size(); idx++) {
                    post += strf("scr[%zu * 8 + wid] = %s;\n", idx, accs[idx].a.c_str());
                    if (accs[idx].idx) post += strf("scrj[%d * 8 + wid] = %s;\n", ji++, accs[idx].j.c_str());
                }
                post += strf("}\n__syncthreads();\n{\nconst int w0 = (threadIdx.x / %d) * %d;\n", T, T / 32);
                ji = 0;
                for (size_t idx = 0; idx < accs.size(); idx++) {
                    const Acc& ac = accs[idx];
                    if (ac.op == Op::Sum) {
                        post += strf("%s = scr[%zu * 8 + w0];\n#pragma unroll\nfor (int k = 1; k < %d; k++) %s += scr[%zu * 8 + w0 + k];\n",
                                     ac.a.c_str(), idx, T / 32, ac.a.c_str(), idx);
                    } else if (!ac.idx) {
                        post += strf("%s = scr[%zu * 8 + w0];\n#pragma unroll\nfor (int k = 1; k < %d; k++) { float ov = scr[%zu * 8 + w0 + k]; %s = ov > %s ? ov : %s; }\n",
                                     ac.a.c_str(), idx, T / 32, idx, ac.a.c_str(), ac.a.c_str(), ac.a.c_str());
                    } else {
                        post += strf("%s = scr[%zu * 8 + w0]; %s = scrj[%d * 8 + w0];\n#pragma unroll\nfor (int k = 1; k < %d; k++) { float ov = scr[%zu * 8 + w0 + k]; int oj = scrj[%d * 8 + w0 + k]; if (ov > %s || (ov == %s && oj < %s)) %s = ov, %s = oj; }\n",
                                     ac.a.c_str(), idx, ac.j.c_str(), ji, T / 32, idx, ji, ac.a.c_str(), ac.a.c_str(),
                                     ac.j.c_str(), ac.a.c_str(), ac.j.c_str());
                        ji++;
                    }
                }
                post += "}\n";
                for (const Acc& ac : accs) {
                    if (!ac.idx) post += strf("const float r%u_%ld = %s;\n", ac.r, ac.o, ac.a.c_str());
                    else post += ac.op == Op::ReduceMax
                                     ? strf("const float r%u_%ld = %s == AD_NONE ? 0.f : %s;\n", ac.r, ac.o, ac.j.c_str(), ac.a.c_str())
                                     : strf("const int r%u_%ld = %s == AD_NONE ? -1 : %s;\n", ac.r, ac.o, ac.j.c_str(), ac.j.c_str());
                }
            }
            std::string body = close(1);
            flush_row();
            out += decl + lane_head(Ln) + body + (Ln % T ? "}\n}\n" : "}\n") + post;
            if (dry) work += 16;  // the cross-lane combine
        }
        using SerKey = std::tuple<int, int, int, int, int, long>;
        std::map<SerKey, std::vector<uint32_t>> sers;
        for (uint32_t r : g.reduces) {
            if (pass[r] != p || kind[r] != 1) continue;
            const Node& n = L.N(r);
            int ax = (int)n.i[0];
            Shape sh = n.shape;
            sers[{sh.rank, sh.d[1], sh.d[2], sh.d[3], ax, L.N(n.in[0]).shape.d[ax]}].push_back(r);
        }
        for (auto& sg : sers) {
            const Node& n0 = L.N(sg.second[0]);
            int ax = (int)n0.i[0];
            long O = n0.shape.numel() / n0.shape.d[0], Lr = L.N(n0.in[0]).shape.d[ax];
            for (uint32_t r : sg.second)
                shared += strf("__shared__ %s s%u[%ld];\n", L.N(r).dt == DType::I32 ? "int" : "float", r, (long)G * O);
            open(1);
            trip[1] = O, trip[2] = O * Lr;
            std::vector<Ix> xi;
            decompose(ixv("e", 1), n0.shape, 1, O, xi);
            xi[0] = ixv("r", 0);
            xi[ax] = ixv("j", 2);
            std::string sdecl, sstore;
            open(2);
            for (uint32_t r : sg.second) {
                const Node& n = L.N(r);
                Shape x = L.N(n.in[0]).shape;
                Val xv = val(n.in[0], xi);
                std::string a = strf("a%u", r), j = strf("j%u", r);
                if (n.op == Op::Sum) {
                    sdecl += strf("float %s = 0.f;\n", a.c_str());
                    code[2].push_back(strf("%s += %s;", a.c_str(), xv.e.c_str()));
                    sstore += strf("s%u[g * %ld + e] = %s;\n", r, O, a.c_str());
                } else if (n.op == Op::ReduceMax && n.in[1] == NONE) {
                    sdecl += strf("float %s = __int_as_float(0xff800000);\n", a.c_str());
                    code[2].push_back(strf("%s = %s > %s ? %s : %s;", a.c_str(), xv.e.c_str(), a.c_str(), xv.e.c_str(), a.c_str()));
                    sstore += strf("s%u[g * %ld + e] = %s;\n", r, O, a.c_str());
                } else {
                    std::string m = "1";
                    if (n.in[1] != NONE) m = val(n.in[1], bcast_idx(L.N(n.in[1]).shape, x, xi)).e + " != 0";
                    sdecl += strf("float %s = 0.f;\nint %s = AD_NONE;\n", a.c_str(), j.c_str());
                    code[2].push_back(strf("if ((%s) && (%s == AD_NONE || %s > %s)) %s = %s, %s = j;", m.c_str(), j.c_str(),
                                           xv.e.c_str(), a.c_str(), a.c_str(), xv.e.c_str(), j.c_str()));
                    std::string res = n.op == Op::ReduceMax ? strf("(%s == AD_NONE ? 0.f : %s)", j.c_str(), a.c_str())
                                                            : strf("(%s == AD_NONE ? -1 : %s)", j.c_str(), j.c_str());
                    sstore += strf("s%u[g * %ld + e] = %s;\n", r, O, res.c_str());
                }
            }
            std::string inner = close(2);
            std::string loop = sdecl + strf("%sfor (int j = 0; j < %ld; j++) {\n", Lr <= 32 ? "#pragma unroll\n" : "", Lr) +
                               inner + "}\n" + sstore;
            code[1].push_back(loop);
            std::string body = close(1);
            flush_row();
            out += lane_head(O) + body + (O % T ? "}\n}\n" : "}\n") + "__syncthreads();\n";
            row_sync = true;
        }
    }
}

inline void RowGen::gen_lane_items() {
    bool exact_rows = (g.R % g.rows_per_block == 0);
    bool guard_row = !exact_rows && T <= 32 && !row_sync && g.partials.empty();
    const char* cond = (exact_rows || guard_row) ? "" : "if (act) ";
    std::map<long, int> lens;
    for (const Store& s : g.stores) lens[L.N(s.node).shape.numel() / L.N(s.node).shape.d[0]];
    for (const PartialSet& ps : g.partials) lens[ps.cols];
    for (auto& ln : lens) {
        long n = ln.first;
        open(1);
        trip[1] = n;
        for (const Store& st : g.stores) {
            Shape s = L.N(st.node).shape;
            if (s.numel() / s.d[0] != n) continue;
            std::vector<Ix> xi;
            decompose(ixv("e", 1), s, 1, n, xi);
            xi[0] = ixv("r", 0);
            Val v = val(st.node, xi);
            DType dt = L.bufs[st.buf].dt;
            std::string row = "r";
            if (st.rows != NONE) {
                std::vector<Ix> ri(L.N(st.rows).shape.rank, ixc(0));
                ri[0] = ixv("r", 0);
                row = "(long)" + val(st.rows, ri).e;
            }
            std::string p = bufp(st.buf, true) + strf("[%s * %ld + e]", row.c_str(), n);
            if (st.acc) bufp(st.buf, false);
            std::string x = dt == DType::Act ? "f2act(" + v.e + ")" : dt == DType::I32 ? "(int)" + v.e : v.e;
            assert(!st.acc || dt == DType::F32);
            code[1].push_back(strf("%s%s %s %s;", cond, p.c_str(), st.acc ? "+=" : "=", x.c_str()));
        }
        for (size_t si = 0; si < g.partials.size(); si++) {
            const PartialSet& ps = g.partials[si];
            if (ps.cols != n) continue;
            std::string sum;
            for (uint32_t sr : ps.sums) {
                Shape x = L.N(L.N(sr).in[0]).shape;
                std::vector<Ix> xi;
                decompose(ixv("e", 1), x, 1, n, xi);
                xi[0] = ixv("r", 0);
                Val v = val(L.N(sr).in[0], xi);
                sum += (sum.empty() ? "" : " + ") + v.e;
            }
            code[1].push_back(strf("%sp%zu[q] += %s;", cond, si, sum.c_str()));
        }
        std::string body = close(1);
        flush_row();
        out += lane_head(n) + body + (n % T ? "}\n}\n" : "}\n");
    }
}

inline void RowGen::cone(uint32_t k, bool root, std::vector<char>& seen, std::set<uint32_t>& mine,
                         std::vector<uint32_t>& out) const {
    if (seen[k]) return;
    seen[k] = 1;
    const Node& n = L.N(k);
    if (n.op == Op::Const || n.op == Op::Iota) return;
    if (!root && mine.count(k)) {
        out.push_back(k);
        return;
    }
    bool is_red = n.op == Op::Sum || n.op == Op::ReduceMax || n.op == Op::ArgMax;
    if (is_red || is_launch_out(n.op) || n.op == Op::Input || n.op == Op::Param) {
        if (!root || !is_red) return;
    }
    for (int j = 0; j < 3; j++)
        if (n.in[j] != NONE) cone(n.in[j], false, seen, mine, out);
}
inline double RowGen::trial(const std::vector<uint32_t>& cs, std::map<uint32_t, double>* ev, std::set<uint32_t>* sh) const {
    RowGen d(L, g, name);
    d.dry = true, d.caches = cs;
    d.gen_reductions();
    d.gen_lane_items();
    for (uint32_t c : d.cshared) d.work += (L.N(c).shape.numel() / L.N(c).shape.d[0]) + 32;
    if (ev) *ev = std::move(d.evals);
    if (sh) *sh = std::move(d.cshared);
    return d.work;
}

inline Kernel RowGen::kernel() {
    if (!dry && !L.opt.unfused && g.R > 1 && caches.empty()) {
        long used = 0;
        for (uint32_t r : g.reduces)
            if (!lane_reduce(L.gi, L.N(r))) used += (long)G * (L.N(r).shape.numel() / L.N(r).shape.d[0]) * 4;
        if (!g.partials.empty() && G > 1) used += (long)G * g.part_cols * 4;
        long budget_total = std::max(0L, std::min(kCacheSmem, kBlockSmem - used));
        long regs = 0;
        for (const PartialSet& ps : g.partials) regs += (ps.cols + T - 1) / T;
        auto smem_of = [&](const std::set<uint32_t>& sh) {
            long b = 0;
            for (uint32_t c : sh) b += (long)G * (L.N(c).shape.numel() / L.N(c).shape.d[0]) * 4;
            return b;
        };
        std::map<uint32_t, double> ev;
        double base = trial({}, &ev);
        for (int round = 0; round < kMaxCaches; round++) {
            uint32_t best = NONE;
            double bw = base;
            std::map<uint32_t, double> bev;
            for (const auto& kv : ev) {
                uint32_t k = kv.first;
                const Node& kn = L.N(k);
                long O = kn.shape.numel() / kn.shape.d[0];
                bool is_red = kn.op == Op::Sum || kn.op == Op::ReduceMax || kn.op == Op::ArgMax;
                bool ok = kn.dt != DType::I32 && kn.op != Op::Const && kn.op != Op::Iota && !is_red &&
                          kn.op != Op::Detach && kn.op != Op::Expand && info(kn.op).kind != OpKind::Structural &&
                          kn.shape.d[0] == g.R && O > 1;
                long q = (O + T - 1) / T <= kCacheRegs ? (O + T - 1) / T : 0;
                if (kv.second < 2.0 * O || !ok || std::find(caches.begin(), caches.end(), k) != caches.end() ||
                    (!((O + T - 1) / T <= kCacheRegs) && (long)G * O * 4 > budget_total) ||
                    (!caches.empty() && regs + q > kCacheRegBudget))
                    continue;
                std::vector<uint32_t> cs = caches;
                cs.push_back(k);
                std::sort(cs.begin(), cs.end());
                std::map<uint32_t, double> e2;
                std::set<uint32_t> sh2;
                double w = trial(cs, &e2, &sh2);
                if (smem_of(sh2) > budget_total) continue;
                if (w < bw) bw = w, best = k, bev = std::move(e2);
            }
            if (best == NONE || bw > 0.97 * base) break;
            caches.push_back(best);
            std::sort(caches.begin(), caches.end());
            long O = L.N(best).shape.numel() / L.N(best).shape.d[0];
            regs += (O + T - 1) / T <= kCacheRegs ? (O + T - 1) / T : 0;
            base = bw, ev = std::move(bev);
        }
        if (!caches.empty()) trial(caches, nullptr, &cshared);
    }
    gen_reductions();
    gen_lane_items();
    flush_row();
    int RPB = g.rows_per_block;
    bool exact_rows = (g.R % RPB == 0);
    bool guard_row = !exact_rows && T <= 32 && !row_sync && g.partials.empty();
    std::string pre, post;
    for (size_t si = 0; si < g.partials.size(); si++)
        pre += strf("float p%zu[%ld] = {};\n", si, (g.partials[si].cols + T - 1) / T);
    if (!g.partials.empty() && G == 1) {
        std::string part = bufp(g.part_buf, true);
        for (size_t si = 0; si < g.partials.size(); si++) {
            const PartialSet& p = g.partials[si];
            post += lane_head(p.cols) + strf("%s[blockIdx.x * %ld + %ld + e] = p%zu[q];\n", part.c_str(),
                                             g.part_cols, p.col0, si) + (p.cols % T ? "}\n}\n" : "}\n");
        }
    } else if (!g.partials.empty()) {
        long TOT = g.part_cols;
        std::string part = bufp(g.part_buf, true);
        if (T == 1 && TOT <= 8) {
            if (g.block > 32) scr_n = std::max(scr_n, 1);
            const char* sp = g.block > 32 ? "scr" : "nullptr";
            for (size_t si = 0; si < g.partials.size(); si++) {
                for (long c = 0; c < g.partials[si].cols; c++) {
                    post += strf("{\nconst float pv = ad_gsum<%d>(p%zu[%ld], %s);\n"
                                 "if (threadIdx.x == 0) %s[blockIdx.x * %ld + %ld] = pv;\n}\n",
                                 g.block, si, c, sp, part.c_str(), TOT, g.partials[si].col0 + c);
                }
            }
        } else {
            assert((long)G * TOT * 4 <= kPartialSmem);
            post += strf("__shared__ float ps[%ld];\n", (long)G * TOT);
            for (size_t si = 0; si < g.partials.size(); si++) {
                const PartialSet& p = g.partials[si];
                post += lane_head(p.cols) + strf("ps[g * %ld + %ld + e] = p%zu[q];\n", TOT, p.col0, si) +
                        (p.cols % T ? "}\n}\n" : "}\n");
            }
            post += strf("__syncthreads();\nfor (int c = threadIdx.x; c < %ld; c += %d) {\nfloat s = 0.f;\n", TOT, g.block);
            post += strf("for (int k = 0; k < %d; k++) s += ps[k * %ld + c];\n%s[blockIdx.x * %ld + c] = s;\n}\n", G, TOT,
                         part.c_str(), TOT);
        }
    }
    if (scr_n) shared += strf("__shared__ float scr[%d];\n", scr_n * 8);
    if (scrj_n) shared += strf("__shared__ int scrj[%d];\n", scrj_n * 8);
    std::string body = strf("constexpr int R = %d;\nconst int t = threadIdx.x %% %d, g = threadIdx.x / %d;\n(void)t;\n", g.R, T, T);
    body += shared + pre;
    body += strf("for (int it = 0; it < %d; it++) {\n", RPB / G);
    if (exact_rows) {
        body += strf("const int r = blockIdx.x * %d + it * %d + g;\n(void)r;\n", RPB, G);
        body += out + (row_sync ? "__syncthreads();\n" : "") + "}\n" + post;
    } else if (guard_row) {
        body += strf("const int r0 = blockIdx.x * %d + it * %d + g;\nif (r0 < R) {\nconst int r = r0;\n(void)r;\n", RPB, G);
        body += out + "}\n}\n" + post;
    } else {
        body += strf("const int r0 = blockIdx.x * %d + it * %d + g;\n", RPB, G);
        body += "const bool act = r0 < R;\nconst int r = act ? r0 : R - 1;\n(void)act;\n(void)r;\n";
        body += out + (row_sync ? "__syncthreads();\n" : "") + "}\n" + post;
    }

    Kernel k;
    k.name = name, k.body = body;
    for (auto& a : args) {
        k.args.push_back(a.first), k.written.push_back(a.second.second);
        if (a.second.first) k.use.reads.push_back(a.first);
        if (a.second.second) k.use.writes.push_back(a.first);
    }
    k.grid = g.blocks, k.block = g.block;
    k.log = g.part == LOG;
    return k;
}

inline Kernel fold_kernel(Lowering& L, const Region& g, const std::string& name) {
    Kernel k;
    k.name = name;
    long TOT = g.part_cols;
    std::vector<int> dst;
    for (const PartialSet& ps : g.partials)
        if (std::find(dst.begin(), dst.end(), ps.buf) == dst.end()) dst.push_back(ps.buf);
    std::sort(dst.begin(), dst.end());
    k.args.push_back(g.part_buf), k.written.push_back(0), k.use.reads.push_back(g.part_buf);
    for (int d : dst) {
        k.args.push_back(d), k.written.push_back(1), k.use.writes.push_back(d);
        assert(L.bufs[d].dt == DType::F32);
    }
    std::string body;
    if (TOT <= 8) {
        int cpow = 1;
        while (cpow < TOT) cpow *= 2;
        int S = kBlock / cpow;
        body += strf("__shared__ float fscr[8];\nconst int c = threadIdx.x / %d, b0 = threadIdx.x %% %d;\n"
                     "float a = 0.f;\nif (c < %ld)\nfor (int b = b0; b < %d; b += %d) a += b%d[b * %ld + c];\n"
                     "const float v = ad_gsum<%d>(a, fscr);\nif (b0 == 0 && c < %ld) {\n",
                     S, S, TOT, g.blocks, S, g.part_buf, TOT, S, TOT);
        k.grid = 1;
    } else {
        int CW = 32;
        while (CW > 1 && (TOT + CW - 1) / CW < 2L * std::max(L.opt.cus, 1) && kBlock / CW < g.blocks) CW /= 2;
        int RL = kBlock / CW;
        body += strf("__shared__ float s[%d][%d];\nconst int tx = threadIdx.x %% %d, ty = threadIdx.x / %d;\n"
                     "const long c = (long)blockIdx.x * %d + tx;\n"
                     "float a = 0.f;\nif (c < %ld)\nfor (int b = ty; b < %d; b += %d) a += b%d[b * %ld + c];\n"
                     "s[ty][tx] = a;\n__syncthreads();\n"
                     "#pragma unroll\nfor (int h = %d; h > 0; h >>= 1) {\nif (ty < h) s[ty][tx] += s[ty + h][tx];\n__syncthreads();\n}\n"
                     "if (ty == 0 && c < %ld) {\nconst float v = s[0][tx];\n",
                     RL, CW + 1, CW, CW, CW, TOT, g.blocks, RL, g.part_buf, TOT, RL / 2, TOT);
        k.grid = (int)((TOT + CW - 1) / CW);
    }
    for (const PartialSet& ps : g.partials) {
        body += strf("if (c >= %ld && c < %ld) b%d[c - %ld] %s v;\n", ps.col0, ps.col0 + ps.cols, ps.buf, ps.col0, ps.acc ? "+=" : "=");
        if (ps.acc) k.use.reads.push_back(ps.buf);
    }
    k.body = body + "}\n";
    k.log = g.part == LOG;
    return k;
}

inline Kernel gemm_kernel(Lowering& L, const Region& g, const std::string& name) {
    const Node& n = L.N(g.node);
    Kernel k;
    k.name = name;
    int p0 = L.act_operand(n.in[0]), p1 = L.act_operand(n.in[1]), out = L.dest[g.node];
    Shape a = L.N(n.in[0]).shape, b = L.N(n.in[1]).shape;
    switch (n.op) {
    case Op::Linear: k.gemm = n.dt == DType::Act ? GEMM_OP_FWD16 : GEMM_OP_FWD, k.gin = b.d[1], k.gout = b.d[0]; break;
    case Op::GemmDx: k.gemm = GEMM_OP_DX, k.gin = b.d[1], k.gout = b.d[0]; break;
    default: k.gemm = GEMM_OP_DW, k.gin = b[-1], k.gout = a[-1]; break;
    }
    k.gB = (int)(a.numel() / a[-1]);
    k.beta = g.acc ? 1.0f : 0.0f;
    assert(!g.acc || L.bufs[out].dt == DType::F32);
    assert(k.gemm != GEMM_OP_FWD || L.bufs[out].dt == DType::F32);
    k.args = {p0, p1, out}, k.written = {0, 0, 1};
    k.use.reads = {p0, p1}, k.use.writes = {out};
    if (g.acc) k.use.reads.push_back(out);
    if (n.op == Op::Linear) {
        int bias = L.mem_buf(n.in[2]);
        k.args.push_back(bias), k.written.push_back(0), k.use.reads.push_back(bias);
    }
    k.log = g.part == LOG;
    const char* kinds[] = {"fwd", "dx", "dw", "fwd16"};
    k.about = strf("%sgemm %s stage %d %%%u B %d in %d out %d b%d %s b%d -> b%d%s", g.part == LOG ? "log " : "", kinds[k.gemm],
                   g.stage, g.node, k.gB, k.gin, k.gout, p0, n.op == Op::Linear ? "x" : "*", p1, out, g.acc ? " (+=)" : "");
    return k;
}

inline Kernel scan_kernel(Lowering& L, const Region& g, const std::string& name) {
    const Node& n = L.N(g.node);
    const Graph::SeqLayout& q = L.gi.seq;
    using K = Graph::SeqLayout;
    if (n.op != Op::Scan && q.kind != K::Sequences) fail(n.site, "%s: gradients flow through the Sequences layout only", info(n.op).name);
    assert(q.kind != K::Step);
    if (L.N(q.env.id_).dt != DType::I32 || L.N(q.done.id_).dt != DType::F32 || L.N(q.trunc.id_).dt != DType::F32)
        fail(n.site, "scan: env must be i32, done and trunc f32");
    long W = n.shape.numel() / n.shape.d[0], E = q.E, T = q.T;
    Kernel k;
    k.name = name;
    auto ld = [&](uint32_t node, const std::string& i) {
        int b = add_karg(k, L.mem_buf(node), false);
        return L.bufs[b].dt == DType::Act ? strf("act2f(b%d[%s])", b, i.c_str()) : strf("b%d[%s]", b, i.c_str());
    };
    int out = add_karg(k, L.dest[g.node], true);
    assert(L.bufs[out].dt == DType::F32);
    if (g.acc) k.use.reads.push_back(out);
    std::string st = strf("b%d[i] %s", out, g.acc ? "+=" : "=");
    int env = add_karg(k, L.mem_buf(q.env.id_), false), dn = add_karg(k, L.mem_buf(q.done.id_), false),
        tr = add_karg(k, L.mem_buf(q.trunc.id_), false);
    auto ended = [&](const std::string& row) { return strf("(b%d[%s] != 0.f || b%d[%s] != 0.f)", dn, row.c_str(), tr, row.c_str()); };
    std::string b;
    // C chunks compose affine maps x -> A x + B across slots; critical path is O(T/C + C).
    long C = 1;
    while (C < 16 && T / (2 * C) >= 8 && (E * W * C + kBlock - 1) / kBlock < 2L * std::max(L.opt.cus, 1)) C *= 2;
    std::string row = strf("const long row = (long)t * %ld + j, i = row * %ld + c;\n", E, W);
    if (C == 1) {
        b += strf("const long x = (long)blockIdx.x * %d + threadIdx.x;\nif (x >= %ld) return;\n"
                  "const int j = (int)(x / %ld);\nconst long c = x %% %ld;\n",
                  kBlock, E * W, W, W);
        if (n.op == Op::Scan) {
            int h0 = add_karg(k, L.mem_buf(n.in[2]), q.kind != K::Sequences);
            std::string a = ld(n.in[0], "i"), bb = ld(n.in[1], "i");
            auto cut = [&](const char* zero) { return "if (t > 0 && " + ended(strf("row - %ld", E)) + ") " + zero; };
            b += strf("const long hs = (long)b%d[j] * %ld + c;\nfloat h = b%d[hs];\n"
                      "#pragma unroll 8\nfor (int t = 0; t < %ld; t++) {\n",
                      env, W, h0, T) +
                 row + cut("h = 0.f;\n") + "h = " + a + " * h + " + bb + ";\n" + st + " h;\n}\n";
            if (q.kind == K::Slots)
                b += strf("b%d[hs] = %s ? 0.f : h;\n", h0, ended(strf("%ld + j", (T - 1) * E)).c_str());
        } else {
            std::string m = strf("const float m = t + 1 < %ld && !%s ? %s : 0.f;\n", T, ended("row").c_str(),
                                 ld(n.in[0], strf("i + %ld", E * W)).c_str());
            std::string dy = ld(n.in[1], "i");
            b += strf("float lam = 0.f;\n#pragma unroll 8\nfor (int t = %ld; t >= 0; t--) {\n", T - 1) + row + m +
                 "lam = " + dy + " + m * lam;\n" + st + " lam;\n}\n";
        }
        k.grid = (int)((E * W + kBlock - 1) / kBlock);
    } else {
        long P = kBlock / C, Lc = (T + C - 1) / C;  // elements per block, slots per chunk
        b += strf("const int e = threadIdx.x %% %ld, k = threadIdx.x / %ld;\nconst long x = (long)blockIdx.x * %ld + e;\n"
                  "const bool on = x < %ld;\nconst int j = on ? (int)(x / %ld) : 0;\nconst long c = x %% %ld;\n"
                  "const int t0 = k * %ld, t1 = min(%ld, t0 + %ld);\n__shared__ float sA[%ld][%ld], sB[%ld][%ld];\n",
                  P, P, P, E * W, W, W, Lc, T, Lc, C, P, C, P);
        if (n.op == Op::Scan) {
            int h0 = add_karg(k, L.mem_buf(n.in[2]), q.kind != K::Sequences);
            std::string a = ld(n.in[0], "i"), bb = ld(n.in[1], "i");
            auto cut = [&](const char* zero) { return "if (t > 0 && " + ended(strf("row - %ld", E)) + ") " + zero; };
            b += strf("float A = 1.f, B = 0.f;\nif (on && k < %ld)\n#pragma unroll 8\nfor (int t = t0; t < t1; t++) {\n", C - 1) +
                 row + cut("A = 0.f, B = 0.f;\n") + "const float av = " + a + ";\nA *= av, B = av * B + " + bb + ";\n}\n";
            b += "sA[k][e] = A, sB[k][e] = B;\n__syncthreads();\n";
            b += strf("const long hs = on ? (long)b%d[j] * %ld + c : 0;\nfloat h = on ? b%d[hs] : 0.f;\n", env, W, h0);
            b += "for (int p = 0; p < k; p++) h = sA[p][e] * h + sB[p][e];\nif (on) {\n";
            b += "#pragma unroll 8\nfor (int t = t0; t < t1; t++) {\n" + row + cut("h = 0.f;\n") + "h = " + a + " * h + " +
                 bb + ";\n" + st + " h;\n}\n";
            if (q.kind == K::Slots)
                b += strf("if (k == %ld) b%d[hs] = %s ? 0.f : h;\n", C - 1, h0, ended(strf("%ld + j", (T - 1) * E)).c_str());
            b += "}\n";
        } else {
            std::string m = strf("const float m = t + 1 < %ld && !%s ? %s : 0.f;\n", T, ended("row").c_str(),
                                 ld(n.in[0], strf("i + %ld", E * W)).c_str());
            std::string dy = ld(n.in[1], "i");
            b += "float A = 1.f, B = 0.f;\nif (on && k > 0)\n#pragma unroll 8\nfor (int t = t1 - 1; t >= t0; t--) {\n" + row + m +
                 "A *= m, B = m * B + " + dy + ";\n}\n";
            b += strf("sA[k][e] = A, sB[k][e] = B;\n__syncthreads();\nfloat lam = 0.f;\n"
                      "for (int p = %ld; p > k; p--) lam = sA[p][e] * lam + sB[p][e];\n", C - 1);
            b += "if (on)\n#pragma unroll 8\nfor (int t = t1 - 1; t >= t0; t--) {\n" + row + m + "lam = " + dy +
                 " + m * lam;\n" + st + " lam;\n}\n";
        }
        k.grid = (int)((E * W + P - 1) / P);
    }
    k.body = b;
    k.log = g.part == LOG;
    k.about = strf("%s%s stage %d %%%u T %ld E %ld width %ld blocks %d -> b%d%s", g.part == LOG ? "log " : "", info(n.op).name,
                   g.stage, g.node, T, E, W, k.grid, out, g.acc ? " (+=)" : "");
    return k;
}

inline Kernel bmm_kernel(Lowering& L, const Region& g, const std::string& name) {
    static_assert(kBlock == 256, "bmm_kernel: a 16 x 16 thread tile");
    const Node& n = L.N(g.node);
    bool ta = n.i[0] & 1, tb = n.i[0] & 2;
    int ad[kMaxRank], bd[kMaxRank], od[kMaxRank];
    pad4(L.N(n.in[0]).shape, ad), pad4(L.N(n.in[1]).shape, bd), pad4(n.shape, od);
    long M = od[2], N = od[3], K = ta ? ad[2] : ad[3];
    Kernel k;
    k.name = name;
    int a = add_karg(k, L.act_operand(n.in[0]), false), b = add_karg(k, L.act_operand(n.in[1]), false);
    int out = add_karg(k, L.dest[g.node], true);
    assert(L.bufs[out].dt == DType::F32);
    if (g.acc) k.use.reads.push_back(out);
    int BT = (M <= 16 && N <= 16) ? 16 : (M <= 32 && N <= 32) ? 32 : 64;
    int R = BT / 16;  // 1x1, 2x2, or 4x4 output elements per thread
    long TM = (M + BT - 1) / BT, TN = (N + BT - 1) / BT;
    std::string s;
    s += strf("const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;\nlong bid = blockIdx.x;\n"
              "const long tn = bid %% %ld; bid /= %ld;\nconst long tm = bid %% %ld; bid /= %ld;\n"
              "const long z1 = bid %% %d, z0 = bid / %d;\n",
              TN, TN, TM, TM, od[1], od[1]);
    s += "const long ao = " + bmm_batch_off(ad) + ", bo = " + bmm_batch_off(bd) +
         strf(", co = (z0 * %d + z1) * %ld;\n", od[1], M * N);
    s += strf("__shared__ float sa[16][%d], sb[16][%d];\nconst long m0 = tm * %d, n0 = tn * %d;\n"
              "float acc[%d][%d] = {};\nfor (long k0 = 0; k0 < %ld; k0 += 16) {\n",
              BT + 1, BT + 1, BT, BT, R, R, K);
    // Coalesced tile loads for all four (ta, tb) transpose combinations:
    // sa[kk][mm] = op(A)[m0 + mm][k0 + kk], sb[kk][nn] = op(B)[k0 + kk][n0 + nn].
    if (!ta) {
        s += strf("#pragma unroll\nfor (int u = 0; u < %d; u++) {\n"
                  "const int i = tid + u * 256, mm = i >> 4, kk = i & 15;\n"
                  "const long gm = m0 + mm, gk = k0 + kk;\n"
                  "sa[kk][mm] = gm < %ld && gk < %ld ? act2f(b%d[ao + gm * %d + gk]) : 0.f;\n}\n",
                  R, M, K, a, ad[3]);
    } else {
        s += strf("#pragma unroll\nfor (int u = 0; u < %d; u++) {\n"
                  "const int i = tid + u * 256, kk = i / %d, mm = i %% %d;\n"
                  "const long gm = m0 + mm, gk = k0 + kk;\n"
                  "sa[kk][mm] = gm < %ld && gk < %ld ? act2f(b%d[ao + gk * %d + gm]) : 0.f;\n}\n",
                  R, BT, BT, M, K, a, ad[3]);
    }
    if (!tb) {
        s += strf("#pragma unroll\nfor (int u = 0; u < %d; u++) {\n"
                  "const int i = tid + u * 256, kk = i / %d, nn = i %% %d;\n"
                  "const long gn = n0 + nn, gk = k0 + kk;\n"
                  "sb[kk][nn] = gk < %ld && gn < %ld ? act2f(b%d[bo + gk * %d + gn]) : 0.f;\n}\n",
                  R, BT, BT, K, N, b, bd[3]);
    } else {
        s += strf("#pragma unroll\nfor (int u = 0; u < %d; u++) {\n"
                  "const int i = tid + u * 256, nn = i >> 4, kk = i & 15;\n"
                  "const long gn = n0 + nn, gk = k0 + kk;\n"
                  "sb[kk][nn] = gk < %ld && gn < %ld ? act2f(b%d[bo + gn * %d + gk]) : 0.f;\n}\n",
                  R, K, N, b, bd[3]);
    }
    s += strf("__syncthreads();\n#pragma unroll\nfor (int kk = 0; kk < 16; kk++) {\n"
              "float av[%d], bv[%d];\n"
              "#pragma unroll\nfor (int i = 0; i < %d; i++) av[i] = sa[kk][ty + i * 16];\n"
              "#pragma unroll\nfor (int j = 0; j < %d; j++) bv[j] = sb[kk][tx + j * 16];\n"
              "#pragma unroll\nfor (int i = 0; i < %d; i++)\n#pragma unroll\nfor (int j = 0; j < %d; j++) acc[i][j] += av[i] * bv[j];\n"
              "}\n__syncthreads();\n}\n",
              R, R, R, R, R, R);
    s += strf("#pragma unroll\nfor (int i = 0; i < %d; i++) {\nconst long gm = m0 + ty + i * 16;\nif (gm < %ld) {\n"
              "#pragma unroll\nfor (int j = 0; j < %d; j++) {\nconst long gn = n0 + tx + j * 16;\n"
              "if (gn < %ld) b%d[co + gm * %ld + gn] %s acc[i][j];\n}\n}\n}\n",
              R, M, R, N, out, N, g.acc ? "+=" : "=");
    k.body = s;
    k.grid = (int)((long)od[0] * od[1] * TM * TN);
    k.log = g.part == LOG;
    k.about = strf("%sbmm%s%s stage %d %%%u [%d,%d] %ldx%ldx%ld blocks %d -> b%d%s", g.part == LOG ? "log " : "", ta ? " ta" : "",
                   tb ? " tb" : "", g.stage, g.node, od[0], od[1], M, N, K, k.grid, out, g.acc ? " (+=)" : "");
    return k;
}

// bmm on gfx11 wave32 WMMA (A: lane l holds row l%16, B: column l%16).
inline Kernel bmm_wmma_kernel(Lowering& L, const Region& g, const std::string& name) {
    static_assert(kBlock == 256, "bmm_wmma_kernel: 8 wave32 tiles per block");
    const Node& n = L.N(g.node);
    bool ta = n.i[0] & 1, tb = n.i[0] & 2;
    int ad[kMaxRank], bd[kMaxRank], od[kMaxRank];
    pad4(L.N(n.in[0]).shape, ad), pad4(L.N(n.in[1]).shape, bd), pad4(n.shape, od);
    long M = od[2], N = od[3], K = ta ? ad[2] : ad[3];
    Kernel k;
    k.name = name;
    int a = add_karg(k, L.act_operand(n.in[0]), false), b = add_karg(k, L.act_operand(n.in[1]), false);
    int out = add_karg(k, L.dest[g.node], true);
    assert(L.bufs[out].dt == DType::F32);
    if (g.acc) k.use.reads.push_back(out);
    long TM = (M + 15) / 16, TN = (N + 15) / 16, tiles = (long)od[0] * od[1] * TM * TN;
    std::string s;
    s += "typedef __attribute__((ext_vector_type(16))) __bf16 bf16x16;\n"
         "typedef __attribute__((ext_vector_type(16))) unsigned short u16x16;\n"
         "typedef __attribute__((ext_vector_type(8))) float f32x8;\n";
    s += strf("const int lane = threadIdx.x & 31, r = lane & 15;\nlong t = (long)blockIdx.x * 8 + (threadIdx.x >> 5);\n"
              "if (t >= %ld) return;\n"
              "const long tn = t %% %ld; t /= %ld;\nconst long tm = t %% %ld; t /= %ld;\n"
              "const long z1 = t %% %d, z0 = t / %d;\n",
              tiles, TN, TN, TM, TM, od[1], od[1]);
    s += "const long ao = " + bmm_batch_off(ad) + ", bo = " + bmm_batch_off(bd) +
         strf(", co = (z0 * %d + z1) * %ld;\n", od[1], M * N);
    s += strf("const long gm = tm * 16 + r, gn = tn * 16 + r;\nf32x8 acc = {};\nfor (long k0 = 0; k0 < %ld; k0 += 16) {\n"
              "u16x16 av, bv;\n#pragma unroll\nfor (int j = 0; j < 16; j++) {\nconst long gk = k0 + j;\n"
              "av[j] = gm < %ld && gk < %ld ? b%d[ao + %s] : (act_t)0;\n"
              "bv[j] = gn < %ld && gk < %ld ? b%d[bo + %s] : (act_t)0;\n}\n"
              "acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(bf16x16, av), "
              "__builtin_bit_cast(bf16x16, bv), acc);\n}\n",
              K, M, K, a, (ta ? strf("gk * %d + gm", ad[3]) : strf("gm * %d + gk", ad[3])).c_str(), N, K, b,
              (tb ? strf("gn * %d + gk", bd[3]) : strf("gk * %d + gn", bd[3])).c_str());
    s += strf("#pragma unroll\nfor (int i = 0; i < 8; i++) {\nconst long om = tm * 16 + 2 * i + (lane >> 4);\n"
              "if (om < %ld && gn < %ld) b%d[co + om * %ld + gn] %s acc[i];\n}\n",
              M, N, out, N, g.acc ? "+=" : "=");
    k.body = s;
    k.grid = (int)((tiles + 7) / 8);
    k.log = g.part == LOG;
    k.about = strf("%sbmm wmma%s%s stage %d %%%u [%d,%d] %ldx%ldx%ld blocks %d -> b%d%s", g.part == LOG ? "log " : "",
                   ta ? " ta" : "", tb ? " tb" : "", g.stage, g.node, od[0], od[1], M, N, K, k.grid, out, g.acc ? " (+=)" : "");
    return k;
}

inline Kernel segment_kernel(Lowering& L, const Region& g, const std::string& name) {
    static_assert(kBlock == 256, "segment_kernel: 256-row id tiles");
    const Node& n = L.N(g.node);
    long N = n.shape.d[0], W = n.shape.d[1], R = L.N(n.in[1]).shape.numel();
    Kernel k;
    k.name = name;
    int dy = add_karg(k, L.mem_buf(n.in[0]), false), ids = add_karg(k, L.mem_buf(n.in[1]), false);
    if (L.bufs[ids].dt != DType::I32) fail(n.site, "embed_grad: ids must be i32");
    int out = add_karg(k, L.dest[g.node], true);
    assert(L.bufs[out].dt == DType::F32);
    if (g.acc) k.use.reads.push_back(out);
    long CW = (W + kBlock - 1) / kBlock;  // columns per thread
    std::string ld = L.bufs[dy].dt == DType::Act ? strf("act2f(b%d[rr * %ld + c])", dy, W) : strf("b%d[rr * %ld + c]", dy, W);
    std::string s;
    s += strf("const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\nconst long id = blockIdx.x;\n"
              "__shared__ int rows[%d], wsum[8];\nfloat acc[%ld];\n"
              "#pragma unroll\nfor (int j = 0; j < %ld; j++) acc[j] = 0.f;\n",
              kBlock, CW, CW);
    s += strf("for (long t0 = 0; t0 < %ld; t0 += %d) {\n", R, kBlock);
    s += strf("const long r = t0 + tid;\nconst int hit = r < %ld && (long)b%d[r] == id;\nint p = hit;\n"
              "#pragma unroll\nfor (int o = 1; o < 32; o <<= 1) { int u = AD_SHFL_UP(p, o); if (lane >= o) p += u; }\n"
              "if (lane == 31) wsum[warp] = p;\n__syncthreads();\n"
              "int woff = 0, cnt = 0;\n#pragma unroll\nfor (int w = 0; w < 8; w++) { if (w < warp) woff += wsum[w]; cnt += wsum[w]; }\n"
              "if (cnt == 0) { __syncthreads(); continue; }\n"
              "if (hit) rows[woff + p - 1] = (int)r;\n__syncthreads();\n",
              R, ids);
    s += strf("for (int q = 0; q < cnt; q++) {\nconst long rr = rows[q];\n#pragma unroll\nfor (int j = 0; j < %ld; j++) {\n"
              "const long c = tid + j * %d;\nif (c < %ld) acc[j] += %s;\n}\n}\n__syncthreads();\n}\n",
              CW, kBlock, W, ld.c_str());
    s += strf("#pragma unroll\nfor (int j = 0; j < %ld; j++) {\nconst long c = tid + j * %d;\nif (c < %ld) b%d[id * %ld + c] %s acc[j];\n}\n", CW, kBlock,
              W, out, W, g.acc ? "+=" : "=");
    k.body = s;
    k.grid = (int)N;
    k.log = g.part == LOG;
    k.about = strf("%ssegment stage %d %%%u rows %ld -> [%ld, %ld] -> b%d%s", g.part == LOG ? "log " : "", g.stage, g.node, R, N, W,
                   out, g.acc ? " (+=)" : "");
    return k;
}

inline Kernel extern_kernel(Lowering& L, const Region& g, const std::string& name) {
    const Node& n = L.N(g.node);
    const ExternCall& call = L.gi.externs[n.i[0]];
    std::vector<uint32_t> outs = extern_outputs(L.gi, g.node);
    Kernel k;
    k.name = name;
    k.log = g.part == LOG;
    if (call.op.launch) {
        k.native = call.op.launch;
        k.scratch_buf = g.scratch_buf;
        for (size_t j = 0; j < call.inputs.size(); j++) {
            uint32_t i = call.inputs[j];
            int b = ((call.op.act_mask >> j) & 1u) ? L.act_operand(i) : L.mem_buf(i);
            k.in_bufs.push_back(b);
            k.use.reads.push_back(b);
        }
        for (uint32_t o : outs) {
            int b = L.dest[o];
            k.out_bufs.push_back(b);
            if (b >= 0) k.use.writes.push_back(b);
        }
        if (g.scratch_buf >= 0) {
            k.use.reads.push_back(g.scratch_buf);
            k.use.writes.push_back(g.scratch_buf);
        }
        k.grid = call.op.grid;
        k.about = strf("%snative %s stage %d %%%u", g.part == LOG ? "log " : "", call.op.name.c_str(), g.stage, g.node);
        return k;
    }
    if (call.op.device.empty())
        fail(n.site, "extern %s has no device code (ExternOp::device) or native launcher (ExternOp::launch)", call.op.name.c_str());
    std::vector<int> pass;
    for (size_t j = 0; j < call.inputs.size(); j++) {
        uint32_t i = call.inputs[j];
        pass.push_back(add_karg(k, ((call.op.act_mask >> j) & 1u) ? L.act_operand(i) : L.mem_buf(i), false));
    }
    for (uint32_t o : outs) pass.push_back(add_karg(k, L.dest[o], true));
    std::string s = strf("%s_x::%s(", name.c_str(), call.op.name.c_str());
    for (size_t j = 0; j < pass.size(); j++) s += strf("%sb%d", j ? ", " : "", pass[j]);
    k.body = s + ");\n";
    long n0 = L.N(outs[0]).shape.numel();
    k.grid = call.op.grid > 0 ? call.op.grid : (int)std::max(1L, (n0 + kBlock - 1) / kBlock);
    k.about = strf("%sextern %s stage %d %%%u blocks %d", g.part == LOG ? "log " : "", call.op.name.c_str(), g.stage, g.node, k.grid);
    return k;
}

inline std::string region_about(const Lowering& L, const Region& g, bool fold) {
    std::string s = strf("%s%s stage %d rows %d", g.part == LOG ? "log " : "", fold ? "fold" : "row", g.stage, g.R);
    if (fold) return s + strf(" cols %ld blocks %d", g.part_cols, g.blocks);
    s += strf(" T %d rows/block %d blocks %d", g.threads, g.rows_per_block, g.blocks);
    for (uint32_t r : g.reduces) s += strf(" %s%%%u", info(L.N(r).op).name, r);
    for (const Store& st : g.stores)
        s += strf(" store%s%%%u->b%d%s", st.acc ? "+" : "", st.node, st.buf, st.rows != NONE ? strf("[%%%u]", st.rows).c_str() : "");
    for (const PartialSet& ps : g.partials) {
        s += " partial(";
        for (uint32_t x : ps.sums) s += strf("%%%u ", x);
        s += strf(")->b%d", ps.buf);
    }
    return s;
}

inline void assemble(const Lowering& L, Kernel& k) {
    std::string sig;
    for (size_t a = 0; a < k.args.size(); a++) {
        const Buffer& b = L.bufs[k.args[a]];
        const char* ty = b.dt == DType::Act ? "act_t" : b.dt == DType::I32 ? "int" : b.dt == DType::U8 ? "unsigned char" : "float";
        sig += strf("%s%s%s* __restrict__ b%d", a ? ", " : "", k.written[a] ? "" : "const ", ty, k.args[a]);
    }
    k.src = strf("extern \"C\" __global__ void __launch_bounds__(%d) %s(%s) {\n", k.block, k.name.c_str(), sig.c_str()) + k.body + "}\n";
}
inline std::vector<Kernel> generate(Lowering& L) {
    std::vector<Kernel> ks;
    for (size_t l = 0; l < L.launches.size(); l++) {
        const Launch& la = L.launches[l];
        const Region& g = L.regions[la.region];
        std::string name = strf("ad_l%zu", l);
        if (g.kind == RegionKind::Gemm) {
            ks.push_back(gemm_kernel(L, g, name));
            continue;
        }
        if (g.kind == RegionKind::Extern) {
            Kernel k = extern_kernel(L, g, name);
            if (k.native) {
                ks.push_back(std::move(k));
                continue;
            }
            assemble(L, k);
            const ExternCall& call = L.gi.externs[L.N(g.node).i[0]];
            std::string ns = "namespace " + name + "_x {\n";
            for (const auto& kv : call.op.consts) ns += strf("constexpr long %s = %ldL;\n", kv.first.c_str(), (long)kv.second);
            Site es = call.op.site.file ? call.op.site : L.N(g.node).site;
            if (es.file) ns += strf("#line %d \"%s\"\n", es.line, es.file);
            k.src = ns + call.op.device + "\n}\n" + k.src;
            ks.push_back(std::move(k));
            continue;
        }
        if (g.kind == RegionKind::Segment) {
            Kernel k = segment_kernel(L, g, name);
            assemble(L, k);
            ks.push_back(std::move(k));
            continue;
        }
        if (g.kind == RegionKind::Bmm) {
            Kernel k = L.opt.wmma > 0 ? bmm_wmma_kernel(L, g, name) : bmm_kernel(L, g, name);
            assemble(L, k);
            ks.push_back(std::move(k));
            continue;
        }
        if (g.kind == RegionKind::Scan) {
            Kernel k = scan_kernel(L, g, name);
            assemble(L, k);
            ks.push_back(std::move(k));
            continue;
        }
        assert(g.kind == RegionKind::Row);
        Kernel k = la.fold ? fold_kernel(L, g, name) : RowGen(L, g, name).kernel();
        k.about = region_about(L, g, la.fold);
        if (la.fold && k.grid == 1 && l + 1 < L.launches.size() && !L.launches[l + 1].fold) {
            Region next = L.regions[L.launches[l + 1].region];
            if (next.kind == RegionKind::Row && next.R == 1 && next.part == g.part) {
                next.block = kBlock, next.rows_per_block = std::max(kBlock / next.threads, next.partials.empty() ? 1 : kRowTile);
                Kernel k2 = RowGen(L, next, name).kernel();
                k2.about = region_about(L, next, false);
                for (size_t i = 0; i < k2.args.size(); i++) {
                    auto it = std::find(k.args.begin(), k.args.end(), k2.args[i]);
                    if (it == k.args.end()) k.args.push_back(k2.args[i]), k.written.push_back(k2.written[i]);
                    else k.written[it - k.args.begin()] |= k2.written[i];
                }
                k.use.reads.insert(k.use.reads.end(), k2.use.reads.begin(), k2.use.reads.end());
                k.use.writes.insert(k.use.writes.end(), k2.use.writes.begin(), k2.use.writes.end());
                k.body = "{\n" + k.body + "}\n__syncthreads();\n{\n" + k2.body + "}\n";
                k.about += "; then " + k2.about;
                l++;
            }
        }
        std::vector<size_t> ord(k.args.size());
        for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return k.args[x] < k.args[y]; });
        std::vector<int> args;
        std::vector<char> wr;
        for (size_t i : ord) args.push_back(k.args[i]), wr.push_back(k.written[i]);
        k.args = args, k.written = wr;
        assemble(L, k);
        ks.push_back(std::move(k));
    }
    return ks;
}

}  // namespace detail
}  // namespace ad
