// ir.h — graph IR: ops, nodes, hash-consing, and trace-time checks.
// Nodes are appended in creation order (topological) and hash-consed.
#pragma once

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cmath>

#include "ad/api.h"

namespace ad {

__attribute__((format(printf, 1, 2))) inline std::string strf(const char* f, ...) {
    char b[2048];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}

namespace detail {

static const uint32_t NONE = 0xffffffffu;

enum class Op : uint8_t {
    // leaves
    Input, Param, Const, Iota, Normal,
    // elementwise
    Neg, Exp, Log, Log1p, Expm1, Tanh, Sigmoid, Silu, Erf, Abs, Sqrt, Rsqrt, Sign, Sq,
    Add, Sub, Mul, Div, Min, Max,
    Lt, Le, Eq, Ne, And, Or, Not,
    Where, Clamp, Detach, Expand,
    // structural (index arithmetic)
    Reshape, Permute, Slice, Pad, Concat, Gather, Onehot,
    // reductions inside a row, then across rows
    Sum, ReduceMax, ArgMax, SumRows,
    // data
    TableLookup, Extern, ExternOut,
    // a gather by index and its transpose
    Embed, EmbedGrad,
    // library
    Linear, GemmDx, GemmDw, Bmm, Scan, ScanRev, ScanPrev,
    // sinks
    Output, LogOut, StoreRows,
    Count
};

// OpKind is what lowering partitions on.
enum class OpKind : uint8_t { Leaf, Elementwise, Structural, Reduce, Fold, Data, Gather, Segment, Gemm, Scan, Sink };

struct OpInfo {
    Op op;
    const char* name;
    OpKind kind;
    bool nondiff;
    uint8_t diff_slots;  // input slots that carry a gradient
};

constexpr OpInfo kOps[] = {
    {Op::Input, "input", OpKind::Leaf, false, 0},
    {Op::Param, "param", OpKind::Leaf, false, 0},
    {Op::Const, "const", OpKind::Leaf, true, 0},
    {Op::Iota, "iota", OpKind::Leaf, true, 0},
    {Op::Normal, "normal", OpKind::Data, true, 0},
    {Op::Neg, "neg", OpKind::Elementwise, false, 1},
    {Op::Exp, "exp", OpKind::Elementwise, false, 1},
    {Op::Log, "log", OpKind::Elementwise, false, 1},
    {Op::Log1p, "log1p", OpKind::Elementwise, false, 1},
    {Op::Expm1, "expm1", OpKind::Elementwise, false, 1},
    {Op::Tanh, "tanh", OpKind::Elementwise, false, 1},
    {Op::Sigmoid, "sigmoid", OpKind::Elementwise, false, 1},
    {Op::Silu, "silu", OpKind::Elementwise, false, 1},
    {Op::Erf, "erf", OpKind::Elementwise, false, 1},
    {Op::Abs, "abs", OpKind::Elementwise, false, 1},
    {Op::Sqrt, "sqrt", OpKind::Elementwise, false, 1},
    {Op::Rsqrt, "rsqrt", OpKind::Elementwise, false, 1},
    {Op::Sign, "sign", OpKind::Elementwise, true, 0},
    {Op::Sq, "sq", OpKind::Elementwise, false, 1},
    {Op::Add, "add", OpKind::Elementwise, false, 3},
    {Op::Sub, "sub", OpKind::Elementwise, false, 3},
    {Op::Mul, "mul", OpKind::Elementwise, false, 3},
    {Op::Div, "div", OpKind::Elementwise, false, 3},
    {Op::Min, "min", OpKind::Elementwise, false, 3},
    {Op::Max, "max", OpKind::Elementwise, false, 3},
    {Op::Lt, "lt", OpKind::Elementwise, true, 0},
    {Op::Le, "le", OpKind::Elementwise, true, 0},
    {Op::Eq, "eq", OpKind::Elementwise, true, 0},
    {Op::Ne, "ne", OpKind::Elementwise, true, 0},
    {Op::And, "and", OpKind::Elementwise, true, 0},
    {Op::Or, "or", OpKind::Elementwise, true, 0},
    {Op::Not, "not", OpKind::Elementwise, true, 0},
    {Op::Where, "where", OpKind::Elementwise, false, 6},
    {Op::Clamp, "clamp", OpKind::Elementwise, false, 1},
    {Op::Detach, "detach", OpKind::Elementwise, true, 0},
    {Op::Expand, "expand", OpKind::Elementwise, false, 1},
    {Op::Reshape, "reshape", OpKind::Structural, false, 1},
    {Op::Permute, "permute", OpKind::Structural, false, 1},
    {Op::Slice, "slice", OpKind::Structural, false, 1},
    {Op::Pad, "pad", OpKind::Structural, false, 1},
    {Op::Concat, "concat", OpKind::Structural, false, 3},
    {Op::Gather, "gather", OpKind::Structural, false, 1},
    {Op::Onehot, "onehot", OpKind::Structural, true, 0},
    {Op::Sum, "sum", OpKind::Reduce, false, 1},
    {Op::ReduceMax, "max_axis", OpKind::Reduce, false, 1},
    {Op::ArgMax, "argmax", OpKind::Reduce, true, 0},
    {Op::SumRows, "sum_rows", OpKind::Fold, false, 1},
    {Op::TableLookup, "table_lookup", OpKind::Data, true, 0},
    {Op::Extern, "extern", OpKind::Data, true, 0},
    {Op::ExternOut, "extern_out", OpKind::Data, true, 0},
    {Op::Embed, "embed", OpKind::Gather, false, 1},
    {Op::EmbedGrad, "embed_grad", OpKind::Segment, false, 1},
    {Op::Linear, "linear", OpKind::Gemm, false, 7},
    {Op::GemmDx, "gemm_dx", OpKind::Gemm, false, 3},
    {Op::GemmDw, "gemm_dw", OpKind::Gemm, false, 3},
    {Op::Bmm, "bmm", OpKind::Gemm, false, 3},
    {Op::Scan, "scan", OpKind::Scan, false, 3},
    {Op::ScanRev, "scan_rev", OpKind::Scan, false, 3},
    {Op::ScanPrev, "scan_prev", OpKind::Scan, false, 1},
    {Op::Output, "output", OpKind::Sink, false, 1},
    {Op::LogOut, "log", OpKind::Sink, false, 1},
    {Op::StoreRows, "store_rows", OpKind::Sink, false, 3},
};
constexpr bool ops_in_order() {
    for (int i = 0; i < (int)Op::Count; i++)
        if ((int)kOps[i].op != i) return false;
    return sizeof(kOps) / sizeof(kOps[0]) == (size_t)Op::Count;
}
static_assert(ops_in_order(), "kOps must list every Op in enum order");
inline const OpInfo& info(Op op) { return kOps[(int)op]; }

enum NodeFlag : uint8_t {
    NF_NONDIFF = 1,
    NF_FROZEN = 2,
};

// Attributes by op (axes are normalized to 0..rank-1):
//   Input: i0 input index.  Param: i0 parameter slot.  Const: f0 value.
//   Iota: i0 axis.  Normal: in0 key, i0 salt (tag hash).
//   Clamp / TableLookup: f0 lo, f1 hi.  Permute: i0 perm, 2 bits per output axis.
//   Slice: i0 axis, i1 lo.  Pad: i0 axis, i1 lo (the output is zero outside).
//   Concat / Gather / Sum / ReduceMax / ArgMax: i0 axis.  Gather: in1 index.
//   ReduceMax / ArgMax: in1 mask (optional).  Onehot: i0 n.
//   Embed: in0 table, in1 ids.  EmbedGrad: in0 dy, in1 ids.  Bmm: i0 ta | tb << 1.
//   Extern: i0 index in the graph's extern calls, which hold its inputs.
//   ExternOut: in0 the Extern node, i0 output index.
//   Scan: in2 h0 input, i0 state id.  ScanPrev: in1 h0.
//   Output / LogOut: i0 index in the graph's outputs / logs.
//   StoreRows: in0 value, in1 rows (an i32 input), in2 the destination input.
// Scan, ScanRev and ScanPrev also read the graph's SeqLayout (env, done, trunc).
struct Node {
    Op op;
    DType dt;
    uint8_t flags;
    Shape shape;
    uint32_t in[3];
    double f[2];
    int64_t i[2];
    Site site;
};

struct InputInfo {
    std::string name;
    const void* dev;
    uint32_t node;
};
struct Named {
    std::string name;
    uint32_t node;
};
struct ExternCall {
    ExternOp op;
    std::vector<uint32_t> inputs;
    std::vector<uint32_t> outputs;
};

struct GraphImpl {
    Graph* owner = nullptr;
    std::vector<Node> nodes;
    std::vector<uint32_t> cse_tab;  // open-addressed, power-of-2 size, NONE = empty
    std::vector<uint64_t> hashes;
    std::vector<InputInfo> inputs;
    std::vector<Param> params;
    std::vector<Named> stats, logs, outputs;
    std::vector<uint32_t> stores;
    std::vector<int> scanned;
    std::vector<ExternCall> externs;
    Graph::SeqLayout seq;
    int frozen = 0;
    bool has_site_override = false;
    Site site_override{};
};

struct Access {
    static GraphImpl& of(Graph& g) { return *g.impl_; }
    static int& states(Registry& r) { return r.states_; }
};

[[noreturn]] inline void fail(Site s, const char* fmt, ...) {
    char msg[768];
    int n = snprintf(msg, sizeof(msg), "%s:%d: ", s.file ? s.file : "?", s.line);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg + n, sizeof(msg) - n, fmt, ap);
    va_end(ap);
    throw Error(msg);
}

inline std::string shape_str(Shape s) {
    std::string o = "[";
    for (int k = 0; k < s.rank; k++) o += (k ? "," : "") + std::to_string(s.d[k]);
    return o + "]";
}
inline bool same_shape(Shape a, Shape b) {
    if (a.rank != b.rank) return false;
    for (int k = 0; k < a.rank; k++)
        if (a.d[k] != b.d[k]) return false;
    return true;
}
inline Shape shape_of(int rank, const int* d) {
    Shape s;
    s.rank = rank;
    for (int k = 0; k < kMaxRank; k++) s.d[k] = k < rank ? d[k] : 1;
    return s;
}
inline Shape with_dim(Shape s, int axis, int v) {
    s.d[axis] = v;
    return s;
}
// dims left-padded with 1 to rank 4: the host interpreter's index space
inline void pad4(Shape s, int out[kMaxRank]) {
    int off = kMaxRank - s.rank;
    for (int k = 0; k < kMaxRank; k++) out[k] = k < off ? 1 : s.d[k - off];
}

// Append (or find) a node; derives NF_NONDIFF from op, integer dtype, and inputs.
inline uint32_t intern(GraphImpl& gi, Node n, Site s) {
    const OpInfo& oi = info(n.op);
    bool nd = oi.nondiff || n.dt == DType::I32 || n.dt == DType::U8 || (n.flags & NF_NONDIFF);
    if (!nd && oi.kind != OpKind::Leaf) {
        nd = true;
        for (int k = 0; k < 3; k++)
            if ((oi.diff_slots >> k & 1) && n.in[k] != NONE && !(gi.nodes[n.in[k]].flags & NF_NONDIFF))
                nd = false;
    }
    if (nd) n.flags |= NF_NONDIFF;
    n.site = gi.has_site_override ? gi.site_override : s;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t len) {
        const unsigned char* c = (const unsigned char*)p;
        for (size_t k = 0; k < len; k++) h = (h ^ c[k]) * 1099511628211ull;
    };
    mix(&n.op, 1), mix(&n.dt, 1), mix(&n.flags, 1);
    mix(&n.shape.rank, sizeof(int)), mix(n.shape.d, sizeof(n.shape.d));
    mix(n.in, sizeof(n.in)), mix(n.f, sizeof(n.f)), mix(n.i, sizeof(n.i));
    if ((gi.nodes.size() + 1) * 2 > gi.cse_tab.size()) {
        size_t cap = std::max<size_t>(64, gi.cse_tab.size() * 2);
        gi.cse_tab.assign(cap, NONE);
        size_t mask = cap - 1;
        for (uint32_t i = 0; i < (uint32_t)gi.nodes.size(); i++) {
            size_t slot = gi.hashes[i] & mask;
            while (gi.cse_tab[slot] != NONE) slot = (slot + 1) & mask;
            gi.cse_tab[slot] = i;
        }
    }
    size_t mask = gi.cse_tab.size() - 1, slot = h & mask;
    while (gi.cse_tab[slot] != NONE) {
        uint32_t j = gi.cse_tab[slot];
        const Node& b = gi.nodes[j];
        if (gi.hashes[j] == h && b.op == n.op && b.dt == n.dt && b.flags == n.flags && same_shape(b.shape, n.shape) &&
            !memcmp(b.in, n.in, sizeof(n.in)) && !memcmp(b.f, n.f, sizeof(n.f)) && !memcmp(b.i, n.i, sizeof(n.i)))
            return j;
        slot = (slot + 1) & mask;
    }
    uint32_t id = (uint32_t)gi.nodes.size();
    gi.nodes.push_back(n);
    gi.hashes.push_back(h);
    gi.cse_tab[slot] = id;
    return id;
}

inline uint32_t mk(GraphImpl& gi, Op op, DType dt, Shape sh, uint32_t a, uint32_t b, uint32_t c, Site s,
                   double f0 = 0, double f1 = 0, int64_t i0 = 0, int64_t i1 = 0, uint8_t flags = 0) {
    Node n;
    n.op = op, n.dt = dt, n.flags = flags, n.shape = sh;
    n.in[0] = a, n.in[1] = b, n.in[2] = c;
    n.f[0] = f0, n.f[1] = f1, n.i[0] = i0, n.i[1] = i1;
    return intern(gi, n, s);
}

inline const Node& nd(const GraphImpl& gi, uint32_t id) { return gi.nodes[id]; }
inline Shape shp(const GraphImpl& gi, uint32_t id) { return gi.nodes[id].shape; }

// An extern call's output nodes, in output order (populated in extern_op).
inline const std::vector<uint32_t>& extern_outputs(const GraphImpl& gi, uint32_t call) {
    return gi.externs[gi.nodes[call].i[0]].outputs;
}

struct NodeInputs {
    uint32_t buf[6]{};
    const uint32_t* p = buf;
    int n = 0;

    NodeInputs() = default;
    NodeInputs(const NodeInputs& o) { *this = o; }
    NodeInputs& operator=(const NodeInputs& o) {
        n = o.n;
        p = o.p == o.buf ? (std::copy_n(o.buf, n, buf), buf) : o.p;
        return *this;
    }

    const uint32_t* begin() const { return p; }
    const uint32_t* end() const { return p + n; }
    size_t size() const { return (size_t)n; }
    bool empty() const { return n == 0; }
    uint32_t operator[](size_t i) const { return p[i]; }
};

// Inputs a node reads, including the SeqLayout tensors a scan reads and an
// extern call's inputs.
inline NodeInputs node_inputs(const GraphImpl& gi, const Node& node) {
    NodeInputs out;
    if (node.op == Op::Extern) {
        const auto& ins = gi.externs[node.i[0]].inputs;
        out.p = ins.data();
        out.n = (int)ins.size();
        return out;
    }
    for (int j = 0; j < 3; j++)
        if (node.in[j] != NONE) out.buf[out.n++] = node.in[j];
    if (info(node.op).kind == OpKind::Scan) {
        out.buf[out.n++] = gi.seq.env.id_;
        out.buf[out.n++] = gi.seq.done.id_;
        out.buf[out.n++] = gi.seq.trunc.id_;
    }
    return out;
}

inline GraphImpl& gi_of(Tensor t, Site s) {
    if (!t.g_) fail(s, "use of an empty Tensor");
    return Access::of(*t.g_);
}
inline Tensor wrap(GraphImpl& gi, uint32_t id) {
    Tensor t;
    t.g_ = gi.owner, t.id_ = id;
    return t;
}
inline uint32_t konst(GraphImpl& gi, double v, Site s, DType dt = DType::F32) {
    return mk(gi, Op::Const, dt, Shape{1}, NONE, NONE, NONE, s, v);
}
inline uint32_t arg_node(GraphImpl& gi, const Arg& a) {
    if (!a.t.g_) return konst(gi, a.c, a.site);
    if (&Access::of(*a.t.g_) != &gi) fail(a.site, "operands from two graphs");
    return a.t.id_;
}
inline uint32_t node_of(GraphImpl& gi, Tensor t, Site s) { return arg_node(gi, Arg(t, s)); }

inline int norm_axis(Shape x, int axis, Site s, const char* what) {
    int a = axis < 0 ? axis + x.rank : axis;
    if (a < 0 || a >= x.rank) fail(s, "%s: axis %d of a rank-%d tensor", what, axis, x.rank);
    return a;
}

inline bool try_bshape(Shape a, Shape b, Shape* o) {
    int r = std::max(a.rank, b.rank), d[kMaxRank];
    for (int k = 0; k < r; k++) {
        int ka = k - (r - a.rank), kb = k - (r - b.rank);
        int x = ka >= 0 ? a.d[ka] : 1, y = kb >= 0 ? b.d[kb] : 1;
        if (x != y && x != 1 && y != 1) return false;
        d[k] = x == 1 ? y : x;
    }
    *o = shape_of(r, d);
    return true;
}
inline Shape bshape(Shape a, Shape b, Site s, const char* what) {
    Shape o;
    if (!try_bshape(a, b, &o))
        fail(s, "%s: shapes %s and %s do not broadcast", what, shape_str(a).c_str(), shape_str(b).c_str());
    return o;
}

inline void need_float(const GraphImpl& gi, uint32_t x, Site s, const char* what) {
    if (nd(gi, x).dt == DType::I32 || nd(gi, x).dt == DType::U8) fail(s, "%s of an integer tensor", what);
}

inline uint32_t expand(GraphImpl& gi, uint32_t x, Shape to, Site s) {
    Shape xs = shp(gi, x), o;
    if (!try_bshape(xs, to, &o) || !same_shape(o, to))
        fail(s, "expand %s to %s", shape_str(xs).c_str(), shape_str(to).c_str());
    if (same_shape(xs, to)) return x;
    return mk(gi, Op::Expand, DType::F32, to, x, NONE, NONE, s);
}
inline uint32_t unary(GraphImpl& gi, Op op, uint32_t x, Site s) {
    need_float(gi, x, s, info(op).name);
    const Node& nx = nd(gi, x);
    if (op == Op::Neg && nx.op == Op::Neg && nd(gi, nx.in[0]).dt == DType::F32) return nx.in[0];
    return mk(gi, op, DType::F32, nx.shape, x, NONE, NONE, s);
}
inline uint32_t binary(GraphImpl& gi, Op op, uint32_t a, uint32_t b, Site s) {
    bool logic = info(op).nondiff;  // comparisons and logic accept i32 operands
    if (!logic) need_float(gi, a, s, info(op).name), need_float(gi, b, s, info(op).name);
    const Node &na = nd(gi, a), &nb = nd(gi, b);
    Shape o = bshape(na.shape, nb.shape, s, info(op).name);
    if (!logic && na.op == Op::Const && nb.op == Op::Const && na.dt == DType::F32 && nb.dt == DType::F32) {
        double v = 0.0;
        switch (op) {
        case Op::Add: v = na.f[0] + nb.f[0]; break;
        case Op::Sub: v = na.f[0] - nb.f[0]; break;
        case Op::Mul: v = na.f[0] * nb.f[0]; break;
        case Op::Div: v = na.f[0] / nb.f[0]; break;
        case Op::Min: v = na.f[0] <= nb.f[0] ? na.f[0] : nb.f[0]; break;
        case Op::Max: v = na.f[0] >= nb.f[0] ? na.f[0] : nb.f[0]; break;
        default: break;
        }
        if (std::isfinite(v)) return konst(gi, v, s);
    }
    if (na.dt == DType::F32 && same_shape(na.shape, o)) {
        if (nb.op == Op::Const && nb.f[0] == 0.0 && (op == Op::Add || op == Op::Sub)) return a;
        if (nb.op == Op::Const && nb.f[0] == 1.0 && (op == Op::Mul || op == Op::Div)) return a;
        if (op == Op::Ne && nb.op == Op::Const && nb.f[0] == 0.0 &&
            (na.op == Op::Lt || na.op == Op::Le || na.op == Op::Eq || na.op == Op::Ne || na.op == Op::And ||
             na.op == Op::Or || na.op == Op::Not))
            return a;
    }
    if (nb.dt == DType::F32 && same_shape(nb.shape, o)) {
        if (na.op == Op::Const && na.f[0] == 0.0 && op == Op::Add) return b;
        if (na.op == Op::Const && na.f[0] == 1.0 && op == Op::Mul) return b;
    }
    if (op == Op::Sub && na.op == Op::Const && na.f[0] == 0.0 && na.dt == DType::F32)
        return expand(gi, unary(gi, Op::Neg, b, s), o, s);
    if (op == Op::Mul && a == b)
        return expand(gi, unary(gi, Op::Sq, a, s), o, s);
    if ((op == Op::Add || op == Op::Mul || op == Op::Eq || op == Op::Ne || op == Op::And || op == Op::Or) && a > b)
        std::swap(a, b);
    return mk(gi, op, DType::F32, o, a, b, NONE, s);
}
// cond != 0 picks a; a cond that could carry a gradient is compared first, so
// the selection is a no-gradient value the gradient check holds fixed.
inline uint32_t where3(GraphImpl& gi, uint32_t c, uint32_t a, uint32_t b, Site s) {
    if (!(nd(gi, c).flags & NF_NONDIFF)) c = binary(gi, Op::Ne, c, konst(gi, 0.0, s), s);
    need_float(gi, a, s, "where"), need_float(gi, b, s, "where");
    Shape o = bshape(bshape(shp(gi, c), shp(gi, a), s, "where"), shp(gi, b), s, "where");
    if (a == b) return expand(gi, a, o, s);
    const Node& nc = nd(gi, c);
    if (nc.op == Op::Const) return expand(gi, nc.f[0] != 0.0 ? a : b, o, s);
    return mk(gi, Op::Where, DType::F32, o, c, a, b, s);
}
inline uint32_t reshape(GraphImpl& gi, uint32_t x, Shape o, Site s) {
    Shape xs = shp(gi, x);
    if (o.numel() != xs.numel()) fail(s, "reshape %s to %s", shape_str(xs).c_str(), shape_str(o).c_str());
    while (nd(gi, x).op == Op::Reshape) x = nd(gi, x).in[0];
    if (same_shape(o, shp(gi, x))) return x;
    return mk(gi, Op::Reshape, nd(gi, x).dt, o, x, NONE, NONE, s);
}
inline uint32_t reduce_sum(GraphImpl& gi, uint32_t x, int axis, Site s) {
    need_float(gi, x, s, "sum");
    Shape xs = shp(gi, x);
    axis = norm_axis(xs, axis, s, "sum");
    if (xs.d[axis] == 1) return x;
    return mk(gi, axis == 0 ? Op::SumRows : Op::Sum, DType::F32, with_dim(xs, axis, 1), x, NONE, NONE, s, 0, 0, axis);
}
inline uint32_t mask_for(GraphImpl& gi, uint32_t x, uint32_t m, Site s) {
    Shape xs = shp(gi, x), o;
    if (!try_bshape(xs, shp(gi, m), &o) || !same_shape(o, xs))
        fail(s, "mask %s does not broadcast to %s", shape_str(shp(gi, m)).c_str(), shape_str(xs).c_str());
    if (!(nd(gi, m).flags & NF_NONDIFF)) m = binary(gi, Op::Ne, m, konst(gi, 0.0, s), s);
    return m;
}
inline uint32_t reduce_max(GraphImpl& gi, Op op, uint32_t x, int axis, uint32_t mask, Site s) {
    need_float(gi, x, s, info(op).name);
    Shape xs = shp(gi, x);
    axis = norm_axis(xs, axis, s, info(op).name);
    if (axis == 0) fail(s, "%s over axis 0: rows reduce only by sum_rows", info(op).name);
    DType dt = op == Op::ArgMax ? DType::I32 : DType::F32;
    return mk(gi, op, dt, with_dim(xs, axis, 1), x, mask, NONE, s, 0, 0, axis);
}
inline uint32_t slice(GraphImpl& gi, uint32_t x, int axis, int lo, int hi, Site s) {
    Shape xs = shp(gi, x);
    axis = norm_axis(xs, axis, s, "slice");
    if (lo < 0 || hi > xs.d[axis] || lo >= hi) fail(s, "slice [%d, %d) of axis %d of %s", lo, hi, axis, shape_str(xs).c_str());
    if (lo == 0 && hi == xs.d[axis]) return x;
    if (nd(gi, x).op == Op::Slice && nd(gi, x).i[0] == axis) {
        int off = (int)nd(gi, x).i[1];
        return slice(gi, nd(gi, x).in[0], axis, lo + off, hi + off, s);
    }
    return mk(gi, Op::Slice, nd(gi, x).dt, with_dim(xs, axis, hi - lo), x, NONE, NONE, s, 0, 0, axis, lo);
}
inline uint32_t pad(GraphImpl& gi, uint32_t x, int axis, int lo, int n, Site s) {
    Shape xs = shp(gi, x);
    if (lo == 0 && xs.d[axis] == n) return x;
    return mk(gi, Op::Pad, DType::F32, with_dim(xs, axis, n), x, NONE, NONE, s, 0, 0, axis, lo);
}
inline std::vector<int> perm_of(const Node& n) {
    std::vector<int> p(n.shape.rank);
    for (int k = 0; k < n.shape.rank; k++) p[k] = (int)(n.i[0] >> (2 * k) & 3);
    return p;
}
inline uint32_t permute(GraphImpl& gi, uint32_t x, const std::vector<int>& perm, Site s) {
    Shape xs = shp(gi, x);
    if ((int)perm.size() != xs.rank) fail(s, "permute: %zu axes for a rank-%d tensor", perm.size(), xs.rank);
    int d[kMaxRank], seen = 0;
    int64_t code = 0;
    bool id = true;
    for (int k = 0; k < xs.rank; k++) {
        int p = perm[k];
        if (p < 0 || p >= xs.rank || (seen >> p & 1)) fail(s, "permute: not a permutation of %d axes", xs.rank);
        seen |= 1 << p, d[k] = xs.d[p], code |= (int64_t)p << (2 * k), id = id && p == k;
    }
    if (id) return x;
    if (nd(gi, x).op == Op::Permute) {
        std::vector<int> prev = perm_of(nd(gi, x)), comp(xs.rank);
        for (int k = 0; k < xs.rank; k++) comp[k] = prev[perm[k]];
        return permute(gi, nd(gi, x).in[0], comp, s);
    }
    return mk(gi, Op::Permute, nd(gi, x).dt, shape_of(xs.rank, d), x, NONE, NONE, s, 0, 0, code);
}
inline uint32_t iota(GraphImpl& gi, int n, int axis, int rank, Site s) {
    if (rank < 1 || rank > kMaxRank || axis < 0 || axis >= rank || n < 1) fail(s, "iota(%d) along axis %d of rank %d", n, axis, rank);
    int d[kMaxRank] = {1, 1, 1, 1};
    d[axis] = n;
    return mk(gi, Op::Iota, DType::F32, shape_of(rank, d), NONE, NONE, NONE, s, 0, 0, axis);
}
inline uint32_t bmm(GraphImpl& gi, uint32_t a, uint32_t b, bool ta, bool tb, Site s) {
    need_float(gi, a, s, "bmm"), need_float(gi, b, s, "bmm");
    Shape sa = shp(gi, a), sb = shp(gi, b);
    if (sa.rank < 2 || sb.rank < 2) fail(s, "bmm of %s and %s: rank >= 2", shape_str(sa).c_str(), shape_str(sb).c_str());
    int M = ta ? sa[-1] : sa[-2], K = ta ? sa[-2] : sa[-1];
    int Kb = tb ? sb[-1] : sb[-2], N = tb ? sb[-2] : sb[-1];
    int r = std::max(sa.rank, sb.rank), d[kMaxRank];
    for (int k = 0; k < r - 2; k++) {
        int ka = k - (r - sa.rank), kb = k - (r - sb.rank);
        int x = ka >= 0 ? sa.d[ka] : 1, y = kb >= 0 ? sb.d[kb] : 1;
        if (x != y && x != 1 && y != 1) K = -1;
        d[k] = x == 1 ? y : x;
    }
    if (K != Kb) fail(s, "bmm of %s%s and %s%s", shape_str(sa).c_str(), ta ? "^T" : "", shape_str(sb).c_str(), tb ? "^T" : "");
    d[r - 2] = M, d[r - 1] = N;
    return mk(gi, Op::Bmm, DType::F32, shape_of(r, d), a, b, NONE, s, 0, 0, (ta ? 1 : 0) | (tb ? 2 : 0));
}

inline uint32_t add_input(GraphImpl& gi, const char* name, Shape sh, DType dt, const void* dev, Site s,
                          uint8_t flags) {
    for (const InputInfo& in : gi.inputs)
        if (in.name == name) fail(s, "input %s declared twice", name);
    uint32_t id = mk(gi, Op::Input, dt, sh, NONE, NONE, NONE, s, 0, 0, (int64_t)gi.inputs.size(), 0, flags);
    gi.inputs.push_back({name, dev, id});
    return id;
}

inline Tensor arith(Op op, Tensor a, const Arg& b) {
    GraphImpl& gi = gi_of(a, b.site);
    return wrap(gi, binary(gi, op, a.id_, arg_node(gi, b), b.site));
}
inline Tensor arith_rev(Op op, double a, const Arg& b) {
    if (!b.t.g_) fail(b.site, "%s of two constants", info(op).name);
    GraphImpl& gi = gi_of(b.t, b.site);
    return wrap(gi, binary(gi, op, konst(gi, a, b.site), b.t.id_, b.site));
}
inline Tensor un(Op op, Tensor x, Site s) {
    GraphImpl& gi = gi_of(x, s);
    return wrap(gi, unary(gi, op, x.id_, s));
}

}  // namespace detail
}  // namespace ad
