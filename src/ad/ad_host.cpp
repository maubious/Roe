// ad_host.cpp — compiled host implementation of ad::Tensor, ad::Graph, ad::Registry, ad::Module, ad::HostRun, ad::gradcheck.
#include <cassert>

#include "ad/autodiff.h"
#include "ad/host.h"
#include "ad/ir.h"
#include "ad/lib.h"
#include "ad/params.h"

namespace ad {

using detail::Op;

// --------------------------------------------------------------- Tensor ops
Shape Tensor::shape() const { return detail::shp(detail::gi_of(*this, AD_SITE), id_); }
DType Tensor::dtype() const { return detail::nd(detail::gi_of(*this, AD_SITE), id_).dt; }
Graph& Tensor::graph() const {
    if (!g_) detail::fail(AD_SITE, "use of an empty Tensor");
    return *g_;
}
Tensor Tensor::reshape(Shape o, Site s) const {
    detail::GraphImpl& gi = detail::gi_of(*this, s);
    return detail::wrap(gi, detail::reshape(gi, id_, o, s));
}

Tensor operator+(Tensor a, Arg b) { return detail::arith(Op::Add, a, b); }
Tensor operator-(Tensor a, Arg b) { return detail::arith(Op::Sub, a, b); }
Tensor operator*(Tensor a, Arg b) { return detail::arith(Op::Mul, a, b); }
Tensor operator/(Tensor a, Arg b) { return detail::arith(Op::Div, a, b); }
Tensor operator+(double a, Arg b) { return detail::arith_rev(Op::Add, a, b); }
Tensor operator-(double a, Arg b) { return detail::arith_rev(Op::Sub, a, b); }
Tensor operator*(double a, Arg b) { return detail::arith_rev(Op::Mul, a, b); }
Tensor operator/(double a, Arg b) { return detail::arith_rev(Op::Div, a, b); }
Tensor operator-(Arg x) {
    if (!x.t.g_) detail::fail(x.site, "negation of a constant");
    return detail::un(Op::Neg, x.t, x.site);
}
Tensor exp(Tensor x, Site s) { return detail::un(Op::Exp, x, s); }
Tensor log(Tensor x, Site s) { return detail::un(Op::Log, x, s); }
Tensor log1p(Tensor x, Site s) { return detail::un(Op::Log1p, x, s); }
Tensor expm1(Tensor x, Site s) { return detail::un(Op::Expm1, x, s); }
Tensor tanh(Tensor x, Site s) { return detail::un(Op::Tanh, x, s); }
Tensor sigmoid(Tensor x, Site s) { return detail::un(Op::Sigmoid, x, s); }
Tensor silu(Tensor x, Site s) { return detail::un(Op::Silu, x, s); }
Tensor erf(Tensor x, Site s) { return detail::un(Op::Erf, x, s); }
Tensor abs(Tensor x, Site s) { return detail::un(Op::Abs, x, s); }
Tensor sqrt(Tensor x, Site s) { return detail::un(Op::Sqrt, x, s); }
Tensor rsqrt(Tensor x, Site s) { return detail::un(Op::Rsqrt, x, s); }
Tensor sq(Tensor x, Site s) { return detail::un(Op::Sq, x, s); }
Tensor sign(Tensor x, Site s) { return detail::un(Op::Sign, x, s); }
Tensor min(Tensor a, Arg b) { return detail::arith(Op::Min, a, b); }
Tensor max(Tensor a, Arg b) { return detail::arith(Op::Max, a, b); }
Tensor clamp(Tensor x, double lo, double hi, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    detail::need_float(gi, x.id_, s, "clamp");
    return detail::wrap(gi, detail::mk(gi, Op::Clamp, DType::F32, x.shape(), x.id_, detail::NONE, detail::NONE, s, lo, hi));
}

Tensor operator<(Tensor a, Arg b) { return detail::arith(Op::Lt, a, b); }
Tensor operator<=(Tensor a, Arg b) { return detail::arith(Op::Le, a, b); }
Tensor operator==(Tensor a, Arg b) { return detail::arith(Op::Eq, a, b); }
Tensor operator!=(Tensor a, Arg b) { return detail::arith(Op::Ne, a, b); }
Tensor operator&(Tensor a, Arg b) { return detail::arith(Op::And, a, b); }
Tensor operator|(Tensor a, Arg b) { return detail::arith(Op::Or, a, b); }
Tensor operator<(double a, Arg b) { return detail::arith_rev(Op::Lt, a, b); }
Tensor operator<=(double a, Arg b) { return detail::arith_rev(Op::Le, a, b); }
Tensor operator>(Tensor a, Arg b) {
    detail::GraphImpl& gi = detail::gi_of(a, b.site);
    return detail::wrap(gi, detail::binary(gi, Op::Lt, detail::arg_node(gi, b), a.id_, b.site));
}
Tensor operator>=(Tensor a, Arg b) {
    detail::GraphImpl& gi = detail::gi_of(a, b.site);
    return detail::wrap(gi, detail::binary(gi, Op::Le, detail::arg_node(gi, b), a.id_, b.site));
}
Tensor operator>(double a, Arg b) { return detail::arith(Op::Lt, b.t, Arg(a, b.site)); }
Tensor operator>=(double a, Arg b) { return detail::arith(Op::Le, b.t, Arg(a, b.site)); }
Tensor operator!(Arg x) {
    if (!x.t.g_) detail::fail(x.site, "logical not of a constant");
    detail::GraphImpl& gi = detail::gi_of(x.t, x.site);
    return detail::wrap(gi, detail::mk(gi, Op::Not, DType::F32, x.t.shape(), x.t.id_, detail::NONE, detail::NONE, x.site));
}
Tensor where(Tensor cond, Arg a, Arg b) {
    detail::GraphImpl& gi = detail::gi_of(cond, a.site);
    return detail::wrap(gi, detail::where3(gi, cond.id_, detail::arg_node(gi, a), detail::arg_node(gi, b), a.site));
}
Tensor detach(Tensor x, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    if (detail::nd(gi, x.id_).flags & detail::NF_NONDIFF) return x;
    return detail::wrap(gi, detail::mk(gi, Op::Detach, x.dtype(), x.shape(), x.id_, detail::NONE, detail::NONE, s));
}

Tensor sum(Tensor x, int axis, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    return detail::wrap(gi, detail::reduce_sum(gi, x.id_, axis, s));
}
Tensor mean(Tensor x, int axis, Site s) {
    int n = x.shape().d[detail::norm_axis(x.shape(), axis, s, "mean")];
    return sum(x, axis, s) * Arg(1.0 / n, s);
}
Tensor amax(Tensor x, int axis, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    return detail::wrap(gi, detail::reduce_max(gi, Op::ReduceMax, x.id_, axis, detail::NONE, s));
}
Tensor masked_sum(Tensor x, Tensor mask, int axis, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    uint32_t m = detail::mask_for(gi, x.id_, detail::node_of(gi, mask, s), s);
    return sum(detail::wrap(gi, detail::where3(gi, m, x.id_, detail::konst(gi, 0.0, s), s)), axis, s);
}
Tensor masked_max(Tensor x, Tensor mask, int axis, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    uint32_t m = detail::mask_for(gi, x.id_, detail::node_of(gi, mask, s), s);
    return detail::wrap(gi, detail::reduce_max(gi, Op::ReduceMax, x.id_, axis, m, s));
}
Tensor sum_rows(Tensor x, Site s) { return sum(x, 0, s); }
Tensor mean_rows(Tensor x, Site s) { return sum_rows(x, s) * Arg(1.0 / x.shape().d[0], s); }

Tensor permute(Tensor x, std::vector<int> perm, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    return detail::wrap(gi, detail::permute(gi, x.id_, perm, s));
}
Tensor slice(Tensor x, int axis, int lo, int hi, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    return detail::wrap(gi, detail::slice(gi, x.id_, axis, lo, hi, s));
}
Tensor concat(Tensor a, Tensor b, int axis, Site s) {
    detail::GraphImpl& gi = detail::gi_of(a, s);
    uint32_t bi = detail::node_of(gi, b, s);
    Shape sa = a.shape(), sb = b.shape();
    axis = detail::norm_axis(sa, axis, s, "concat");
    bool ok = sa.rank == sb.rank;
    for (int k = 0; ok && k < sa.rank; k++) ok = k == axis || sa.d[k] == sb.d[k];
    if (!ok) detail::fail(s, "concat of %s and %s along axis %d", detail::shape_str(sa).c_str(), detail::shape_str(sb).c_str(), axis);
    detail::need_float(gi, a.id_, s, "concat"), detail::need_float(gi, bi, s, "concat");
    DType dt = a.dtype() == DType::Act && b.dtype() == DType::Act ? DType::Act : DType::F32;
    return detail::wrap(gi, detail::mk(gi, Op::Concat, dt, detail::with_dim(sa, axis, sa.d[axis] + sb.d[axis]), a.id_, bi,
                                       detail::NONE, s, 0, 0, axis));
}
Tensor gather(Tensor x, int axis, Tensor idx, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    uint32_t i = detail::node_of(gi, idx, s);
    Shape xs = x.shape(), is = idx.shape();
    axis = detail::norm_axis(xs, axis, s, "gather");
    bool ok = idx.dtype() == DType::I32 && is.rank == xs.rank && is.d[axis] == 1;
    for (int k = 0; ok && k < xs.rank; k++) ok = is.d[k] == 1 || is.d[k] == xs.d[k];
    if (!ok)
        detail::fail(s, "gather along axis %d of %s: index %s must be i32 of the same rank, size 1 along the axis", axis,
                     detail::shape_str(xs).c_str(), detail::shape_str(is).c_str());
    return detail::wrap(gi, detail::mk(gi, Op::Gather, x.dtype(), detail::with_dim(xs, axis, 1), x.id_, i, detail::NONE,
                                       s, 0, 0, axis));
}
Tensor onehot(Tensor idx, int n, Site s) {
    detail::GraphImpl& gi = detail::gi_of(idx, s);
    Shape is = idx.shape();
    if (idx.dtype() != DType::I32 || is[-1] != 1) detail::fail(s, "onehot: index must be i32 [..., 1]");
    return detail::wrap(gi, detail::mk(gi, Op::Onehot, DType::F32, detail::with_dim(is, is.rank - 1, n), idx.id_,
                                       detail::NONE, detail::NONE, s, 0, 0, n));
}
Tensor iota(Graph& g, int n, int axis, int rank, Site s) {
    detail::GraphImpl& gi = detail::Access::of(g);
    return detail::wrap(gi, detail::iota(gi, n, axis, rank, s));
}
Tensor embed(Tensor table, Tensor ids, Site s) {
    detail::GraphImpl& gi = detail::gi_of(ids, s);
    uint32_t t = detail::node_of(gi, table, s);
    Shape ts = table.shape(), is = ids.shape();
    if (ts.rank != 2) detail::fail(s, "embed: table must be [N, W], got %s", detail::shape_str(ts).c_str());
    if (ids.dtype() != DType::I32 || is[-1] != 1) detail::fail(s, "embed: ids must be i32 [..., 1], got %s", detail::shape_str(is).c_str());
    detail::need_float(gi, t, s, "embed");
    return detail::wrap(gi, detail::mk(gi, Op::Embed, DType::F32, detail::with_dim(is, is.rank - 1, ts.d[1]), t, ids.id_,
                                       detail::NONE, s));
}
Tensor bmm(Tensor a, Tensor b, bool ta, bool tb, Site s) {
    detail::GraphImpl& gi = detail::gi_of(a, s);
    return detail::wrap(gi, detail::bmm(gi, a.id_, detail::node_of(gi, b, s), ta, tb, s));
}
std::vector<Tensor> extern_op(const ExternOp& op, const std::vector<Tensor>& inputs, Site s) {
    if (inputs.empty()) detail::fail(s, "extern %s: no inputs", op.name.c_str());
    if (!op.host) detail::fail(s, "extern %s: no host function", op.name.c_str());
    if (op.outputs.empty()) detail::fail(s, "extern %s: no outputs", op.name.c_str());
    detail::GraphImpl& gi = detail::gi_of(inputs[0], s);
    detail::ExternCall call{op, {}, {}};
    for (const Tensor& t : inputs) call.inputs.push_back(detail::node_of(gi, t, s));
    int64_t idx = (int64_t)gi.externs.size();
    gi.externs.push_back(std::move(call));
    uint32_t c = detail::mk(gi, Op::Extern, DType::F32, Shape{1}, detail::NONE, detail::NONE, detail::NONE, s, 0, 0, idx);
    bool diff = false;
    for (uint32_t i : gi.externs[idx].inputs) diff |= op.vjp && !(gi.nodes[i].flags & detail::NF_NONDIFF);
    std::vector<Tensor> out;
    for (size_t k = 0; k < op.outputs.size(); k++) {
        uint32_t o = detail::mk(gi, Op::ExternOut, op.outputs[k].dt, op.outputs[k].shape, c, detail::NONE, detail::NONE, s, 0,
                                0, (int64_t)k);
        if (diff && op.outputs[k].dt != DType::I32 && op.outputs[k].dt != DType::U8) gi.nodes[o].flags &= (uint8_t)~detail::NF_NONDIFF;
        gi.externs[idx].outputs.push_back(o);
        out.push_back(detail::wrap(gi, o));
    }
    return out;
}
Tensor table_lookup_monotone(Tensor table, Tensor x, double lo, double hi, Site s) {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    uint32_t t = detail::node_of(gi, table, s);
    Shape ts = table.shape();
    if (ts.rank != 1 || ts.d[0] < 2) detail::fail(s, "table_lookup_monotone: table must be [N >= 2]");
    detail::need_float(gi, x.id_, s, "table_lookup_monotone");
    return detail::wrap(gi, detail::mk(gi, Op::TableLookup, DType::F32, x.shape(), t, x.id_, detail::NONE, s, lo, hi));
}
Tensor normal(Tensor key, const char* tag, Shape sh, Site s) {
    detail::GraphImpl& gi = detail::gi_of(key, s);
    if (key.dtype() != DType::I32 || key.shape().numel() != 1) detail::fail(s, "normal: key must be one i32");
    uint32_t h = 2166136261u;
    for (const char* p = tag; *p; p++) h = (h ^ (unsigned char)*p) * 16777619u;
    return detail::wrap(gi, detail::mk(gi, Op::Normal, DType::F32, sh, key.id_, detail::NONE, detail::NONE, s, 0, 0, h));
}
Tensor scan(Tensor a, Tensor b, State& st, Site s) {
    detail::GraphImpl& gi = detail::gi_of(a, s);
    uint32_t bi = detail::node_of(gi, b, s);
    const Graph::SeqLayout& q = gi.seq;
    if (q.kind == Graph::SeqLayout::None) detail::fail(s, "scan needs a sequence layout (Graph::set_seq)");
    Shape sa = a.shape();
    if (!detail::same_shape(sa, b.shape()) || sa.numel() / sa.d[0] != st.width)
        detail::fail(s, "scan: a %s, b %s, state width %d", detail::shape_str(sa).c_str(),
                     detail::shape_str(b.shape()).c_str(), st.width);
    if (sa.d[0] != q.T * q.E) detail::fail(s, "scan: %d rows, the layout has T*E = %d", sa.d[0], q.T * q.E);
    detail::need_float(gi, a.id_, s, "scan"), detail::need_float(gi, bi, s, "scan");
    if (std::find(gi.scanned.begin(), gi.scanned.end(), st.id) != gi.scanned.end())
        detail::fail(s, "state %s is scanned twice", st.path.c_str());
    gi.scanned.push_back(st.id);
    uint32_t h0 = detail::add_input(gi, st.path.c_str(), detail::with_dim(sa, 0, q.N), DType::F32, nullptr, s,
                                    detail::NF_NONDIFF);
    if (q.kind == Graph::SeqLayout::Step) {
        int E = q.E;
        Shape flat{E, st.width};
        Tensor ended = (q.done.reshape({E, 1}) != 0.0) | (q.trunc.reshape({E, 1}) != 0.0);
        Tensor hin = embed(detail::wrap(gi, h0).reshape({q.N, st.width}), q.env.reshape({E, 1}), s);
        Tensor h = a.reshape(flat) * where(ended, 0.0, hin) + b.reshape(flat);
        uint32_t next = detail::add_input(gi, (st.path + ".next").c_str(), detail::with_dim(sa, 0, q.N), DType::F32,
                                          nullptr, s, detail::NF_NONDIFF);
        a.graph().store_rows(detail::wrap(gi, next).reshape({q.N, st.width}), q.env, h, s);
        return h.reshape(sa);
    }
    return detail::wrap(gi, detail::mk(gi, Op::Scan, DType::F32, sa, a.id_, bi, h0, s, 0, 0, st.id));
}

// ------------------------------------------------------------------ Graph
Graph::Graph() : impl_(new detail::GraphImpl) { impl_->owner = this; }
Graph::~Graph() = default;

Tensor Graph::input(const char* name, Shape sh, DType dt, const void* dev, Site s) {
    return detail::wrap(*impl_, detail::add_input(*impl_, name, sh, dt, dev, s, 0));
}

static void check_unique(const std::vector<detail::Named>& list, const char* kind, const char* name, Site s) {
    for (const detail::Named& n : list)
        if (n.name == name) detail::fail(s, "%s %s declared twice", kind, name);
}

Tensor Graph::stat(const char* name, Tensor per_row, Site s) {
    detail::GraphImpl& gi = *impl_;
    Shape sh = per_row.shape();
    if (sh.numel() != sh.d[0]) detail::fail(s, "stat %s: one value per row, got %s", name, detail::shape_str(sh).c_str());
    check_unique(gi.stats, "stat", name, s);
    Tensor t = sum_rows(per_row, s);
    gi.stats.push_back({name, t.id_});
    return t;
}
void Graph::log(const char* name, Tensor scalar, Site s) {
    detail::GraphImpl& gi = *impl_;
    if (scalar.shape().numel() != 1) detail::fail(s, "log %s: not a scalar", name);
    check_unique(gi.logs, "log", name, s);
    uint32_t id = detail::mk(gi, Op::LogOut, DType::F32, Shape{1}, scalar.id_, detail::NONE, detail::NONE, s, 0, 0,
                             (int64_t)gi.logs.size());
    gi.logs.push_back({name, id});
}
void Graph::output(const char* name, Tensor x, Site s) {
    detail::GraphImpl& gi = *impl_;
    check_unique(gi.outputs, "output", name, s);
    uint32_t id = detail::mk(gi, Op::Output, x.dtype(), x.shape(), x.id_, detail::NONE, detail::NONE, s, 0, 0,
                             (int64_t)gi.outputs.size());
    gi.outputs.push_back({name, id});
}
void Graph::store_rows(Tensor dst, Tensor rows, Tensor value, Site s) {
    detail::GraphImpl& gi = *impl_;
    uint32_t d = detail::node_of(gi, dst, s), r = detail::node_of(gi, rows, s), v = detail::node_of(gi, value, s);
    while (gi.nodes[d].op == Op::Reshape) d = gi.nodes[d].in[0];
    Shape ds = gi.nodes[d].shape, vs = value.shape();
    if (gi.nodes[d].op != Op::Input || gi.nodes[d].dt != DType::F32)
        detail::fail(s, "store_rows: the destination must be an f32 input");
    if (gi.nodes[r].op != Op::Input || rows.dtype() != DType::I32 || rows.shape().numel() != vs.d[0])
        detail::fail(s, "store_rows: rows must be an i32 input with one row index per row of the value");
    if (ds.numel() / ds.d[0] != vs.numel() / vs.d[0])
        detail::fail(s, "store_rows: rows of %s into rows of %s", detail::shape_str(vs).c_str(), detail::shape_str(ds).c_str());
    detail::need_float(gi, v, s, "store_rows");
    uint32_t id = detail::mk(gi, Op::StoreRows, DType::F32, vs, v, r, d, s);
    gi.stores.push_back(id);
}
void Graph::freeze(int d) { impl_->frozen += d; }
void Graph::set_seq(const SeqLayout& q) {
    Site s = AD_SITE;
    if (q.kind == SeqLayout::None || q.T < 1 || q.E < 1 || q.N < 1) detail::fail(s, "set_seq: bad layout");
    if (!q.env.g_ || q.env.dtype() != DType::I32 || q.env.shape().numel() != q.E)
        detail::fail(s, "set_seq: env must be i32 with E elements");
    if (!q.done.g_ || !q.trunc.g_ || q.done.shape().numel() != (long)q.T * q.E || q.trunc.shape().numel() != (long)q.T * q.E)
        detail::fail(s, "set_seq: done and trunc must have T*E elements");
    if (q.kind == SeqLayout::Step && q.T != 1) detail::fail(s, "set_seq: a Step layout has T = 1");
    impl_->seq = q;
}
Tensor Graph::input_named(const char* name, Site s) const {
    for (const detail::InputInfo& in : impl_->inputs)
        if (in.name == name) return detail::wrap(*impl_, in.node);
    detail::fail(s, "no input %s in this graph", name);
}

// --------------------------------------------------- Registry / Module / Ops
uint64_t Rng::next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}
float Rng::uniform() { return (float)((next() >> 11) * (1.0 / 9007199254740992.0)); }
float Rng::normal() {
    float u = uniform() + 1e-12f, v = uniform();
    return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * v);
}

Registry::Registry() = default;
Registry::~Registry() = default;

Group& Registry::group(const char* name) {
    for (auto& g : groups_)
        if (g->name == name) return *g;
    groups_.push_back(std::make_unique<Group>());
    groups_.back()->name = name;
    return *groups_.back();
}

static void init_buffer(float* w, int rows, int cols, const Init& init, Rng& rng) {
    long n = (long)rows * cols;
    switch (init.kind) {
    case Init::UniformFanIn: {
        float bound = 1.0f / std::sqrt((float)cols);
        for (long i = 0; i < n; i++) w[i] = (2.0f * rng.uniform() - 1.0f) * bound;
        break;
    }
    case Init::Kaiming:
        for (long i = 0; i < n; i++) w[i] = rng.normal() * init.a / std::sqrt((float)cols);
        break;
    case Init::Normal:
        for (long i = 0; i < n; i++) w[i] = rng.normal() * init.a;
        break;
    case Init::Zeros: break;
    case Init::Ones:
        for (long i = 0; i < n; i++) w[i] = 1.0f;
        break;
    case Init::Constant:
        for (long i = 0; i < n; i++) w[i] = init.a;
        break;
    case Init::Custom: init.fn(w, n, rng); break;
    }
}

void Registry::finalize(uint64_t seed) {
    Rng rng{seed * 0x9E3779B97F4A7C15ull + 1};
    for (auto& g : groups_) {
        if (g->bound) continue;
        if (g->finalized) detail::fail(AD_SITE, "group %s finalized twice", g->name.c_str());
        long off = 0;
        for (ParamSpec& s : g->specs) {
            if (is_matrix(s.role)) off = (off + 7) & ~7L;
            s.offset = off;
            off += (long)s.rows * s.cols;
        }
        g->w.assign(off, 0.0f);
        for (ParamSpec& s : g->specs) init_buffer(g->w.data() + s.offset, s.rows, s.cols, s.init, rng);
        g->finalized = true;
    }
}

float* Registry::host(const Param& p) {
    if (!p.group || !p.group->finalized) detail::fail(AD_SITE, "parameter values before Registry::finalize");
    if (p.group->bound) detail::fail(AD_SITE, "group %s is bound to a device store: no host values", p.group->name.c_str());
    return p.group->w.data() + p.group->specs[p.id].offset;
}
const std::vector<float>& Registry::host_weights(const Group& g) const {
    if (!g.finalized || g.bound) detail::fail(AD_SITE, "group %s has no host weights", g.name.c_str());
    return g.w;
}
const std::vector<ParamSpec>& Registry::specs(const Group& g) const { return g.specs; }
std::string Registry::path(const Param& p) const { return p.group->specs[p.id].path; }
const ParamSpec& Registry::spec(const Param& p) const { return p.group->specs[p.id]; }
std::vector<Param> Registry::params() const {
    std::vector<Param> out;
    for (auto& g : groups_)
        for (size_t k = 0; k < g->specs.size(); k++) out.push_back({g.get(), (int)k, g->specs[k].rows, g->specs[k].cols});
    return out;
}

Module::Module(Registry& reg, Group& g, const std::string& name) : reg_(&reg), group_(&g), path_(name) {}
Module::Module(Module* parent, const std::string& name, Group* group)
    : reg_(parent->reg_), group_(group ? group : parent->group_), path_(parent->path_ + "." + name) {}

Param Module::param(const std::string& name, int rows, int cols, Role role, Init init, LrMult lr, int splits) {
    std::string path = path_ + "." + name;
    if (group_->finalized) detail::fail(AD_SITE, "%s declared after Registry::finalize", path.c_str());
    for (const ParamSpec& s : group_->specs)
        if (s.path == path) detail::fail(AD_SITE, "parameter %s declared twice", path.c_str());
    assert(splits >= 1 && rows % splits == 0);
    Param p;
    p.group = group_, p.id = (int)group_->specs.size(), p.rows = rows, p.cols = cols;
    group_->specs.push_back({path, rows, cols, role, lr, init, -1, splits});
    return p;
}
State& Module::state(const std::string& name, int width) {
    states_.push_back({detail::Access::states(*reg_)++, width, path_ + "." + name});
    return states_.back();
}

Tensor use(Graph& g, const Param& p, Site s) {
    detail::GraphImpl& gi = detail::Access::of(g);
    if (!p.group) detail::fail(s, "use of an undeclared Param");
    int64_t slot = -1;
    for (size_t k = 0; k < gi.params.size(); k++)
        if (gi.params[k].group == p.group && gi.params[k].id == p.id) slot = (int64_t)k;
    if (slot < 0) slot = (int64_t)gi.params.size(), gi.params.push_back(p);
    Role role = p.group->specs[p.id].role;
    Shape sh = is_matrix(role) ? Shape{p.rows, p.cols} : Shape{p.rows * p.cols};
    uint8_t fl = gi.frozen ? detail::NF_FROZEN | detail::NF_NONDIFF : 0;
    return detail::wrap(gi, detail::mk(gi, Op::Param, DType::F32, sh, detail::NONE, detail::NONE, detail::NONE, s, 0, 0,
                                       slot, 0, fl));
}

static int align_up(int n, int a) { return a > 1 ? ((n + a - 1) / a) * a : n; }

static Init pad_init(Init orig, int rows, int cols, int rows_p, int cols_p) {
    if ((rows == rows_p && cols == cols_p) || orig.kind == Init::Zeros) return orig;
    return Init{Init::Custom, 0.0f, [orig, rows, cols, cols_p](float* dst, long, Rng& rng) {
                    std::vector<float> tmp((size_t)rows * cols, 0.0f);
                    init_buffer(tmp.data(), rows, cols, orig, rng);
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++) dst[(long)r * cols_p + c] = tmp[(size_t)r * cols + c];
                }};
}

Linear::Linear(Module* parent, const std::string& name, int in, int out, Role role, Init init, LrMult lr, Init bias,
               int splits, int align)
    : Module(parent, name), in_dim(in), out_dim(out) {
    int in_p = align_up(in, align);
    int out_p = splits == 1 ? align_up(out, align) : out;
    W = param("W", out_p, in_p, role, pad_init(init, out, in, out_p, in_p), lr, splits);
    b = param("b", 1, out_p, Role::Vector, pad_init(bias, 1, out, 1, out_p), lr);
}

Tensor Linear::operator()(Tensor x, DType out, Site s) const {
    detail::GraphImpl& gi = detail::gi_of(x, s);
    Shape xs = x.shape();
    if (xs[-1] != in_dim) detail::fail(s, "%s: input %s, expected [..., %d]", path().c_str(), detail::shape_str(xs).c_str(), in_dim);
    if (out == DType::I32 || out == DType::U8) detail::fail(s, "%s: integer output", path().c_str());
    detail::need_float(gi, x.id_, s, "linear");
    uint32_t xi = W.cols != in_dim ? detail::pad(gi, x.id_, xs.rank - 1, 0, W.cols, s) : x.id_;
    Tensor w = use(x.graph(), W, s), bb = use(x.graph(), b, s);
    uint32_t y = detail::mk(gi, Op::Linear, out, detail::with_dim(xs, xs.rank - 1, W.rows), xi, w.id_, bb.id_, s);
    if (W.rows != out_dim) y = detail::slice(gi, y, xs.rank - 1, 0, out_dim, s);
    return detail::wrap(gi, y);
}

Mlp::Mlp(Module* parent, const std::string& name, std::vector<int> dims, Role out_role, LrMult out_lr, Init out_bias)
    : Module(parent, name) {
    if (dims.size() < 2) detail::fail(AD_SITE, "%s: an Mlp needs at least two widths", path().c_str());
    for (size_t l = 0; l + 1 < dims.size(); l++) {
        bool last = l + 2 == dims.size();
        lin.push_back(std::make_unique<Linear>(this, std::to_string(l), dims[l], dims[l + 1],
                                               last ? out_role : Role::Matrix, Init{},
                                               last ? out_lr : LrMult::One, last ? out_bias : Init{Init::Zeros}));
        if (!last) {
            gain.push_back(param("gain" + std::to_string(l), 1, dims[l + 1], Role::Vector, Init{Init::Ones}));
            shift.push_back(param("shift" + std::to_string(l), 1, dims[l + 1], Role::Vector, Init{Init::Zeros}));
        }
    }
}

Tensor Mlp::operator()(Tensor x, Site s) const {
    for (size_t l = 0; l < gain.size(); l++)
        x = silu(layernorm((*lin[l])(x, DType::F32, s)) * use(x.graph(), gain[l], s) + use(x.graph(), shift[l], s), s);
    return (*lin.back())(x, DType::F32, s);
}

// --------------------------------------------------- HostRun / gradcheck
HostRun::HostRun(Graph& g, Tensor loss, const HostFeed& feed, Casts casts) {
    detail::GraphImpl& gi = detail::gi_of(loss, AD_SITE);
    if (&gi != &detail::Access::of(g)) detail::fail(AD_SITE, "HostRun: the loss is not in this graph");
    impl_.reset(new detail::HostRunImpl(gi, loss.id_, casts));
    impl_->ev.load(feed);
    impl_->ev.run();
}
HostRun::~HostRun() = default;

std::vector<double> HostRun::value(Tensor t) const {
    if (&detail::gi_of(t, AD_SITE) != impl_->gi) detail::fail(AD_SITE, "HostRun::value: tensor of another graph");
    return impl_->ev.val[t.id_];
}
double HostRun::item(Tensor t) const {
    std::vector<double> v = value(t);
    if (v.size() != 1) detail::fail(AD_SITE, "HostRun::item: %zu values", v.size());
    return v[0];
}
double HostRun::log(const char* name) const {
    for (const detail::Named& n : impl_->gi->logs)
        if (n.name == name) return impl_->ev.val[n.node][0];
    detail::fail(AD_SITE, "no log named %s", name);
}
std::vector<double> HostRun::grad(Tensor input) const {
    const detail::Adjoints& a = impl_->adj;
    if (input.id_ < a.of.size() && a.of[input.id_] != detail::NONE) return impl_->ev.val[a.of[input.id_]];
    return std::vector<double>(input.shape().numel(), 0.0);
}
std::vector<double> HostRun::grad(const Param& p) const {
    const detail::GraphImpl& gi = *impl_->gi;
    const detail::Adjoints& a = impl_->adj;
    for (uint32_t k = 0; k < a.of.size(); k++) {
        const detail::Node& n = gi.nodes[k];
        if (n.op != detail::Op::Param || (n.flags & detail::NF_FROZEN) || a.of[k] == detail::NONE) continue;
        const Param& q = gi.params[n.i[0]];
        if (q.group == p.group && q.id == p.id) return impl_->ev.val[a.of[k]];
    }
    return std::vector<double>((long)p.rows * p.cols, 0.0);
}

GradCheckReport gradcheck(Graph& g, Tensor loss, const HostFeed& feed, GradCheckOpts o) {
    using namespace detail;
    GraphImpl& gi = Access::of(g);
    if (&gi_of(loss, AD_SITE) != &gi) fail(AD_SITE, "gradcheck: the loss is not in this graph");
    uint32_t L = loss.id_;
    std::vector<uint32_t> leaves = grad_leaves(gi, L);
    Adjoints adj = backward(gi, L, leaves);
    HostEval ev(gi, Casts::Exact);
    ev.load(feed);
    ev.run();
    const std::vector<std::vector<double>> base = ev.val;
    std::vector<char> pin(gi.nodes.size(), 0), cone = live_from(gi, {L});
    for (size_t k = 0; k < gi.nodes.size(); k++)
        pin[k] = (gi.nodes[k].flags & NF_NONDIFF) && !(gi.nodes[k].op == Op::Extern && gi.externs[gi.nodes[k].i[0]].op.vjp);
    double f0 = base[L][0];

    struct Sample {
        uint32_t leaf;
        long k;
        double an, num, fwd, bwd, noise;
    };
    std::vector<Sample> smp;
    std::vector<char> sub(gi.nodes.size(), 0);
    for (uint32_t l : leaves) {
        std::fill(sub.begin(), sub.end(), 0);
        sub[l] = 1;
        for (size_t i = l + 1; i <= L; i++) {
            if (!cone[i] || pin[i]) continue;
            for (uint32_t inp : node_inputs(gi, gi.nodes[i]))
                if (sub[inp]) { sub[i] = 1; break; }
        }
        sub[l] = 0;
        long n = gi.nodes[l].shape.numel(), step = std::max(1L, n / o.coords);
        for (long k = 0; k < n; k += step) {
            double x0 = ev.val[l][k], h = o.h * std::max(1.0, std::fabs(x0));
            double f[4], off[4] = {2, 1, -1, -2};
            for (int j = 0; j < 4; j++) {
                ev.val[l][k] = x0 + off[j] * h;
                ev.run(&sub, &pin, &base);
                f[j] = ev.val[L][0];
            }
            ev.val[l][k] = x0;
            for (size_t i = l + 1; i <= L; i++)
                if (sub[i]) ev.val[i] = base[i];
            double an = adj.of[l] != NONE ? base[adj.of[l]][k] : 0.0;
            double num = (8 * (f[1] - f[2]) - (f[0] - f[3])) / (12 * h);
            double noise = 4 * 2.220446049250313e-16 *
                           (8 * (std::fabs(f[1]) + std::fabs(f[2])) + std::fabs(f[0]) + std::fabs(f[3])) / (12 * h);
            smp.push_back({l, k, an, num, (f[1] - f0) / h, (f0 - f[2]) / h, noise});
        }
    }

    GradCheckReport rep;
    rep.value = f0, rep.tol = o.tol;
    double scale = 0, dot = 0, nn = 0, na = 0, se = 0;
    for (const Sample& s : smp) scale = std::max(scale, std::max(std::fabs(s.an), std::fabs(s.num)));
    double atol = 1e-7 * scale + 1e-300;
    for (const Sample& s : smp) {
        double rel = std::max(0.0, std::fabs(s.num - s.an) - s.noise) / (std::fabs(s.num) + std::fabs(s.an) + atol);
        const Node& ln = gi.nodes[s.leaf];
        const std::string& lname = ln.op == Op::Input ? gi.inputs[ln.i[0]].name
                                                      : gi.params[ln.i[0]].group->specs[gi.params[ln.i[0]].id].path;
        char buf[256];
        snprintf(buf, sizeof(buf), "%s[%ld] (analytic %.9g, numeric %.9g)", lname.c_str(), s.k, s.an, s.num);
        if (rel > o.tol && std::min(std::fabs(s.fwd - s.an), std::fabs(s.bwd - s.an)) < 0.01 * std::fabs(s.fwd - s.bwd)) {
            rep.kinks++;
            if (rep.kinks <= 4) rep.kink_list += std::string(rep.kink_list.empty() ? "" : "; ") + buf;
            continue;
        }
        if (rel >= rep.max_rel) rep.max_rel = rel, rep.worst = buf;
        rep.max_abs = std::max(rep.max_abs, std::fabs(s.num - s.an));
        dot += s.num * s.an, nn += s.num * s.num, na += s.an * s.an, se += (s.num - s.an) * (s.num - s.an);
        rep.coords++;
    }
    rep.cosine = dot / std::sqrt(nn * na + 1e-300);
    rep.rel_l2 = std::sqrt(se / (nn + 1e-300));
    return rep;
}

}  // namespace ad
