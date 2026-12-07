// autodiff.h — reverse-mode graph transform and dead-code elimination.
#pragma once

#include <array>
#include <map>

#include "ad/ir.h"

namespace ad {
namespace detail {

struct VjpCtx {
    Node n;
    Tensor y, dy, x[3];
    unsigned want;
    bool wants(int k) const { return want >> k & 1; }
};
using VjpRule = void (*)(VjpCtx&, Tensor* din);

inline uint32_t unbroadcast(GraphImpl& gi, uint32_t d, Shape to, Site s) {
    Shape ds = shp(gi, d);
    if (same_shape(ds, to)) return d;
    if (ds.rank >= to.rank) {
        int off = ds.rank - to.rank;
        for (int k = ds.rank - 1; k >= 0; k--)
            if ((k < off || to.d[k - off] == 1) && ds.d[k] > 1) d = reduce_sum(gi, d, k, s);
        ds = shp(gi, d);
        if (off) d = reshape(gi, d, shape_of(to.rank, ds.d + off), s);
    }
    return expand(gi, d, to, s);
}

struct Adjoints {
    std::vector<uint32_t> of;
};

struct SiteOverride {
    GraphImpl& gi;
    SiteOverride(GraphImpl& g, Site s) : gi(g) { gi.has_site_override = true, gi.site_override = s; }
    ~SiteOverride() { gi.has_site_override = false; }
};

inline Adjoints backward(GraphImpl& gi, uint32_t loss, const std::vector<uint32_t>& wrt) {
    Node L = gi.nodes[loss];
    if (L.shape.numel() != 1) fail(L.site, "the loss must be a scalar, got %s", shape_str(L.shape).c_str());
    std::vector<char> dep(loss + 1, 0);
    for (uint32_t w : wrt)
        if (w <= loss) dep[w] = 1;
    for (uint32_t k = 0; k <= loss; k++) {
        const Node& n = gi.nodes[k];
        if (dep[k] || (n.flags & NF_NONDIFF) || info(n.op).kind == OpKind::Leaf) continue;
        for (int j = 0; j < 3; j++)
            if ((info(n.op).diff_slots >> j & 1) && n.in[j] != NONE && dep[n.in[j]]) dep[k] = 1;
        if (n.op == Op::ExternOut)
            for (uint32_t i : gi.externs[gi.nodes[n.in[0]].i[0]].inputs) dep[k] |= dep[i];
    }
    Adjoints adj;
    adj.of.assign(loss + 1, NONE);
    if (!dep[loss]) return adj;
    adj.of[loss] = konst(gi, 1.0, L.site);
    static const std::array<VjpRule, (size_t)Op::Count> rules = [] {
        std::array<VjpRule, (size_t)Op::Count> r{};
        auto at = [&](Op op) -> VjpRule& { return r[(size_t)op]; };
        at(Op::Neg) = [](VjpCtx& c, Tensor* d) { d[0] = -c.dy; };
        at(Op::Exp) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * c.y; };
        at(Op::Log) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy / c.x[0]; };
        at(Op::Log1p) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy / (1.0 + c.x[0]); };
        at(Op::Expm1) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * (c.y + 1.0); };
        at(Op::Tanh) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * (1.0 - sq(c.y)); };
        at(Op::Sigmoid) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * c.y * (1.0 - c.y); };
        at(Op::Silu) = [](VjpCtx& c, Tensor* d) {
            Tensor s = sigmoid(c.x[0]);
            d[0] = c.dy * s * (1.0 + c.x[0] * (1.0 - s));
        };
        at(Op::Erf) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * (1.1283791670955126 * exp(-sq(c.x[0]))); };
        at(Op::Abs) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * sign(c.x[0]); };
        at(Op::Sqrt) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * (0.5 / c.y); };
        at(Op::Rsqrt) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * (-0.5 * c.y * sq(c.y)); };
        at(Op::Sq) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy * (2.0 * c.x[0]); };
        at(Op::Add) = [](VjpCtx& c, Tensor* d) { d[0] = d[1] = c.dy; };
        at(Op::Sub) = [](VjpCtx& c, Tensor* d) {
            d[0] = c.dy;
            if (c.wants(1)) d[1] = -c.dy;
        };
        at(Op::Mul) = [](VjpCtx& c, Tensor* d) {
            if (c.wants(0)) d[0] = c.dy * c.x[1];
            if (c.wants(1)) d[1] = c.dy * c.x[0];
        };
        at(Op::Div) = [](VjpCtx& c, Tensor* d) {
            Tensor inv = c.dy / c.x[1];
            if (c.wants(0)) d[0] = inv;
            if (c.wants(1)) d[1] = -(inv * c.y);
        };
        at(Op::Min) = [](VjpCtx& c, Tensor* d) {
            Tensor m = c.x[0] <= c.x[1];
            if (c.wants(0)) d[0] = where(m, c.dy, 0.0);
            if (c.wants(1)) d[1] = where(m, 0.0, c.dy);
        };
        at(Op::Max) = [](VjpCtx& c, Tensor* d) {
            Tensor m = c.x[0] >= c.x[1];
            if (c.wants(0)) d[0] = where(m, c.dy, 0.0);
            if (c.wants(1)) d[1] = where(m, 0.0, c.dy);
        };
        at(Op::Where) = [](VjpCtx& c, Tensor* d) {
            if (c.wants(1)) d[1] = where(c.x[0], c.dy, 0.0);
            if (c.wants(2)) d[2] = where(c.x[0], 0.0, c.dy);
        };
        at(Op::Clamp) = [](VjpCtx& c, Tensor* d) {
            d[0] = where((c.x[0] >= c.n.f[0]) & (c.x[0] <= c.n.f[1]), c.dy, 0.0);
        };
        at(Op::Expand) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy; };
        at(Op::Reshape) = [](VjpCtx& c, Tensor* d) { d[0] = c.dy.reshape(c.x[0].shape()); };
        at(Op::Permute) = [](VjpCtx& c, Tensor* d) {
            std::vector<int> p = perm_of(c.n), inv(p.size());
            for (size_t k = 0; k < p.size(); k++) inv[p[k]] = (int)k;
            d[0] = permute(c.dy, inv);
        };
        at(Op::Slice) = [](VjpCtx& c, Tensor* d) {
            GraphImpl& gi = Access::of(c.y.graph());
            int axis = (int)c.n.i[0];
            d[0] = wrap(gi, pad(gi, c.dy.id_, axis, (int)c.n.i[1], c.x[0].shape().d[axis], c.n.site));
        };
        at(Op::Pad) = [](VjpCtx& c, Tensor* d) {
            int axis = (int)c.n.i[0], lo = (int)c.n.i[1];
            d[0] = slice(c.dy, axis, lo, lo + c.x[0].shape().d[axis]);
        };
        at(Op::Concat) = [](VjpCtx& c, Tensor* d) {
            int axis = (int)c.n.i[0], na = c.x[0].shape().d[axis], nb = c.x[1].shape().d[axis];
            if (c.wants(0)) d[0] = slice(c.dy, axis, 0, na);
            if (c.wants(1)) d[1] = slice(c.dy, axis, na, na + nb);
        };
        at(Op::Gather) = [](VjpCtx& c, Tensor* d) {
            Shape xs = c.x[0].shape();
            int axis = (int)c.n.i[0];
            d[0] = where(iota(c.y.graph(), xs.d[axis], axis, xs.rank) == c.x[1], c.dy, 0.0);
        };
        auto expand_back = [](VjpCtx& c, Tensor* d) {
            GraphImpl& gi = Access::of(c.y.graph());
            d[0] = wrap(gi, expand(gi, c.dy.id_, c.x[0].shape(), c.n.site));
        };
        at(Op::Sum) = expand_back;
        at(Op::SumRows) = expand_back;
        at(Op::ReduceMax) = [](VjpCtx& c, Tensor* d) {
            GraphImpl& gi = Access::of(c.y.graph());
            Shape xs = c.x[0].shape();
            int axis = (int)c.n.i[0];
            Tensor am = wrap(gi, reduce_max(gi, Op::ArgMax, c.x[0].id_, axis, c.n.in[1], c.n.site));
            d[0] = where(iota(c.y.graph(), xs.d[axis], axis, xs.rank) == am, c.dy, 0.0);
        };
        at(Op::Embed) = [](VjpCtx& c, Tensor* d) {
            GraphImpl& gi = Access::of(c.y.graph());
            d[0] = wrap(gi, mk(gi, Op::EmbedGrad, DType::F32, Shape{c.x[0].shape().d[0], shp(gi, c.dy.id_)[-1]},
                               c.dy.id_, c.x[1].id_, NONE, c.n.site));
        };
        at(Op::Linear) = [](VjpCtx& c, Tensor* d) {
            GraphImpl& gi = Access::of(c.y.graph());
            if (c.wants(0)) {
                Shape o = shp(gi, c.dy.id_);
                d[0] = wrap(gi, mk(gi, Op::GemmDx, DType::Type, with_dim(o, o.rank - 1, shp(gi, c.x[1].id_).d[1]),
                                   c.dy.id_, c.x[1].id_, NONE, c.n.site));
            }
            if (c.wants(1))
                d[1] = wrap(gi, mk(gi, Op::GemmDw, DType::F32, Shape{shp(gi, c.dy.id_)[-1], shp(gi, c.x[0].id_)[-1]},
                                   c.dy.id_, c.x[0].id_, NONE, c.n.site));
            if (c.wants(2)) d[2] = c.dy;
        };
        at(Op::Bmm) = [](VjpCtx& c, Tensor* d) {
            bool ta = c.n.i[0] & 1, tb = c.n.i[0] & 2;
            if (c.wants(0)) d[0] = ta ? bmm(c.x[1], c.dy, tb, true) : bmm(c.dy, c.x[1], false, !tb);
            if (c.wants(1)) d[1] = tb ? bmm(c.dy, c.x[0], true, ta) : bmm(c.x[0], c.dy, !ta, false);
        };
        at(Op::Scan) = [](VjpCtx& c, Tensor* d) {
            GraphImpl& gi = Access::of(c.y.graph());
            Tensor lam = wrap(gi, mk(gi, Op::ScanRev, DType::F32, shp(gi, c.x[0].id_), c.x[0].id_, c.dy.id_, NONE, c.n.site));
            if (c.wants(0))
                d[0] = lam * wrap(gi, mk(gi, Op::ScanPrev, DType::F32, shp(gi, c.y.id_), c.y.id_, c.x[2].id_, NONE, c.n.site));
            if (c.wants(1)) d[1] = lam;
        };
        return r;
    }();
    auto add_adj = [&](uint32_t target, uint32_t d, Site s) {
        uint32_t& a = adj.of[target];
        a = a == NONE ? d : binary(gi, Op::Add, a, d, s);
    };
    std::map<uint32_t, std::map<int64_t, uint32_t>> ext_dy;
    for (int64_t k = loss; k >= 0; k--) {
        uint32_t dy = adj.of[k];
        if (gi.nodes[k].op == Op::Extern && ext_dy.count((uint32_t)k)) {
            Node n = gi.nodes[k];
            const ExternCall call = gi.externs[n.i[0]];
            std::vector<Tensor> xs, ys, dys;
            for (uint32_t i : call.inputs) xs.push_back(wrap(gi, i));
            for (uint32_t j : call.outputs) ys.push_back(wrap(gi, j));
            const std::map<int64_t, uint32_t>& got = ext_dy[(uint32_t)k];
            std::vector<Tensor> dxs;
            {
                SiteOverride so(gi, n.site);
                for (size_t o = 0; o < ys.size(); o++) {
                    auto it = got.find((int64_t)o);
                    dys.push_back(it != got.end() ? wrap(gi, it->second)
                                                  : wrap(gi, expand(gi, konst(gi, 0.0, n.site), ys[o].shape(), n.site)));
                }
                try {
                    dxs = call.op.vjp(xs, ys, dys);
                } catch (const Error& e) {
                    fail(n.site, "in the gradient of extern %s: %s", call.op.name.c_str(), e.what());
                }
            }
            if (dxs.size() != xs.size())
                fail(n.site, "extern %s: its vjp returned %zu adjoints for %zu inputs", call.op.name.c_str(), dxs.size(), xs.size());
            for (size_t j = 0; j < xs.size(); j++) {
                uint32_t i = call.inputs[j];
                if (!dxs[j].g_ || !dep[i] || (gi.nodes[i].flags & NF_NONDIFF)) continue;
                if (!same_shape(dxs[j].shape(), gi.nodes[i].shape))
                    fail(n.site, "extern %s: adjoint %zu is %s, its input %s", call.op.name.c_str(), j,
                         shape_str(dxs[j].shape()).c_str(), shape_str(gi.nodes[i].shape).c_str());
                add_adj(i, dxs[j].id_, n.site);
            }
            continue;
        }
        if (dy == NONE || !dep[k]) continue;
        Node n = gi.nodes[k];
        if (n.op == Op::ExternOut) {
            ext_dy[n.in[0]][n.i[0]] = dy;
            continue;
        }
        if (info(n.op).kind == OpKind::Leaf) continue;
        VjpRule rule = rules[(size_t)n.op];
        if (!rule) fail(n.site, "%s needs a gradient but has no gradient rule (detach its result)", info(n.op).name);
        VjpCtx c;
        c.n = n, c.y = wrap(gi, (uint32_t)k), c.dy = wrap(gi, dy), c.want = 0;
        for (int j = 0; j < 3; j++) {
            c.x[j] = n.in[j] != NONE ? wrap(gi, n.in[j]) : Tensor{};
            if ((info(n.op).diff_slots >> j & 1) && n.in[j] != NONE && dep[n.in[j]]) c.want |= 1u << j;
        }
        Tensor din[3];
        {
            SiteOverride so(gi, n.site);
            try {
                rule(c, din);
            } catch (const Error& e) {
                fail(n.site, "in the gradient of %s: %s", info(n.op).name, e.what());
            }
        }
        for (int j = 0; j < 3; j++) {
            if (!c.wants(j) || !din[j].g_) continue;
            add_adj(n.in[j], unbroadcast(gi, din[j].id_, gi.nodes[n.in[j]].shape, n.site), n.site);
        }
    }
    return adj;
}

// Live nodes: everything a root reads, transitively. One reverse pass,
// because creation order is topological.
inline std::vector<char> live_from(const GraphImpl& gi, const std::vector<uint32_t>& roots) {
    std::vector<char> live(gi.nodes.size(), 0);
    for (uint32_t r : roots) live[r] = 1;
    for (int64_t k = (int64_t)gi.nodes.size() - 1; k >= 0; k--) {
        if (!live[k]) continue;
        for (uint32_t i : node_inputs(gi, gi.nodes[k])) live[i] = 1;
    }
    return live;
}

// The leaves a gradient can be asked for: unfrozen parameter uses and f32 / act inputs.
inline std::vector<uint32_t> grad_leaves(const GraphImpl& gi, uint32_t upto) {
    std::vector<uint32_t> w;
    for (uint32_t k = 0; k <= upto; k++) {
        const Node& n = gi.nodes[k];
        if ((n.op == Op::Param || n.op == Op::Input) && !(n.flags & NF_NONDIFF)) w.push_back(k);
    }
    return w;
}

}  // namespace detail
}  // namespace ad
