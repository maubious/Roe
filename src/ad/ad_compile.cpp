// ad_compile.cpp — host-only AD lowering, kernel codegen, buffer planning, and program inspection.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>

#include "ad/autodiff.h"
#include "ad/codegen.h"
#include "ad/compile.h"

namespace ad {
namespace detail {

// ------------------------------------------------------------------ Internal IR helpers
enum class RegionKind : uint8_t { Gemm, Bmm, Row, Scan, Segment, Extern };
enum Part : uint8_t { MAIN, LOG };

struct Store {
    uint32_t node;
    int buf;
    bool acc = false;
    uint32_t rows = NONE;
};
struct PartialSet {
    std::vector<uint32_t> sums;
    int buf;
    long cols = 0, col0 = 0;
    bool acc = false;
};
struct Region {
    RegionKind kind = RegionKind::Row;
    Part part = MAIN;
    int stage = 0, R = 1, part_buf = -1, threads = 0, block = 0, rows_per_block = 0, blocks = 0, scratch_buf = -1;
    uint32_t first_node = NONE, node = NONE;
    long part_cols = 0;
    bool acc = false;
    std::vector<uint32_t> reduces;
    std::vector<Store> stores;
    std::vector<PartialSet> partials;
};
struct Launch {
    int region;
    bool fold;
};
struct Dep {
    uint32_t node;
    bool same_row, mem;
};

template <class T>
static void dedup_sorted(std::vector<T>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

static std::string join_lines(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += x + "\n";
    return s;
}

static const char* buf_ctype(DType dt) {
    return dt == DType::Type ? "Type" : dt == DType::I32 ? "int" : dt == DType::U8 ? "unsigned char" : "float";
}
static inline long row_elems(Shape s) { return s.numel() / s.d[0]; }
static inline bool is_reduce(Op op) { return op == Op::Sum || op == Op::ReduceMax || op == Op::ArgMax; }

static inline bool is_launch_out(Op op) {
    switch (op) {
    case Op::SumRows: case Op::EmbedGrad: case Op::ExternOut:
    case Op::Linear: case Op::GemmDx: case Op::GemmDw: case Op::Bmm:
    case Op::Scan: case Op::ScanRev: return true;
    default: return false;
    }
}

static inline bool lane_reduce(const GraphImpl& gi, const Node& r) {
    Shape x = gi.nodes[r.in[0]].shape;
    for (int a = (int)r.i[0] + 1; a < x.rank; a++)
        if (x.d[a] != 1) return false;
    return row_elems(r.shape) <= kMaxUnroll;
}

static bool same_row(const GraphImpl& gi, const Node& c, int j) {
    const Node& x = gi.nodes[c.in[j]];
    bool aligned = x.shape.rank == c.shape.rank && x.shape.d[0] == c.shape.d[0];
    switch (c.op) {
    case Op::Reshape: return x.shape.d[0] == c.shape.d[0];
    case Op::Permute: return (c.i[0] & 3) == 0;
    case Op::Slice: case Op::Pad: case Op::Concat: return c.i[0] != 0 && aligned;
    case Op::Gather: return j == 0 ? c.i[0] != 0 && aligned : aligned;
    case Op::Embed: case Op::TableLookup: return j == 1 && aligned;
    case Op::Normal: case Op::ScanPrev: return false;
    default: return aligned;
    }
}

static void count_users(const GraphImpl& gi, const std::vector<char>& live, std::vector<int>& users) {
    users.assign(gi.nodes.size(), 0);
    for (size_t k = 0; k < gi.nodes.size(); k++) {
        if (!live[k] || info(gi.nodes[k].op).kind == OpKind::Sink) continue;
        for (uint32_t i : node_inputs(gi, gi.nodes[k])) users[i]++;
    }
}

// ------------------------------------------------------------------ Lowering::State
struct Lowering::State {
    Lowering& L;
    GraphImpl& gi;
    LowerOpts& opt;

    std::vector<char> live_main, live_log;
    std::vector<int> users, holds, dest, leaf_buf, act_buf;
    std::vector<int8_t> store_part;
    std::vector<Region> regions;
    std::vector<Launch> launches;
    struct StoreReq { uint32_t node; int buf; Part part; uint32_t rows = NONE; };
    std::vector<StoreReq> store_reqs;
    std::vector<int> stage[2], region[2];
    std::map<std::tuple<int, int, int, long>, int> region_key;
    std::unordered_map<uint64_t, int> store_stage;
    std::vector<uint32_t> seen_deps;
    uint32_t seen_deps_gen = 0;

    explicit State(Lowering& l) : L(l), gi(l.gi), opt(l.opt) {}
    const Node& N(uint32_t k) const { return gi.nodes[k]; }

    int new_buf(Buffer b) { L.bufs.push_back(b); return (int)L.bufs.size() - 1; }
    int arena_buf(uint32_t node, bool result) {
        return new_buf({Buffer::Arena, node, N(node).dt, N(node).shape.numel(), -1, result});
    }
    void ensure_mem(uint32_t i) {
        Op op = N(i).op;
        if (op != Op::Input && op != Op::Param && !is_launch_out(op) && holds[i] < 0) holds[i] = arena_buf(i, false);
    }

    int mem_buf(uint32_t k) {
        const Node& n = N(k);
        if (n.op != Op::Input && n.op != Op::Param) { assert(holds[k] >= 0); return holds[k]; }
        if (leaf_buf[k] >= 0) return leaf_buf[k];
        Buffer b{Buffer::Input, k, n.dt, n.shape.numel(), (int)n.i[0]};
        if (n.op == Op::Param) {
            const Param& p = gi.params[n.i[0]];
            if (!opt.allow_unbound && !p.group->dev_w)
                fail(n.site, "parameter group %s has no device store", p.group->name.c_str());
            b.kind = Buffer::ParamW, b.offset = p.group->specs[p.id].offset;
        }
        return leaf_buf[k] = new_buf(b);
    }

    int act_operand(uint32_t k) {
        if (act_buf[k] >= 0) return act_buf[k];
        uint32_t base = k;
        while (N(base).op == Op::Reshape) base = N(base).in[0];
        const Node& nb = N(base);
        if (nb.op == Op::Param) {
            if (act_buf[base] >= 0) return act_buf[k] = act_buf[base];
            const Param& p = gi.params[nb.i[0]];
            if (!opt.allow_unbound && !p.group->dev_wa)
                fail(nb.site, "parameter group %s has no Type shadow for its GEMMs", p.group->name.c_str());
            Buffer b{Buffer::ParamA, base, DType::Type, nb.shape.numel(), (int)nb.i[0]};
            b.offset = p.group->specs[p.id].offset;
            return act_buf[k] = act_buf[base] = new_buf(b);
        }
        bool same_bits = nb.dt == DType::Type;
#ifdef ROE_FP32
        same_bits = same_bits || nb.dt == DType::F32;
#endif
        if (same_bits && (nb.op == Op::Input || is_launch_out(nb.op))) return act_buf[k] = mem_buf(base);
        return act_buf[k] = new_buf({Buffer::Arena, k, DType::Type, N(k).shape.numel(), -1, false, false, true});
    }

    void sinks(uint32_t loss, const std::vector<Group*>& train, const std::vector<uint32_t>& grads_of) {
        std::vector<uint32_t> wrt;
        for (uint32_t k = 0; loss != NONE && k <= loss; k++) {
            const Node& n = N(k);
            if (n.op == Op::Param && !(n.flags & NF_FROZEN) &&
                std::find(train.begin(), train.end(), gi.params[n.i[0]].group) != train.end())
                wrt.push_back(k);
        }
        for (uint32_t k : grads_of) {
            const Node& n = N(k);
            if (n.op != Op::Input || n.dt == DType::I32 || n.dt == DType::U8)
                fail(n.site, "a gradient is asked of something that is not a float / Type input");
            if (loss != NONE && k <= loss && !(n.flags & NF_NONDIFF)) wrt.push_back(k);
        }
        Adjoints adj = loss != NONE ? backward(gi, loss, wrt) : Adjoints{};
        auto adjoint = [&](uint32_t k) { return k < adj.of.size() ? adj.of[k] : NONE; };

        struct Raw { uint32_t value; int buf; bool grad; Part part; uint32_t rows = NONE; };
        std::vector<Raw> raw;
        auto add_raw = [&](uint32_t val, Buffer b, bool grad, Part part, uint32_t rows = NONE) {
            int bi = new_buf(b);
            raw.push_back({val, bi, grad, part, rows});
            return bi;
        };
        for (uint32_t k : wrt) {
            const Node& n = N(k);
            if (n.op != Op::Param || adjoint(k) == NONE) continue;
            const Param& p = gi.params[n.i[0]];
            if (!opt.allow_unbound && (!p.group->dev_w || !p.group->dev_g))
                fail(n.site, "parameter group %s has no device store", p.group->name.c_str());
            Buffer b{Buffer::ParamG, k, DType::F32, n.shape.numel(), (int)n.i[0], false, true};
            b.offset = p.group->specs[p.id].offset;
            add_raw(adjoint(k), b, true, MAIN);
        }
        for (uint32_t k : grads_of) {
            uint32_t d = adjoint(k);
            if (d == NONE) d = expand(gi, konst(gi, 0.0, N(k).site), N(k).shape, N(k).site);
            L.input_grads.push_back({k, add_raw(d, {Buffer::Arena, k, DType::F32, N(k).shape.numel(), -1, true, true}, true, MAIN)});
        }
        for (const Named& o : gi.outputs) {
            uint32_t v = N(o.node).in[0];
            DType odt = (N(v).op == Op::ExternOut || N(v).op == Op::Input || N(v).dt == DType::I32 || N(v).dt == DType::U8)
                            ? N(v).dt : DType::F32;
            L.outputs.push_back({o.name, add_raw(v, {Buffer::Arena, v, odt, N(v).shape.numel(), -1, true}, false, MAIN)});
        }
        for (uint32_t k : gi.stores) {
            const Node& n = N(k);
            add_raw(n.in[0], {Buffer::Input, n.in[2], DType::F32, N(n.in[2]).shape.numel(), (int)N(n.in[2]).i[0]}, false, MAIN, n.in[1]);
        }
        for (const Named& l : gi.logs) {
            int bi = add_raw(N(l.node).in[0], {Buffer::Arena, N(l.node).in[0], DType::F32, 1, -1, true}, false, LOG);
            L.log_bufs.push_back(bi), L.log_names.push_back(l.name);
        }

        std::vector<uint32_t> roots;
        std::vector<int> raw_refs(gi.nodes.size(), 0);
        for (const Raw& r : raw) roots.push_back(r.value), raw_refs[r.value]++;
        count_users(gi, live_from(gi, roots), users);

        struct Term { uint32_t node; int buf; Part part; bool launch; uint32_t rows = NONE; };
        std::vector<Term> terms;
        for (const Raw& r : raw) {
            if (!r.grad || opt.unfused) { terms.push_back({r.value, r.buf, r.part, false, r.rows}); continue; }
            Shape to = N(r.value).shape;
            std::vector<uint32_t> leaves;
            auto split = [&](auto& self, uint32_t d, bool top) -> void {
                const Node& n = N(d);
                bool own = top ? (users[d] == 0 && raw_refs[d] == 1) : (users[d] == 1 && raw_refs[d] == 0);
                if (own && n.op == Op::Add && same_shape(N(n.in[0]).shape, n.shape) && same_shape(N(n.in[1]).shape, n.shape))
                    self(self, n.in[0], false), self(self, n.in[1], false);
                else if (own && n.op == Op::Reshape) self(self, n.in[0], false);
                else leaves.push_back(d);
            };
            split(split, r.value, true);
            uint32_t rest = NONE;
            for (uint32_t t : leaves) {
                Op op = N(t).op;
                bool can_acc = op == Op::SumRows || op == Op::GemmDw || op == Op::Bmm ||
                               op == Op::EmbedGrad || op == Op::ScanRev;
                bool sole = t == r.value ? (users[t] == 0 && raw_refs[t] == 1) : (users[t] == 1 && raw_refs[t] == 0);
                if (can_acc && sole) { terms.push_back({t, r.buf, r.part, true}); continue; }
                uint32_t v = reshape(gi, t, to, N(t).site);
                rest = rest == NONE ? v : binary(gi, Op::Add, rest, v, N(t).site);
            }
            if (rest != NONE) terms.push_back({rest, r.buf, r.part, false});
        }

        std::vector<uint32_t> main_roots, log_roots;
        for (const Term& t : terms) (t.part == MAIN ? main_roots : log_roots).push_back(t.node);
        live_main = live_from(gi, main_roots), live_log = live_from(gi, log_roots);
        size_t nn = gi.nodes.size();
        std::vector<char> all(nn);
        for (size_t k = 0; k < nn; k++) all[k] = live_main[k] || live_log[k];
        count_users(gi, all, users);
        holds.assign(nn, -1), dest.assign(nn, -1), store_part.assign(nn, -1), leaf_buf.assign(nn, -1), act_buf.assign(nn, -1);
        stage[0].assign(nn, -1), stage[1].assign(nn, -1), region[0].assign(nn, -1), region[1].assign(nn, -1);
        auto non_leaf = [](Op op) { return op != Op::Input && op != Op::Param && op != Op::Const && op != Op::Iota; };
        for (const Term& t : terms) L.bufs[t.buf].terms++;
        for (const Term& t : terms) {
            Op op = N(t.node).op;
            if (t.launch) dest[t.node] = t.buf;
            else if (t.rows == NONE && L.bufs[t.buf].terms == 1 && holds[t.node] < 0 && non_leaf(op) &&
                     op != Op::Linear && op != Op::GemmDx) {
                holds[t.node] = t.buf;
                if (is_launch_out(op)) dest[t.node] = t.buf;
                else store_reqs.push_back({t.node, t.buf, t.part});
            } else {
                store_reqs.push_back({t.node, t.buf, t.part, t.rows});
            }
        }
        for (size_t k = 0; k < nn; k++) {
            if (!all[k]) continue;
            Op op = N(k).op;
            if (is_launch_out(op) && dest[k] < 0) holds[k] = dest[k] = arena_buf((uint32_t)k, false);
            else if (opt.unfused && holds[k] < 0 && non_leaf(op) && !is_launch_out(op) && op != Op::Extern &&
                     info(op).kind != OpKind::Sink) {
                holds[k] = arena_buf((uint32_t)k, false);
                store_reqs.push_back({(uint32_t)k, holds[k], live_main[k] ? MAIN : LOG});
            }
        }
    }

    void deps(uint32_t root, bool from_inputs, std::vector<Dep>& out) {
        if (seen_deps.size() < gi.nodes.size()) seen_deps.assign(gi.nodes.size(), 0);
        uint32_t gen = ++seen_deps_gen;
        auto walk = [&](auto& self, uint32_t m, bool sr, bool is_root) -> void {
            uint32_t& entry = seen_deps[m];
            if ((entry >> 2) != gen) entry = gen << 2;
            uint32_t bit = sr ? 1u : 2u;
            if (entry & bit) return;
            entry |= bit;
            const Node& n = N(m);
            if (n.op == Op::Const || n.op == Op::Iota) return;
            bool is_red = is_reduce(n.op);
            bool inline_node = !is_red && !is_launch_out(n.op) && n.op != Op::Input && n.op != Op::Param;
            if (!(is_root && (from_inputs || inline_node))) {
                if (!inline_node) { out.push_back({m, sr, !is_red || opt.unfused}); return; }
                if (opt.unfused) { out.push_back({m, sr, true}); return; }
            }
            bool rows = is_root && n.op == Op::SumRows;
            for (int j = 0; j < 3; j++)
                if (n.in[j] != NONE) self(self, n.in[j], rows || (sr && same_row(gi, n, j)), false);
            if (n.op == Op::ScanPrev)
                for (uint32_t i : {gi.seq.env.id_, gi.seq.done.id_, gi.seq.trunc.id_}) self(self, i, false, false);
        };
        walk(walk, root, true, true);
    }

    int region_for(Part p, int R, int st, uint32_t anchor, RegionKind kind = RegionKind::Row) {
        bool own = opt.unfused || kind != RegionKind::Row;
        auto key = own ? std::make_tuple((int)p, -1, (int)kind, (long)anchor) : std::make_tuple((int)p, R, st, -1L);
        auto it = region_key.find(key);
        if (it != region_key.end()) {
            regions[it->second].first_node = std::min(regions[it->second].first_node, anchor);
            return it->second;
        }
        Region rg;
        rg.kind = kind, rg.part = p, rg.stage = st, rg.R = R, rg.first_node = anchor;
        regions.push_back(rg);
        return region_key[key] = (int)regions.size() - 1;
    }

    int finish_region(uint32_t k, Part p, int R, int s, RegionKind kind) {
        stage[p][k] = s;
        int rg = region_for(p, R, s, k, kind);
        region[p][k] = rg;
        regions[rg].node = k;
        return rg;
    }

    void must_store(uint32_t r, Part p) {
        if (store_part[r] == MAIN || store_part[r] == (int8_t)p) return;
        stage_red(r, p);
        if (holds[r] < 0) holds[r] = arena_buf(r, false);
        store_part[r] = (int8_t)p;
        regions[region[p][r]].stores.push_back({r, holds[r]});
    }

    int ready(uint32_t k, Part p) {
        const Node& n = N(k);
        switch (n.op) {
        case Op::Input: case Op::Param: return 0;
        case Op::SumRows: return stage_partial(k, live_main[k] ? MAIN : LOG) + 1;
        case Op::Linear: case Op::GemmDx: case Op::GemmDw: return stage_gemm_or_bmm(k, RegionKind::Gemm) + 1;
        case Op::Bmm: return stage_gemm_or_bmm(k, RegionKind::Bmm) + 1;
        case Op::EmbedGrad: return stage_mem_op(k, RegionKind::Segment, false, "embed_grad: a constant operand") + 1;
        case Op::ExternOut: return stage_extern(n.in[0]) + 1;
        case Op::Scan: case Op::ScanRev: return stage_mem_op(k, RegionKind::Scan, true,
                                                              "a scan operand is a constant: broadcast it to the state's shape") + 1;
        case Op::Sum: case Op::ReduceMax: case Op::ArgMax: {
            Part q = store_part[k] >= 0 ? (Part)store_part[k] : p;
            must_store(k, q);
            return stage_red(k, (Part)store_part[k]) + 1;
        }
        default: return stage_store(k, mem_buf(k), store_part[k] >= 0 ? (Part)store_part[k] : p) + 1;
        }
    }

    int stage_anchor(const std::vector<Dep>& ds, Part p, int R) {
        struct Red { uint32_t node; bool cross; };
        std::vector<Red> reds;
        int s = 0;
        for (const Dep& d : ds) {
            if (d.mem) { s = std::max(s, ready(d.node, p)); continue; }
            if (p == LOG && store_part[d.node] == MAIN) { s = std::max(s, stage_red(d.node, MAIN) + 1); continue; }
            int sb = stage_red(d.node, p);
            bool cross = N(d.node).shape.d[0] != R || !d.same_row;
            s = std::max(s, sb + (cross ? 1 : 0));
            reds.push_back({d.node, cross});
        }
        for (const Red& r : reds)
            if (r.cross || stage[p][r.node] != s) must_store(r.node, p);
        return s;
    }

    int stage_row(uint32_t x, Part p, int R, bool from_inputs, bool record, int& rg_out) {
        std::vector<Dep> ds;
        deps(x, from_inputs, ds);
        int s = stage_anchor(ds, p, R);
        rg_out = region_for(p, R, s, x);
        if (record) stage[p][x] = s, region[p][x] = rg_out;
        return s;
    }

    int stage_red(uint32_t r, Part p) {
        if (stage[p][r] >= 0) return stage[p][r];
        int rg = -1, s = stage_row(r, p, N(r).shape.d[0], true, true, rg);
        regions[rg].reduces.push_back(r);
        return s;
    }

    int stage_store(uint32_t v, int buf, Part p, uint32_t rows = NONE) {
        uint64_t key = ((uint64_t)v << 32) | (uint32_t)buf;
        auto it = store_stage.find(key);
        if (it != store_stage.end()) return it->second;
        int rg = -1, s = is_reduce(N(v).op) ? stage_red(v, p) : stage_row(v, p, N(v).shape.d[0], false, false, rg);
        if (is_reduce(N(v).op)) rg = region[p][v];
        if (holds[v] == buf && store_part[v] < 0) store_part[v] = (int8_t)p;
        regions[rg].stores.push_back({v, buf, false, rows});
        return store_stage[key] = s;
    }

    int stage_partial(uint32_t sr, Part p) {
        if (stage[p][sr] >= 0) return stage[p][sr];
        int rg = -1, s = stage_row(sr, p, N(N(sr).in[0]).shape.d[0], true, true, rg);
        Region& g = regions[rg];
        int d = dest[sr];
        for (PartialSet& ps : g.partials)
            if (ps.buf == d && L.bufs[d].sink) { ps.sums.push_back(sr); return s; }
        g.partials.push_back({{sr}, d});
        return s;
    }

    int stage_gemm_or_bmm(uint32_t k, RegionKind kind) {
        Part p = live_main[k] ? MAIN : LOG;
        if (stage[p][k] >= 0) return stage[p][k];
        const Node& n = N(k);
        int s = std::max(ready_act(n.in[0], p), ready_act(n.in[1], p));
        finish_region(k, p, n.shape.d[0], s, kind);
        return s;
    }

    int stage_mem_op(uint32_t k, RegionKind kind, bool need_buf, const char* err) {
        Part p = live_main[k] ? MAIN : LOG;
        if (stage[p][k] >= 0) return stage[p][k];
        int s = 0;
        for (uint32_t i : node_inputs(gi, N(k))) {
            const Node& ni = N(i);
            if (ni.op == Op::Const || ni.op == Op::Iota) fail(kind == RegionKind::Scan ? ni.site : N(k).site, "%s", err);
            ensure_mem(i);
            if (need_buf) mem_buf(i);
            s = std::max(s, ready(i, p));
        }
        finish_region(k, p, N(k).shape.d[0], s, kind);
        return s;
    }

    int stage_extern(uint32_t k) {
        Part p = live_main[k] ? MAIN : LOG;
        if (stage[p][k] >= 0) return stage[p][k];
        const Node& n = N(k);
        const ExternCall& call = gi.externs[n.i[0]];
        int s = 0;
        for (size_t j = 0; j < call.inputs.size(); j++) {
            uint32_t i = call.inputs[j];
            if (N(i).op == Op::Const || N(i).op == Op::Iota)
                fail(n.site, "extern %s: a constant input (pass it as a graph input)", call.op.name.c_str());
            if ((call.op.act_mask >> j) & 1u) { s = std::max(s, ready_act(i, p)); continue; }
            ensure_mem(i);
            s = std::max(s, ready(i, p));
        }
        if (!call.op.launch)
            for (uint32_t o : extern_outputs(gi, k))
                if (dest[o] < 0) holds[o] = dest[o] = arena_buf(o, false);
        int rg = finish_region(k, p, 1, s, RegionKind::Extern);
        if (call.op.scratch_bytes > 0)
            regions[rg].scratch_buf = new_buf({Buffer::Arena, NONE, DType::U8, call.op.scratch_bytes});
        return s;
    }

    int ready_act(uint32_t k, Part p) {
        int b = act_operand(k);
        uint32_t base = k;
        while (N(base).op == Op::Reshape) base = N(base).in[0];
        if (N(base).op == Op::Param) return 0;
        return L.bufs[b].act ? stage_store(k, b, p) + 1 : ready(base, p);
    }

    void partition() {
        for (Part p : {MAIN, LOG}) {
            const std::vector<char>& live = p == MAIN ? live_main : live_log;
            for (const StoreReq& s : store_reqs)
                if (s.part == p) stage_store(s.node, s.buf, p, s.rows);
            for (size_t k = 0; k < gi.nodes.size(); k++) {
                if (!live[k] || (p == LOG && live_main[k])) continue;
                Op op = N(k).op;
                if (op == Op::Extern) stage_extern((uint32_t)k);
                else if (is_launch_out(op) && op != Op::ExternOut) ready((uint32_t)k, p);
            }
        }
    }

    void rematerialize() {
        for (Region& g : regions) {
            if (g.kind != RegionKind::Row) continue;
            dedup_sorted(g.reduces);
            std::stable_sort(g.stores.begin(), g.stores.end(),
                             [](const Store& a, const Store& b) { return a.node != b.node ? a.node < b.node : a.buf < b.buf; });
            g.stores.erase(std::unique(g.stores.begin(), g.stores.end(),
                                       [](const Store& a, const Store& b) { return a.node == b.node && a.buf == b.buf; }),
                           g.stores.end());
            long col = 0;
            for (PartialSet& ps : g.partials) ps.col0 = col, ps.cols = row_elems(N(N(ps.sums[0]).in[0]).shape), col += ps.cols;
            g.part_cols = col;
        }
    }

    void assign_precision() {
        std::vector<char> extern_f32(L.bufs.size(), 0);
        for (const Region& rg : regions) {
            if (rg.kind != RegionKind::Extern) continue;
            const ExternCall& call = gi.externs[N(rg.node).i[0]];
            for (size_t j = 0; j < call.inputs.size(); j++)
                if (!((call.op.act_mask >> j) & 1u)) {
                    int bi = holds[call.inputs[j]];
                    if (bi >= 0 && (size_t)bi < extern_f32.size()) extern_f32[bi] = 1;
                }
        }
        for (size_t bi = 0; bi < L.bufs.size(); bi++) {
            Buffer& b = L.bufs[bi];
            if (b.kind != Buffer::Arena) continue;
            if (b.act) b.dt = DType::Type;
            else if (b.sink) b.dt = DType::F32;
            else if (b.node != NONE) {
                const Node& n = N(b.node);
                if (n.op == Op::Linear || n.op == Op::GemmDx) {
                    if (extern_f32[bi])
                        fail(n.site, "extern op reads Linear/GemmDx as f32; set its act_mask bit to read Type");
                    b.dt = DType::Type;
                } else if (n.op == Op::ExternOut || n.dt == DType::I32 || n.dt == DType::U8) {
                    b.dt = n.dt;
                } else if (b.result || extern_f32[bi]) {
                    b.dt = DType::F32;
                } else {
                    b.dt = DType::Type;
                }
            }
        }
        for (int bi : L.log_bufs) L.bufs[bi].dt = DType::F32;
    }

    void order_launches() {
        std::vector<int> order(regions.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const Region &x = regions[a], &y = regions[b];
            return std::tie(x.stage, x.part, x.first_node) < std::tie(y.stage, y.part, y.first_node);
        });
        int maxs = 0;
        for (const Region& r : regions) maxs = std::max(maxs, r.stage);
        for (int s = 0; s <= maxs; s++) {
            for (int r : order)
                if (regions[r].stage == s) launches.push_back({r, false});
            for (int p : {LOG, MAIN})
                for (int r : order)
                    if (regions[r].stage == s && regions[r].part == p && regions[r].kind == RegionKind::Row && !regions[r].partials.empty())
                        launches.push_back({r, true});
        }
        std::vector<char> written(L.bufs.size(), 0);
        auto write = [&](int b) {
            bool acc = written[b];
            assert(!acc || L.bufs[b].sink);
            written[b] = 1;
            return acc;
        };
        for (const Launch& l : launches) {
            Region& g = regions[l.region];
            if (!l.fold)
                for (Store& s : g.stores) s.acc = write(s.buf);
            if (g.kind != RegionKind::Row && g.kind != RegionKind::Extern) g.acc = write(dest[g.node]);
            if (l.fold)
                for (PartialSet& ps : g.partials) ps.acc = write(ps.buf);
        }
    }

    void schedule() {
        for (Region& g : regions) {
            if (g.kind != RegionKind::Row) continue;
            long lane = 1;
            for (uint32_t r : g.reduces) {
                const Node& n = N(r);
                lane = std::max(lane, lane_reduce(gi, n) ? (long)N(n.in[0]).shape.d[n.i[0]] : row_elems(n.shape));
            }
            for (const Store& s : g.stores) {
                long re = row_elems(N(s.node).shape);
                lane = std::max(lane, g.reduces.empty() ? re : std::min(re, 4L * 32));
            }
            bool vec = false;
            for (const PartialSet& ps : g.partials) lane = std::max(lane, ps.cols), vec = vec || ps.cols > 1;
            long t_raw = std::min(std::max(lane / 4, 1L), (long)kBlock);
            int T = 1;
            while (T * 2 <= t_raw) T *= 2;
            if (vec) {
                T = std::min(T, 32);
                for (const PartialSet& ps : g.partials)
                    while (ps.cols > (long)kPartialRegs * T && T < kBlock) T *= 2;
            }
            while ((long)(kBlock / T) * g.part_cols * 4 > kPartialSmem && T < kBlock) T *= 2;
            auto blocks = [&](int r) { return (g.R + r - 1) / r; };
            int G = kBlock / T, rpb = G;
            if (g.partials.empty()) {
                while (opt.cus > 0 && G > 1 && G * T > 32 && blocks(G) < 2 * opt.cus) G /= 2;
                rpb = G;
            } else {
                rpb = std::max(G, std::min(kRowTile, ((g.R + G - 1) / G) * G));
                long want = (long)kRowBlocksPerMp * opt.cus;
                while (opt.cus > 0 && blocks(rpb) < want) {
                    if (rpb > G) rpb /= 2;
                    else if (G > 1 && G * T > 32) G /= 2, rpb = G;
                    else break;
                }
            }
            g.threads = T, g.block = G * T, g.rows_per_block = rpb;
            g.blocks = (g.R + g.rows_per_block - 1) / g.rows_per_block;
            if (!g.partials.empty()) g.part_buf = new_buf({Buffer::Arena, NONE, DType::F32, (long)g.blocks * g.part_cols});
        }
    }
};

Lowering::Lowering(GraphImpl& g, LowerOpts o) : gi(g), opt(o), st_(std::make_unique<State>(*this)) {}
Lowering::~Lowering() = default;

void Lowering::lower(uint32_t loss, const std::vector<Group*>& train, const std::vector<uint32_t>& grads_of) {
    st_->sinks(loss, train, grads_of);
    st_->partition();
    st_->rematerialize();
    st_->schedule();
    st_->assign_precision();
    st_->order_launches();
}

void plan_buffers(Lowering& L, const std::vector<LaunchUse>& use) {
    const long A = 256;
    auto up = [&](long x) { return (x + A - 1) / A * A; };
    std::vector<Buffer>& B = L.bufs;
    for (Buffer& b : B) b.first = b.last = -1;
    for (size_t l = 0; l < use.size(); l++) {
        for (int w : use[l].writes) {
            if (B[w].first < 0) B[w].first = (int)l;
            B[w].last = std::max(B[w].last, (int)l);
        }
        for (int r : use[l].reads) {
            assert(!(B[r].kind == Buffer::Arena && !B[r].result && (B[r].first < 0 || B[r].first > (int)l)));
            B[r].last = std::max(B[r].last, (int)l);
        }
    }
    long off = 0;
    for (int bi : L.log_bufs) B[bi].offset = off, off += 4;
    off = up(off);
    for (Buffer& b : B)
        if (b.kind == Buffer::Arena && b.result && b.offset < 0) b.offset = off, off = up(off + b.bytes());
    long base = off;
    std::vector<int> tmp, placed;
    for (size_t i = 0; i < B.size(); i++)
        if (B[i].kind == Buffer::Arena && !B[i].result && B[i].first >= 0) tmp.push_back((int)i);
    std::sort(tmp.begin(), tmp.end(), [&](int a, int b) {
        if (B[a].bytes() != B[b].bytes()) return B[a].bytes() > B[b].bytes();
        return B[a].first != B[b].first ? B[a].first < B[b].first : a < b;
    });
    long end = base;
    for (int i : tmp) {
        long o = base, sz = up(B[i].bytes());
        for (bool moved = true; moved;) {
            moved = false;
            for (int j : placed) {
                if (B[i].first <= B[j].last && B[j].first <= B[i].last &&
                    o < B[j].offset + up(B[j].bytes()) && B[j].offset < o + sz)
                    o = B[j].offset + up(B[j].bytes()), moved = true;
            }
        }
        B[i].offset = o, placed.push_back(i), end = std::max(end, o + sz);
    }
    L.arena_bytes = std::max(end, A);
    for (size_t l = 0; l < use.size(); l++) {
        std::vector<int> all = use[l].reads;
        all.insert(all.end(), use[l].writes.begin(), use[l].writes.end());
        dedup_sorted(all);
        for (size_t a = 0; a < all.size(); a++)
            for (size_t b = a + 1; b < all.size(); b++) {
                const Buffer &x = B[all[a]], &y = B[all[b]];
                if (x.kind != Buffer::Arena || y.kind != Buffer::Arena || x.offset < 0 || y.offset < 0) continue;
                assert(!(x.offset < y.offset + y.bytes() && y.offset < x.offset + x.bytes()));
            }
    }
}

// ------------------------------------------------------------------ Codegen
std::string rtc_prelude() {
    std::string s = "typedef unsigned int u32;\n#define AD_NONE 0x7fffffff\n";
#ifdef ROE_FP32
    s += "typedef float Type;\n"
         "__device__ __forceinline__ float type2f(Type x) { return x; }\n"
         "__device__ __forceinline__ Type f2type(float x) { return x; }\n";
#else
    s += "typedef unsigned short Type;\n"
         "__device__ __forceinline__ float type2f(Type x) { return __uint_as_float((u32)x << 16); }\n"
         "__device__ __forceinline__ Type f2type(float f) {\n"
         "    u32 u = __float_as_uint(f);\n"
         "    if ((u & 0x7fffffffu) > 0x7f800000u) return (Type)((u >> 16) | 0x40);\n"
         "    return (Type)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n"
         "}\n";
#endif
    s += R"(#ifdef __CUDACC__
#define AD_SHFL_XOR(v, o) __shfl_xor_sync(0xffffffffu, v, o, 32)
#define AD_SHFL_UP(v, o) __shfl_up_sync(0xffffffffu, v, o, 32)
#define AD_SYNC_WARP() __syncwarp()
#else
#define AD_SHFL_XOR(v, o) __shfl_xor(v, o, 32)
#define AD_SHFL_UP(v, o) __shfl_up(v, o, 32)
#define AD_SYNC_WARP() __builtin_amdgcn_wave_barrier()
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
        if (tab[m] <= x) a = m; else b = m;
    }
    float t = (x - tab[a]) / fmaxf(tab[b] - tab[a], 1e-30f);
    return lo + (a + t) * ((hi - lo) / (n - 1));
}
#define AD_WARP_SHFL(T, ...) _Pragma("unroll") for (int o = (T < 32 ? T : 32) / 2; o > 0; o >>= 1) { __VA_ARGS__; }
#define AD_GROUP_EXCHANGE(T, scr, store_expr, init_expr, step_expr) \
    if constexpr (T > 32) {                                         \
        __syncthreads();                                            \
        if ((threadIdx.x & 31) == 0) { const int w = threadIdx.x >> 5; store_expr; } \
        __syncthreads();                                            \
        const int w0 = (threadIdx.x / T) * (T / 32);                \
        init_expr;                                                  \
        _Pragma("unroll") for (int k = 1; k < T / 32; k++) { step_expr; } \
    }
template <int T>
__device__ __forceinline__ float ad_gsum(float v, float* scr) {
    AD_WARP_SHFL(T, v += AD_SHFL_XOR(v, o))
    AD_GROUP_EXCHANGE(T, scr, scr[w] = v, v = scr[w0], v += scr[w0 + k])
    return v;
}
template <int T>
__device__ __forceinline__ float ad_gmaxv(float v, float* scr) {
    AD_WARP_SHFL(T, float ov = AD_SHFL_XOR(v, o); v = ov > v ? ov : v)
    AD_GROUP_EXCHANGE(T, scr, scr[w] = v, v = scr[w0], v = scr[w0 + k] > v ? scr[w0 + k] : v)
    return v;
}
template <int T>
__device__ __forceinline__ void ad_gmax(float& v, int& j, float* scr, int* scrj) {
    AD_WARP_SHFL(T, float ov = AD_SHFL_XOR(v, o); int oj = AD_SHFL_XOR(j, o); if (ov > v || (ov == v && oj < j)) v = ov, j = oj)
    AD_GROUP_EXCHANGE(T, scr, (scr[w] = v, scrj[w] = j), (v = scr[w0], j = scrj[w0]),
                      if (scr[w0 + k] > v || (scr[w0 + k] == v && scrj[w0 + k] < j)) (v = scr[w0 + k], j = scrj[w0 + k]))
}
)";
    return s;
}

static void strides(Shape s, long st[kMaxRank]) {
    long acc = 1;
    for (int a = s.rank - 1; a >= 0; a--) st[a] = acc, acc *= s.d[a];
}

static std::string flit(double v) {
    float f = (float)v;
    if (std::isinf(f)) return f > 0 ? "__int_as_float(0x7f800000)" : "__int_as_float(0xff800000)";
    if (std::isnan(f)) return "__int_as_float(0x7fc00000)";
    std::string s = strf("%af", (double)f);
    return f < 0 ? "(" + s + ")" : s;
}

static int add_karg(Kernel& k, int b, bool w) {
    auto it = std::find(k.args.begin(), k.args.end(), b);
    if (it == k.args.end()) k.args.push_back(b), k.written.push_back(w);
    else k.written[it - k.args.begin()] |= w;
    (w ? k.use.writes : k.use.reads).push_back(b);
    return b;
}

static std::string bmm_batch_off(const int* x) {
    return strf("((%s) * %d + (%s)) * %ld", x[0] == 1 ? "0" : "z0", x[1], x[1] == 1 ? "0" : "z1", (long)x[2] * x[3]);
}

// ------------------------------------------------------------ row kernels
static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
static inline uint64_t hash_words(uint64_t seed, const long* v, int n) {
    uint64_t h = mix64(seed);
    for (int i = 0; i < n; i++) h = mix64(h ^ (uint64_t)v[i]);
    return h;
}

struct Ix {
    uint32_t id = 0;
    long c = 0;
    int lvl = 0;
    bool lit = true;
    bool is_r() const { return !lit && id == 1; }
    bool is_e() const { return !lit && id == 2; }
};

struct IxNode {
    enum Kind : uint8_t { Var, Add, Mul, Div, Mod } kind = Var;
    bool a_lit = false, b_lit = false;
    long a_val = 0, b_val = 0;
    bool operator==(const IxNode& o) const {
        return kind == o.kind && a_lit == o.a_lit && b_lit == o.b_lit && a_val == o.a_val && b_val == o.b_val;
    }
};
struct IxNodeHash {
    size_t operator()(const IxNode& k) const {
        long v[2] = {k.a_val, k.b_val};
        return (size_t)hash_words(((uint64_t)k.kind << 2) | ((uint64_t)k.a_lit << 1) | (uint64_t)k.b_lit, v, 2);
    }
};

struct Val {
    std::string e;
    int id = -1, lvl = 0;
    bool i32 = false;
    uint64_t key = 0;
};

struct ValKey {
    uint32_t node = 0;
    uint8_t rank = 0, lit_mask = 0;
    long vals[kMaxRank]{};
    bool operator==(const ValKey& o) const {
        return node == o.node && rank == o.rank && lit_mask == o.lit_mask && std::equal(vals, vals + rank, o.vals);
    }
};
struct ValKeyHash {
    size_t operator()(const ValKey& k) const {
        return (size_t)hash_words(((uint64_t)k.node << 16) | ((uint64_t)k.rank << 8) | k.lit_mask, k.vals, k.rank);
    }
};

static std::vector<Ix> bcast_idx(Shape x, Shape o, const std::vector<Ix>& idx) {
    int off = o.rank - x.rank;
    std::vector<Ix> r(x.rank);
    for (int a = 0; a < x.rank; a++) r[a] = x.d[a] == 1 ? Ix{0, 0, 0, true} : idx[a + off];
    return r;
}

struct RowGen {
    Lowering::State& S;
    Lowering& L;
    const Region& g;
    std::string out, shared;
    int T, G, depth = 0, nv = 0, scr_n = 0, scrj_n = 0;
    std::vector<std::string> code[3];
    int stmt_cnt[3] = {0, 0, 0};
    std::unordered_map<ValKey, Val, ValKeyHash> memo[3];
    std::vector<ValKey> memo_added[3];
    std::vector<IxNode> ix_nodes;
    std::vector<std::string> ix_strs;
    std::unordered_map<IxNode, uint32_t, IxNodeHash> ix_tab;
    std::map<int, std::pair<bool, bool>> args;
    std::map<uint32_t, int> kind;
    bool block_sync = false, warp_sync = false, dry = false;
    std::vector<uint32_t> caches;
    std::set<uint32_t> cready, cshared, creg_used;
    long trip[3] = {1, 1, 1};
    double work = 0;
    std::map<uint32_t, double> evals;
    std::vector<uint32_t> cone_seen;
    uint32_t cone_gen = 0;

    RowGen(Lowering::State& st, const Region& r) : S(st), L(st.L), g(r), T(r.threads), G(r.block / r.threads) {
        ix_nodes.push_back({});
        for (int v : {-1, -2, -3}) ix_nodes.push_back({IxNode::Var, false, false, v, 0});
    }

    static Ix ixc(long c) { return {0, c, 0, true}; }
    static Ix ix_r() { return {1, 0, 0, false}; }
    static Ix ix_e() { return {2, 0, 1, false}; }
    static Ix ix_j() { return {3, 0, 2, false}; }
    Ix ix_var(int var_id, int lvl) {
        ix_nodes.push_back({IxNode::Var, false, false, var_id, 0});
        return {(uint32_t)ix_nodes.size() - 1, 0, lvl, false};
    }
    Ix ix_bin(IxNode::Kind kind, const Ix& a, const Ix& b, int lvl) {
        IxNode k{kind, a.lit, b.lit, a.lit ? a.c : (long)a.id, b.lit ? b.c : (long)b.id};
        auto it = ix_tab.find(k);
        if (it != ix_tab.end()) return {it->second, 0, lvl, false};
        uint32_t id = (uint32_t)ix_nodes.size();
        ix_nodes.push_back(k);
        ix_tab.emplace(k, id);
        return {id, 0, lvl, false};
    }
    Ix ix_add(const Ix& a, const Ix& b) {
        if (a.lit && b.lit) return ixc(a.c + b.c);
        if (a.lit && a.c == 0) return b;
        if (b.lit && b.c == 0) return a;
        return ix_bin(IxNode::Add, a, b, std::max(a.lvl, b.lvl));
    }
    Ix ix_mul(const Ix& a, long c) { return (a.lit || c == 0) ? ixc(a.lit ? a.c * c : 0) : (c == 1 ? a : ix_bin(IxNode::Mul, a, ixc(c), a.lvl)); }
    Ix ix_div(const Ix& a, long c) { return a.lit ? ixc(a.c / c) : (c == 1 ? a : ix_bin(IxNode::Div, a, ixc(c), a.lvl)); }
    Ix ix_mod(const Ix& a, long c) { return c == 1 ? ixc(0) : (a.lit ? ixc(a.c % c) : ix_bin(IxNode::Mod, a, ixc(c), a.lvl)); }

    std::string ix_str(const Ix& x) {
        if (x.lit) return std::to_string(x.c);
        if (ix_strs.size() < ix_nodes.size()) ix_strs.resize(ix_nodes.size());
        if (!ix_strs[x.id].empty()) return ix_strs[x.id];
        const IxNode& n = ix_nodes[x.id];
        if (n.kind == IxNode::Var)
            return ix_strs[x.id] = n.a_val == -1 ? "r" : n.a_val == -2 ? "e" : n.a_val == -3 ? "j" : "v" + std::to_string(n.a_val);
        auto term = [&](bool is_lit, long v) { return is_lit ? std::to_string(v) : ix_str(Ix{(uint32_t)v, 0, 0, false}); };
        const char* op = n.kind == IxNode::Add ? "+" : n.kind == IxNode::Mul ? "*" : n.kind == IxNode::Div ? "/" : "%";
        return ix_strs[x.id] = "(" + term(n.a_lit, n.a_val) + " " + op + " " + term(n.b_lit, n.b_val) + ")";
    }
    Ix flatten(const std::vector<Ix>& idx, Shape s, int from) {
        long st[kMaxRank];
        strides(s, st);
        Ix f = ixc(0);
        for (int a = from; a < s.rank; a++) f = ix_add(f, ix_mul(idx[a], st[a]));
        return f;
    }
    void decompose(const Ix& flat, Shape s, int from, long bound, std::vector<Ix>& idx) {
        long st[kMaxRank];
        strides(s, st);
        idx.resize(s.rank);
        for (int a = from; a < s.rank; a++) {
            if (s.d[a] == 1) { idx[a] = ixc(0); continue; }
            Ix q = ix_div(flat, st[a]);
            idx[a] = bound <= st[a] * s.d[a] ? q : ix_mod(q, s.d[a]);
        }
    }

    std::string bufp(int b, bool write) {
        auto& a = args[b];
        (write ? a.second : a.first) = true;
        return "b" + std::to_string(b);
    }

    template <class F>
    Val emit_f(int lvl, bool i32, bool is_mem_load, int op_cost, F&& make_expr) {
        int id = nv++;
        stmt_cnt[lvl]++;
        if (dry) {
            work += trip[lvl] * (double)(op_cost + (is_mem_load ? 1 : 0));
            return {"", id, lvl, i32, (uint64_t)id + 1};
        }
        std::string vn = "v" + std::to_string(id);
        code[lvl].push_back(strf("const %s %s = %s;", i32 ? "int" : "float", vn.c_str(), make_expr().c_str()));
        return {std::move(vn), id, lvl, i32, (uint64_t)id + 1};
    }

    template <class CondFn>
    Val emit_if_else(int cond_lvl, bool out_i32, CondFn&& cond_fn,
                     bool has_sa, const std::vector<std::string>& sa, const Val& a,
                     bool has_sb, const std::vector<std::string>& sb, const Val& b) {
        if (!has_sa && !has_sb) {
            return emit_f(std::max({cond_lvl, a.lvl, b.lvl}), out_i32, false, 1,
                          [&] { return strf("(%s ? %s : %s)", cond_fn().c_str(), a.e.c_str(), b.e.c_str()); });
        }
        int id = nv++;
        stmt_cnt[depth]++;
        if (dry) return {"", id, depth, out_i32, (uint64_t)id + 1};
        std::string vn = "v" + std::to_string(id);
        code[depth].push_back(strf("%s %s;\nif (%s) {\n%s%s = %s;\n} else {\n%s%s = %s;\n}", out_i32 ? "int" : "float",
                                   vn.c_str(), cond_fn().c_str(), join_lines(sa).c_str(), vn.c_str(), a.e.c_str(),
                                   join_lines(sb).c_str(), vn.c_str(), b.e.c_str()));
        return {std::move(vn), id, depth, out_i32, (uint64_t)id + 1};
    }

    Ix pin(const Ix& i) { return i.lit ? i : ix_var(emit_f(i.lvl, true, false, 1, [&] { return ix_str(i); }).id, i.lvl); }
    void open(int lvl) { depth = lvl; code[lvl].clear(), stmt_cnt[lvl] = 0, memo[lvl].clear(), memo_added[lvl].clear(); }
    std::string close(int lvl) {
        std::string s = dry ? std::string() : join_lines(code[lvl]);
        open(lvl);
        depth = lvl - 1;
        if (lvl == 1) flush_row();
        return s;
    }
    void flush_row() {
        if (!dry) out += join_lines(code[0]);
        code[0].clear();
    }
    std::string lane_head(long n) const {
        long q = (n + T - 1) / T;
        return (q <= 64 ? "#pragma unroll\n" : "") +
               strf("for (int q = 0; q < %ld; q++) {\nconst int e = t + q * %d;\n", q, T) +
               (n % T ? strf("if (e < %ld) {\n", n) : "");
    }
    std::string lane_loop(long n, const std::string& body) const {
        return lane_head(n) + body + (n % T ? "}\n}\n" : "}\n");
    }

    template <class F>
    Val memo_or(const ValKey& key, bool use_memo, F&& build) {
        if (use_memo)
            for (int l = 0; l <= depth; l++) {
                auto it = memo[l].find(key);
                if (it != memo[l].end()) return it->second;
            }
        Val v = build();
        if (use_memo) memo[v.lvl].emplace(key, v), memo_added[v.lvl].push_back(key);
        return v;
    }
    Val sigmoid_of(const Val& a) {
        return memo_or({NONE, 1, 0, {(long)a.key}}, a.key != 0,
                       [&] { return emit_f(a.lvl, false, false, 9, [&] { return strf("__fdividef(1.f, 1.f + __expf(-%s))", a.e.c_str()); }); });
    }
    Val clamp_idx(const Val& iv, long bound) {
        return memo_or({NONE - 1, 2, 0, {(long)iv.key, bound}}, iv.key != 0,
                       [&] { return emit_f(iv.lvl, true, false, 1, [&] { return strf("min(max((int)%s, 0), %ld)", iv.e.c_str(), bound); }); });
    }

    Val val(uint32_t k, const std::vector<Ix>& idx) {
        ValKey key;
        key.node = k, key.rank = (uint8_t)idx.size();
        for (uint8_t a = 0; a < key.rank; a++) {
            if (idx[a].lit) key.lit_mask |= (uint8_t)(1u << a), key.vals[a] = idx[a].c;
            else key.vals[a] = (long)idx[a].id;
        }
        return memo_or(key, true, [&] {
            Val v;
            if (cready.count(k) && idx[0].is_r()) {
                Shape sh = L.N(k).shape;
                Ix o = flatten(idx, sh, 1);
                long O = row_elems(sh);
                if (o.is_e() && (O + T - 1) / T <= kCacheRegs) {
                    if (dry) creg_used.insert(k);
                    v = {dry ? std::string() : strf("cr%u[q]", k), -1, 1, false, (1ULL << 60) | k};
                } else {
                    if (dry) cshared.insert(k);
                    else assert(cshared.count(k));
                    v = emit_f(o.lvl, false, false, 1, [&] { return strf("c%u[g * %ld + %s]", k, O, ix_str(o).c_str()); });
                }
            } else {
                v = compute(k, idx);
            }
            if (dry) evals[k] += trip[v.lvl];
            return v;
        });
    }

    Val eval_scoped(uint32_t k, const std::vector<Ix>& idx, std::vector<std::string>& stmts, bool& has_stmts) {
        int saved_cnt = stmt_cnt[depth];
        stmt_cnt[depth] = 0;
        std::vector<std::string> saved;
        if (!dry) saved = std::move(code[depth]), code[depth].clear();
        size_t m0 = memo_added[depth].size();
        Val v = val(k, idx);
        has_stmts = stmt_cnt[depth] > 0;
        stmt_cnt[depth] = saved_cnt;
        if (!dry) stmts = std::move(code[depth]), code[depth] = std::move(saved);
        while (memo_added[depth].size() > m0) memo[depth].erase(memo_added[depth].back()), memo_added[depth].pop_back();
        return v;
    }

    Val load(uint32_t k, const std::vector<Ix>& idx) {
        int b = S.mem_buf(k);
        Ix off = flatten(idx, L.N(k).shape, 0);
        DType dt = L.bufs[b].dt;
        return emit_f(off.lvl, dt == DType::I32, true, 1, [&] {
            std::string p = bufp(b, false) + "[" + ix_str(off) + "]";
            return dt == DType::Type ? "type2f(" + p + ")" : dt == DType::U8 ? "(float)" + p : p;
        });
    }

    Val local(uint32_t k, const std::vector<Ix>& idx) {
        const Node& n = L.N(k);
        assert(idx[0].is_r() || g.R == 1);
        long O = row_elems(n.shape);
        Ix o = flatten(idx, n.shape, 1);
        bool i32 = n.dt == DType::I32;
        if (kind[k] == 1)
            return emit_f(o.lvl, i32, false, 1, [&] { return strf("s%u[g * %ld + %s]", k, O, ix_str(o).c_str()); });
        if (o.lit)
            return {dry ? std::string() : "r" + std::to_string(k) + "_" + std::to_string(o.c),
                    -1, 0, i32, (2ULL << 60) | ((uint64_t)k << 20) | (uint64_t)o.c};
        return emit_f(o.lvl, i32, false, 1, [&] {
            std::string os = ix_str(o), base = "r" + std::to_string(k) + "_", sel = base + std::to_string(O - 1);
            for (long i = O - 2; i >= 0; i--)
                sel = strf("(%s == %ld ? %s%ld : %s)", os.c_str(), i, base.c_str(), i, sel.c_str());
            return sel;
        });
    }

    Val compute(uint32_t k, const std::vector<Ix>& idx) {
        const Node& n = L.N(k);
        Shape s = n.shape;
        bool i32 = n.dt == DType::I32;
        auto in = [&](int j) { return val(n.in[j], bcast_idx(L.N(n.in[j]).shape, s, idx)); };
        switch (n.op) {
        case Op::Const:
            return {dry ? std::string() : (i32 ? std::to_string((long)n.f[0]) : flit(n.f[0])), -1, 0, i32, 0};
        case Op::Iota: {
            const Ix& i = idx[n.i[0]];
            return i.lit ? Val{dry ? std::string() : flit((double)i.c), -1, 0, false, 0}
                         : emit_f(i.lvl, false, false, 1, [&] { return "(float)" + ix_str(i); });
        }
        case Op::Input: case Op::Param: case Op::SumRows: case Op::Linear: case Op::GemmDx: case Op::GemmDw:
        case Op::Bmm: case Op::EmbedGrad: case Op::ExternOut: case Op::Scan: case Op::ScanRev: return load(k, idx);
        case Op::ScanPrev: {
            const Graph::SeqLayout& q = L.gi.seq;
            if (q.kind != Graph::SeqLayout::Sequences)
                fail(n.site, "scan_prev: gradients flow through the Sequences layout only");
            Ix r_ix = pin(idx[0]);
            Val t_v = emit_f(r_ix.lvl, true, false, 1, [&] { return strf("(%s / %d)", ix_str(r_ix).c_str(), q.E); });
            Val j_v = emit_f(r_ix.lvl, true, false, 1, [&] { return strf("(%s %% %d)", ix_str(r_ix).c_str(), q.E); });
            Val prev_r = emit_f(r_ix.lvl, true, false, 1,
                                [&] { return strf("(%s > 0 ? %s - %d : 0)", t_v.e.c_str(), ix_str(r_ix).c_str(), q.E); });
            auto seq_val = [&](uint32_t id, const Val& ixv) {
                std::vector<Ix> ii;
                decompose(ix_var(ixv.id, ixv.lvl), L.N(id).shape, 0, L.N(id).shape.numel(), ii);
                return val(id, ii);
            };
            Val dn = seq_val(q.done.id_, prev_r), tr = seq_val(q.trunc.id_, prev_r), env_v = seq_val(q.env.id_, j_v);
            Val cut = emit_f(std::max({t_v.lvl, dn.lvl, tr.lvl}), true, false, 1,
                             [&] { return strf("(%s > 0 && (%s != 0.f || %s != 0.f))", t_v.e.c_str(), dn.e.c_str(), tr.e.c_str()); });
            std::vector<Ix> hi = idx, h0i = idx;
            hi[0] = ix_var(prev_r.id, prev_r.lvl), h0i[0] = ix_var(env_v.id, env_v.lvl);
            std::vector<std::string> sh0, sh;
            bool has_h0 = false, has_h = false;
            Val h0v = eval_scoped(n.in[1], h0i, sh0, has_h0), hv = eval_scoped(n.in[0], hi, sh, has_h);
            if (!has_h0 && !has_h)
                return emit_f(std::max({cut.lvl, t_v.lvl, h0v.lvl, hv.lvl}), false, false, 1, [&] {
                    return strf("(%s ? 0.f : (%s == 0 ? %s : %s))", cut.e.c_str(), t_v.e.c_str(), h0v.e.c_str(), hv.e.c_str());
                });
            int id = nv++;
            stmt_cnt[depth]++;
            if (dry) return {"", id, depth, false, (uint64_t)id + 1};
            std::string vn = "v" + std::to_string(id);
            code[depth].push_back(strf("float %s;\nif (%s) {\n%s = 0.f;\n} else if (%s == 0) {\n%s%s = %s;\n} else {\n%s%s = %s;\n}",
                                       vn.c_str(), cut.e.c_str(), vn.c_str(), t_v.e.c_str(), join_lines(sh0).c_str(), vn.c_str(),
                                       h0v.e.c_str(), join_lines(sh).c_str(), vn.c_str(), hv.e.c_str()));
            return {std::move(vn), id, depth, false, (uint64_t)id + 1};
        }
        case Op::Sum: case Op::ReduceMax: case Op::ArgMax: return kind.count(k) ? local(k, idx) : load(k, idx);
        case Op::Detach: case Op::Expand: return in(0);
        case Op::Sigmoid: return sigmoid_of(in(0));
        case Op::Silu: {
            Val a = in(0), sig = sigmoid_of(a);
            return emit_f(sig.lvl, false, false, 1, [&] { return strf("(%s * %s)", a.e.c_str(), sig.e.c_str()); });
        }
        case Op::Sign: {
            Val a = in(0);
            return emit_f(a.lvl, false, false, 1, [&] { return strf("(%s > 0 ? 1.f : %s < 0 ? -1.f : 0.f)", a.e.c_str(), a.e.c_str()); });
        }
        case Op::Sq: { Val a = in(0); return emit_f(a.lvl, false, false, 1, [&] { return strf("(%s * %s)", a.e.c_str(), a.e.c_str()); }); }
        case Op::Min: case Op::Max: {
            Val a = in(0), b = in(1);
            return emit_f(std::max(a.lvl, b.lvl), false, false, 1, [&] {
                return strf("(%s %s %s ? %s : %s)", a.e.c_str(), n.op == Op::Min ? "<=" : ">=", b.e.c_str(), a.e.c_str(), b.e.c_str());
            });
        }
        case Op::Where: {
            Val c = in(0);
            std::vector<std::string> sa, sb;
            bool ha = false, hb = false;
            Val a = eval_scoped(n.in[1], bcast_idx(L.N(n.in[1]).shape, s, idx), sa, ha);
            Val b = eval_scoped(n.in[2], bcast_idx(L.N(n.in[2]).shape, s, idx), sb, hb);
            return emit_if_else(c.lvl, false, [&] { return c.e + " != 0"; }, ha, sa, a, hb, sb, b);
        }
        case Op::Clamp: {
            Val a = in(0);
            return emit_f(a.lvl, false, false, 1,
                          [&] { return strf("fminf(fmaxf(%s, %s), %s)", a.e.c_str(), flit(n.f[0]).c_str(), flit(n.f[1]).c_str()); });
        }
        case Op::Reshape: {
            Shape x = L.N(n.in[0]).shape;
            std::vector<Ix> xi;
            if (x.d[0] == s.d[0]) decompose(flatten(idx, s, 1), x, 1, row_elems(x), xi), xi[0] = idx[0];
            else decompose(flatten(idx, s, 0), x, 0, x.numel(), xi);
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
                if (p.c < 0 || p.c >= nin) return {dry ? std::string() : "0.f", -1, 0, false, 0};
                xi[a] = p;
                return val(n.in[0], xi);
            }
            p = pin(p);
            Val ok = emit_f(p.lvl, true, false, 1, [&] { return strf("((unsigned)%s < %ldu)", ix_str(p).c_str(), nin); });
            Val cl = emit_f(p.lvl, true, false, 1, [&] { return strf("(%s ? %s : 0)", ok.e.c_str(), ix_str(p).c_str()); });
            xi[a] = ix_var(cl.id, p.lvl);
            std::vector<std::string> sx, empty_sb;
            bool hx = false;
            Val x = eval_scoped(n.in[0], xi, sx, hx);
            return emit_if_else(ok.lvl, false, [&] { return ok.e; }, hx, sx, x, false, empty_sb,
                                {dry ? std::string() : "0.f", -1, 0, false, 0});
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
            Val c = emit_f(i.lvl, true, false, 1, [&] { return strf("(%s < %ld)", ix_str(i).c_str(), na); });
            Val ia = emit_f(i.lvl, true, false, 1, [&] { return strf("(%s ? %s : 0)", c.e.c_str(), ix_str(i).c_str()); });
            Val ib = emit_f(i.lvl, true, false, 1, [&] { return strf("(%s ? 0 : %s - %ld)", c.e.c_str(), ix_str(i).c_str(), na); });
            ai[a] = ix_var(ia.id, i.lvl), bi[a] = ix_var(ib.id, i.lvl);
            std::vector<std::string> sx, sy;
            bool hx = false, hy = false;
            Val x = eval_scoped(n.in[0], ai, sx, hx), y = eval_scoped(n.in[1], bi, sy, hy);
            return emit_if_else(c.lvl, x.i32 && y.i32, [&] { return c.e; }, hx, sx, x, hy, sy, y);
        }
        case Op::Gather: {
            int a = (int)n.i[0];
            Val gi = clamp_idx(in(1), L.N(n.in[0]).shape.d[a] - 1);
            std::vector<Ix> xi = idx;
            xi[a] = ix_var(gi.id, gi.lvl);
            return val(n.in[0], xi);
        }
        case Op::Onehot: {
            Val iv = in(0);
            const Ix& w = idx[s.rank - 1];
            return emit_f(std::max(iv.lvl, w.lvl), false, false, 1,
                          [&] { return strf("((int)%s == %s ? 1.f : 0.f)", iv.e.c_str(), ix_str(w).c_str()); });
        }
        case Op::Embed: {
            Val gi = clamp_idx(in(1), L.N(n.in[0]).shape.d[0] - 1);
            return val(n.in[0], {ix_var(gi.id, gi.lvl), idx[s.rank - 1]});
        }
        case Op::TableLookup: {
            const Node& t = L.N(n.in[0]);
            if ((t.op != Op::Input && t.op != Op::Param) || t.dt != DType::F32)
                fail(n.site, "table_lookup_monotone: the table must be an f32 input or parameter");
            Val x = in(1);
            return emit_f(x.lvl, false, true, 9, [&] {
                return strf("ad_lookup(%s, %ld, %s, %s, %s)", bufp(S.mem_buf(n.in[0]), false).c_str(), t.shape.numel(),
                            x.e.c_str(), flit(n.f[0]).c_str(), flit(n.f[1]).c_str());
            });
        }
        case Op::Normal: {
            Val key = val(n.in[0], std::vector<Ix>(L.N(n.in[0]).shape.rank, ixc(0)));
            Ix col = flatten(idx, s, 1);
            return emit_f(std::max({key.lvl, col.lvl, idx[0].lvl}), false, false, 9, [&] {
                return strf("ad_normal01((u32)%s ^ %uu, (u32)%s, (u32)%s)", key.e.c_str(), (uint32_t)n.i[0],
                            ix_str(idx[0]).c_str(), ix_str(col).c_str());
            });
        }
        default: break;
        }
        struct AluSpec { Op op; const char* fmt; int cost; bool bin; };
        static constexpr AluSpec kAlu[] = {
            {Op::Neg, "(-%s)", 1, false}, {Op::Exp, "__expf(%s)", 9, false}, {Op::Log, "__logf(%s)", 9, false},
            {Op::Log1p, "log1pf(%s)", 9, false}, {Op::Expm1, "expm1f(%s)", 9, false}, {Op::Tanh, "tanhf(%s)", 9, false},
            {Op::Erf, "erff(%s)", 9, false}, {Op::Abs, "fabsf(%s)", 1, false}, {Op::Sqrt, "sqrtf(%s)", 9, false},
            {Op::Rsqrt, "rsqrtf(%s)", 1, false}, {Op::Not, "(%s == 0 ? 1.f : 0.f)", 1, false},
            {Op::Add, "(%s + %s)", 1, true}, {Op::Sub, "(%s - %s)", 1, true}, {Op::Mul, "(%s * %s)", 1, true},
            {Op::Div, "(%s / %s)", 4, true}, {Op::Lt, "(%s < %s ? 1.f : 0.f)", 1, true}, {Op::Le, "(%s <= %s ? 1.f : 0.f)", 1, true},
            {Op::Eq, "(%s == %s ? 1.f : 0.f)", 1, true}, {Op::Ne, "(%s != %s ? 1.f : 0.f)", 1, true},
            {Op::And, "(%s != 0 && %s != 0 ? 1.f : 0.f)", 1, true}, {Op::Or, "(%s != 0 || %s != 0 ? 1.f : 0.f)", 1, true},
        };
        for (const AluSpec& al : kAlu) {
            if (al.op != n.op) continue;
            if (!al.bin) {
                Val a = in(0);
                return emit_f(a.lvl, false, false, al.cost, [&] { return strf(al.fmt, a.e.c_str()); });
            }
            Val a = in(0), b = in(1);
            return emit_f(std::max(a.lvl, b.lvl), false, false, al.cost, [&] { return strf(al.fmt, a.e.c_str(), b.e.c_str()); });
        }
        assert(false && "unhandled Op in RowGen::compute");
        return {};
    }

    void cone(uint32_t k, bool root, const std::set<uint32_t>& mine, std::vector<uint32_t>& out) {
        if (cone_seen[k] == cone_gen) return;
        cone_seen[k] = cone_gen;
        const Node& n = L.N(k);
        if (n.op == Op::Const || n.op == Op::Iota) return;
        if (!root && mine.count(k)) { out.push_back(k); return; }
        bool is_red = is_reduce(n.op);
        if ((is_red || is_launch_out(n.op) || n.op == Op::Input || n.op == Op::Param) && (!root || !is_red)) return;
        for (int j = 0; j < 3; j++)
            if (n.in[j] != NONE) cone(n.in[j], false, mine, out);
    }

    void gen_reductions() {
        std::set<uint32_t> mine(g.reduces.begin(), g.reduces.end()), both = mine, cset(caches.begin(), caches.end());
        both.insert(caches.begin(), caches.end());
        std::map<uint32_t, int> pass;
        int npass = 0;
        cone_seen.assign(L.gi.nodes.size(), 0);
        cone_gen = 0;
        for (uint32_t x : both) {
            ++cone_gen;
            std::vector<uint32_t> reads;
            cone(x, true, both, reads);
            int p = 0;
            for (uint32_t d : reads) p = std::max(p, pass[d] + (cset.count(d) && !cset.count(x) ? 0 : 1));
            pass[x] = p, npass = std::max(npass, p + 1);
        }
        for (uint32_t r : g.reduces) kind[r] = lane_reduce(L.gi, L.N(r)) ? 0 : 1;

        auto red_step = [&](const Node& n, const Val& xv, const std::vector<Ix>& xi, const std::string& a,
                            const std::string& j, const char* idx_var, std::string& decl, std::vector<std::string>& stmts) {
            if (n.op == Op::Sum) {
                if (!dry) decl += strf("float %s = 0.f;\n", a.c_str()), stmts.push_back(strf("%s += %s;", a.c_str(), xv.e.c_str()));
                return false;
            }
            if (n.op == Op::ReduceMax && n.in[1] == NONE) {
                if (!dry) {
                    decl += strf("float %s = __int_as_float(0xff800000);\n", a.c_str());
                    stmts.push_back(strf("%s = %s > %s ? %s : %s;", a.c_str(), xv.e.c_str(), a.c_str(), xv.e.c_str(), a.c_str()));
                }
                return false;
            }
            std::string m = "1";
            if (n.in[1] != NONE) {
                Val mv = val(n.in[1], bcast_idx(L.N(n.in[1]).shape, L.N(n.in[0]).shape, xi));
                if (!dry) m = mv.e + " != 0";
            }
            if (!dry) {
                decl += strf("float %s = 0.f;\nint %s = AD_NONE;\n", a.c_str(), j.c_str());
                stmts.push_back(strf("if ((%s) && (%s == AD_NONE || %s > %s)) %s = %s, %s = %s;", m.c_str(), j.c_str(),
                                     xv.e.c_str(), a.c_str(), a.c_str(), xv.e.c_str(), j.c_str(), idx_var));
            }
            return true;
        };
        auto red_val = [&](Op op, bool idx, const std::string& a, const std::string& j) {
            if (!idx) return a;
            return op == Op::ReduceMax ? strf("(%s == AD_NONE ? 0.f : %s)", j.c_str(), a.c_str())
                                       : strf("(%s == AD_NONE ? -1 : %s)", j.c_str(), j.c_str());
        };
        auto emit_group_sync = [&] {
            if (T <= 32) {
                if (!dry) out += "AD_SYNC_WARP();\n";
                warp_sync = true;
            } else {
                if (!dry) out += "__syncthreads();\n";
                block_sync = true;
            }
        };

        for (int p = 0; p < npass; p++) {
            std::map<long, std::vector<uint32_t>> by_len;
            for (uint32_t cc : caches)
                if (pass[cc] == p) by_len[row_elems(L.N(cc).shape)].push_back(cc);
            bool sync = false;
            for (auto& kv : by_len) {
                long O = kv.first;
                open(1);
                trip[1] = O;
                std::string decls;
                for (uint32_t cc : kv.second) {
                    const Node& cn = L.N(cc);
                    std::vector<Ix> xi;
                    decompose(ix_e(), cn.shape, 1, O, xi);
                    xi[0] = ix_r();
                    Val v = val(cc, xi);
                    if (!dry && (O + T - 1) / T <= kCacheRegs && creg_used.count(cc)) {
                        decls += strf("float cr%u[%ld];\n", cc, (O + T - 1) / T);
                        code[1].push_back(strf("cr%u[q] = %s;", cc, v.e.c_str()));
                    }
                    if (!dry && cshared.count(cc)) {
                        shared += strf("__shared__ float c%u[%ld];\n", cc, (long)G * O);
                        code[1].push_back(strf("c%u[g * %ld + e] = %s;", cc, O, v.e.c_str()));
                        sync = true;
                    }
                }
                std::string body = close(1);
                if (!dry) out += decls + lane_loop(O, body);
            }
            if (sync) emit_group_sync();
            for (uint32_t cc : caches)
                if (pass[cc] == p) cready.insert(cc);

            std::map<long, std::vector<uint32_t>> lanes;
            for (uint32_t r : g.reduces)
                if (pass[r] == p && kind[r] == 0) lanes[L.N(L.N(r).in[0]).shape.d[L.N(r).i[0]]].push_back(r);
            for (auto& lg : lanes) {
                long Ln = lg.first;
                std::string decl, post;
                struct Acc { uint32_t r; long o; Op op; bool idx; std::string a, j; };
                std::vector<Acc> accs;
                open(1);
                trip[1] = Ln;
                for (uint32_t r : lg.second) {
                    const Node& n = L.N(r);
                    int ax = (int)n.i[0];
                    long O = row_elems(n.shape);
                    for (long o = 0; o < O; o++) {
                        std::string a = dry ? std::string() : strf("a%u_%ld", r, o);
                        std::string j = dry ? std::string() : strf("j%u_%ld", r, o);
                        std::vector<Ix> xi;
                        decompose(ixc(o), n.shape, 1, O, xi);
                        xi[0] = ix_r(), xi[ax] = ix_e();
                        Val xv = val(n.in[0], xi);
                        bool idx_red = red_step(n, xv, xi, a, j, "e", decl, code[1]);
                        if (!dry) accs.push_back({r, o, n.op, idx_red, std::move(a), std::move(j)});
                    }
                }
                if (!dry) {
                    auto emit_res = [&](const Acc& ac, const std::string& rhs) {
                        post += strf("const %s r%u_%ld = %s;\n", (ac.idx && ac.op == Op::ArgMax) ? "int" : "float",
                                     ac.r, ac.o, rhs.c_str());
                    };
                    if (T <= 32 || accs.size() == 1) {
                        const char *sp = T > 32 ? "scr" : "nullptr", *jp = T > 32 ? "scrj" : "nullptr";
                        for (const Acc& ac : accs) {
                            if (T > 32) scr_n = std::max(scr_n, 1);
                            if (!ac.idx) {
                                emit_res(ac, strf("%s<%d>(%s, %s)", ac.op == Op::Sum ? "ad_gsum" : "ad_gmaxv", T, ac.a.c_str(), sp));
                            } else {
                                if (T > 32) scrj_n = std::max(scrj_n, 1);
                                post += strf("ad_gmax<%d>(%s, %s, %s, %s);\n", T, ac.a.c_str(), ac.j.c_str(), sp, jp);
                                emit_res(ac, red_val(ac.op, true, ac.a, ac.j));
                            }
                        }
                    } else {
                        auto combine = [&](const Acc& ac, const std::string& ov, const std::string& oj) -> std::string {
                            const char *a = ac.a.c_str(), *j = ac.j.c_str();
                            if (ac.op == Op::Sum) return strf("%s += %s;", a, ov.c_str());
                            if (!ac.idx) return strf("{ float ov = %s; %s = ov > %s ? ov : %s; }", ov.c_str(), a, a, a);
                            return strf("{ float ov = %s; int oj = %s; if (ov > %s || (ov == %s && oj < %s)) %s = ov, %s = oj; }",
                                        ov.c_str(), oj.c_str(), a, a, j, a, j);
                        };
                        std::string shuf, store_w, load_w;
                        int jc = 0;
                        for (size_t i = 0; i < accs.size(); i++) {
                            const Acc& ac = accs[i];
                            shuf += strf("#pragma unroll\nfor (int o = 16; o > 0; o >>= 1) %s\n",
                                         combine(ac, strf("AD_SHFL_XOR(%s, o)", ac.a.c_str()),
                                                 ac.idx ? strf("AD_SHFL_XOR(%s, o)", ac.j.c_str()) : "").c_str());
                            store_w += strf("scr[%zu * 8 + wid] = %s;\n", i, ac.a.c_str());
                            load_w += strf("%s = scr[%zu * 8 + w0];\n", ac.a.c_str(), i);
                            if (ac.idx) {
                                store_w += strf("scrj[%d * 8 + wid] = %s;\n", jc, ac.j.c_str());
                                load_w += strf("%s = scrj[%d * 8 + w0];\n", ac.j.c_str(), jc);
                            }
                            load_w += strf("#pragma unroll\nfor (int k = 1; k < %d; k++) %s\n", T / 32,
                                           combine(ac, strf("scr[%zu * 8 + w0 + k]", i),
                                                   ac.idx ? strf("scrj[%d * 8 + w0 + k]", jc++) : "").c_str());
                        }
                        scr_n = std::max(scr_n, (int)accs.size()), scrj_n = std::max(scrj_n, jc);
                        post += shuf + "__syncthreads();\nif ((threadIdx.x & 31) == 0) {\nconst int wid = threadIdx.x >> 5;\n" +
                                store_w + strf("}\n__syncthreads();\n{\nconst int w0 = (threadIdx.x / %d) * %d;\n", T, T / 32) +
                                load_w + "}\n";
                        for (const Acc& ac : accs) emit_res(ac, red_val(ac.op, ac.idx, ac.a, ac.j));
                    }
                }
                std::string body = close(1);
                if (!dry) out += decl + lane_loop(Ln, body) + post;
                else work += 16;
            }

            std::map<std::tuple<int, int, int, int, int, long>, std::vector<uint32_t>> sers;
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
                long O = row_elems(n0.shape), Lr = L.N(n0.in[0]).shape.d[ax];
                if (!dry)
                    for (uint32_t r : sg.second)
                        shared += strf("__shared__ %s s%u[%ld];\n", L.N(r).dt == DType::I32 ? "int" : "float", r, (long)G * O);
                open(1);
                trip[1] = O, trip[2] = O * Lr;
                std::vector<Ix> xi;
                decompose(ix_e(), n0.shape, 1, O, xi);
                xi[0] = ix_r(), xi[ax] = ix_j();
                std::string sdecl, sstore;
                open(2);
                for (uint32_t r : sg.second) {
                    const Node& n = L.N(r);
                    Val xv = val(n.in[0], xi);
                    std::string a = dry ? std::string() : strf("a%u", r), j = dry ? std::string() : strf("j%u", r);
                    bool idx_red = red_step(n, xv, xi, a, j, "j", sdecl, code[2]);
                    if (!dry) sstore += strf("s%u[g * %ld + e] = %s;\n", r, O, red_val(n.op, idx_red, a, j).c_str());
                }
                std::string inner = close(2);
                if (!dry)
                    code[1].push_back(sdecl + strf("%sfor (int j = 0; j < %ld; j++) {\n", Lr <= 32 ? "#pragma unroll\n" : "", Lr) +
                                      inner + "}\n" + sstore);
                std::string body = close(1);
                if (!dry) out += lane_loop(O, body);
                emit_group_sync();
            }
        }
    }

    void gen_lane_items() {
        bool exact_rows = (g.R % g.rows_per_block == 0);
        bool guard_row = !exact_rows && T <= 32 && !block_sync && !warp_sync && g.partials.empty();
        const char* cond = (exact_rows || guard_row) ? "" : "if (act) ";
        std::map<long, int> lens;
        for (const Store& s : g.stores) lens[row_elems(L.N(s.node).shape)];
        for (const PartialSet& ps : g.partials) lens[ps.cols];
        for (auto& ln : lens) {
            long n = ln.first;
            open(1);
            trip[1] = n;
            for (const Store& st : g.stores) {
                Shape s = L.N(st.node).shape;
                if (row_elems(s) != n) continue;
                std::vector<Ix> xi;
                decompose(ix_e(), s, 1, n, xi);
                xi[0] = ix_r();
                Val v = val(st.node, xi), rv;
                if (st.rows != NONE) {
                    std::vector<Ix> ri(L.N(st.rows).shape.rank, ixc(0));
                    ri[0] = ix_r();
                    rv = val(st.rows, ri);
                }
                if (!dry) {
                    DType dt = L.bufs[st.buf].dt;
                    std::string p = bufp(st.buf, true) + strf("[%s * %ld + e]", st.rows != NONE ? ("(long)" + rv.e).c_str() : "r", n);
                    if (st.acc) bufp(st.buf, false);
                    std::string x = dt == DType::Type ? "f2type(" + v.e + ")" : dt == DType::I32 ? "(int)" + v.e : v.e;
                    assert(!st.acc || dt == DType::F32);
                    code[1].push_back(strf("%s%s %s %s;", cond, p.c_str(), st.acc ? "+=" : "=", x.c_str()));
                }
            }
            for (size_t si = 0; si < g.partials.size(); si++) {
                const PartialSet& ps = g.partials[si];
                if (ps.cols != n) continue;
                std::string sum;
                for (uint32_t sr : ps.sums) {
                    std::vector<Ix> xi;
                    decompose(ix_e(), L.N(L.N(sr).in[0]).shape, 1, n, xi);
                    xi[0] = ix_r();
                    Val v = val(L.N(sr).in[0], xi);
                    if (!dry) sum += (sum.empty() ? "" : " + ") + v.e;
                }
                if (!dry) code[1].push_back(strf("%sp%zu[q] += %s;", cond, si, sum.c_str()));
            }
            std::string body = close(1);
            if (!dry) out += lane_loop(n, body);
        }
    }

    double trial(const std::vector<uint32_t>& cs, std::map<uint32_t, double>* ev, std::set<uint32_t>* sh = nullptr,
                 std::set<uint32_t>* rused = nullptr) const {
        RowGen d(S, g);
        d.dry = true, d.caches = cs;
        d.gen_reductions();
        d.gen_lane_items();
        for (uint32_t c : d.cshared) d.work += row_elems(L.N(c).shape) + 32;
        if (ev) *ev = std::move(d.evals);
        if (sh) *sh = std::move(d.cshared);
        if (rused) *rused = std::move(d.creg_used);
        return d.work;
    }

    Kernel kernel() {
        if (!dry && !L.opt.unfused && g.R > 1 && caches.empty()) {
            long used = !g.partials.empty() && G > 1 ? (long)G * g.part_cols * 4 : 0;
            for (uint32_t r : g.reduces)
                if (!lane_reduce(L.gi, L.N(r))) used += (long)G * row_elems(L.N(r).shape) * 4;
            long budget_total = std::max(0L, std::min(kCacheSmem, kBlockSmem - used)), regs = 0;
            for (const PartialSet& ps : g.partials) regs += (ps.cols + T - 1) / T;
            std::map<uint32_t, double> ev;
            double base = trial({}, &ev);
            for (int round = 0; round < kMaxCaches; round++) {
                uint32_t best = NONE;
                double bw = base;
                std::map<uint32_t, double> bev;
                for (const auto& kv : ev) {
                    uint32_t k = kv.first;
                    const Node& kn = L.N(k);
                    long O = row_elems(kn.shape), q = (O + T - 1) / T;
                    bool ok = kn.dt != DType::I32 && kn.dt != DType::U8 && kn.op != Op::Const && kn.op != Op::Iota &&
                              !is_reduce(kn.op) && kn.op != Op::Detach && kn.op != Op::Expand &&
                              (info(kn.op).kind != OpKind::Structural || kn.op == Op::Slice || kn.op == Op::Gather) &&
                              kn.shape.d[0] == g.R && O > 1;
                    if (kv.second < 2.0 * O || !ok || std::find(caches.begin(), caches.end(), k) != caches.end() ||
                        (q > kCacheRegs && (long)G * O * 4 > budget_total) ||
                        (!caches.empty() && regs + (q <= kCacheRegs ? q : 0) > kCacheRegBudget))
                        continue;
                    std::vector<uint32_t> cs = caches;
                    cs.push_back(k);
                    std::sort(cs.begin(), cs.end());
                    std::map<uint32_t, double> e2;
                    std::set<uint32_t> sh2;
                    double w = trial(cs, &e2, &sh2);
                    long smem = 0;
                    for (uint32_t c : sh2) smem += (long)G * row_elems(L.N(c).shape) * 4;
                    if (smem <= budget_total && w < bw) bw = w, best = k, bev = std::move(e2);
                }
                if (best == NONE || bw > 0.97 * base) break;
                caches.push_back(best);
                std::sort(caches.begin(), caches.end());
                long q = (row_elems(L.N(best).shape) + T - 1) / T;
                if (q <= kCacheRegs) regs += q;
                base = bw, ev = std::move(bev);
            }
            if (!caches.empty()) trial(caches, nullptr, &cshared, &creg_used);
        }
        gen_reductions();
        gen_lane_items();
        int RPB = g.rows_per_block, iters = RPB / G;
        bool exact_rows = (g.R % RPB == 0);
        bool guard_row = !exact_rows && T <= 32 && !block_sync && !warp_sync && g.partials.empty();
        std::string pre, post;
        if (!g.partials.empty()) {
            long TOT = g.part_cols;
            std::string part = bufp(g.part_buf, true);
            for (size_t si = 0; si < g.partials.size(); si++)
                pre += strf("float p%zu[%ld] = {};\n", si, (g.partials[si].cols + T - 1) / T);
            if (G > 1 && T == 1 && TOT <= 8) {
                if (g.block > 32) scr_n = std::max(scr_n, 1);
                const char* sp = g.block > 32 ? "scr" : "nullptr";
                for (size_t si = 0; si < g.partials.size(); si++)
                    for (long c = 0; c < g.partials[si].cols; c++)
                        post += strf("{\nconst float pv = ad_gsum<%d>(p%zu[%ld], %s);\n"
                                     "if (threadIdx.x == 0) %s[blockIdx.x * %ld + %ld] = pv;\n}\n",
                                     g.block, si, c, sp, part.c_str(), TOT, g.partials[si].col0 + c);
            } else {
                if (G > 1) { assert((long)G * TOT * 4 <= kPartialSmem); post += strf("__shared__ float ps[%ld];\n", (long)G * TOT); }
                for (size_t si = 0; si < g.partials.size(); si++)
                    post += lane_loop(g.partials[si].cols, strf("%s[%s * %ld + %ld + e] = p%zu[q];\n",
                                                                G == 1 ? part.c_str() : "ps", G == 1 ? "blockIdx.x" : "g",
                                                                TOT, g.partials[si].col0, si));
                if (G > 1)
                    post += strf("__syncthreads();\nfor (int c = threadIdx.x; c < %ld; c += %d) {\nfloat s = 0.f;\n"
                                 "for (int k = 0; k < %d; k++) s += ps[k * %ld + c];\n%s[blockIdx.x * %ld + c] = s;\n}\n",
                                 TOT, g.block, G, TOT, part.c_str(), TOT);
            }
        }
        if (scr_n) shared += strf("__shared__ float scr[%d];\n", scr_n * 8);
        if (scrj_n) shared += strf("__shared__ int scrj[%d];\n", scrj_n * 8);
        std::string body = strf("constexpr int R = %d;\nconst int t = threadIdx.x %% %d, g = threadIdx.x / %d;\n(void)t;\n", g.R, T, T) +
                           shared + pre;
        if (iters > 1) body += strf("for (int it = 0; it < %d; it++) {\n", iters);
        std::string r_idx = iters > 1 ? strf("blockIdx.x * %d + it * %d + g", RPB, G) : strf("blockIdx.x * %d + g", RPB);
        if (exact_rows) body += strf("const int r = %s;\n(void)r;\n", r_idx.c_str());
        else if (guard_row) body += strf("const int r0 = %s;\nif (r0 < R) {\nconst int r = r0;\n(void)r;\n", r_idx.c_str());
        else body += strf("const int r0 = %s;\nconst bool act = r0 < R;\nconst int r = act ? r0 : R - 1;\n(void)act;\n(void)r;\n", r_idx.c_str());
        body += out;
        if (guard_row) body += "}\n";
        else if (iters > 1 && block_sync) body += "__syncthreads();\n";
        else if (iters > 1 && warp_sync) body += "AD_SYNC_WARP();\n";
        if (iters > 1) body += "}\n";
        body += post;

        Kernel k;
        k.body = body, k.grid = g.blocks, k.block = g.block;
        for (auto& a : args) {
            k.args.push_back(a.first), k.written.push_back(a.second.second);
            if (a.second.first) k.use.reads.push_back(a.first);
            if (a.second.second) k.use.writes.push_back(a.first);
        }
        return k;
    }
};

static Kernel fold_kernel(Lowering& L, const Region& g) {
    Kernel k;
    long TOT = g.part_cols;
    std::set<int> dst;
    for (const PartialSet& ps : g.partials) dst.insert(ps.buf);
    add_karg(k, g.part_buf, false);
    for (int d : dst) add_karg(k, d, true);
    std::string body;
    if (TOT <= 8) {
        int cpow = 1;
        while (cpow < TOT) cpow *= 2;
        int S = kBlock / cpow;
        body += strf("__shared__ float fscr[8];\nconst int c = threadIdx.x / %d, lane_b = threadIdx.x %% %d;\n"
                     "float a = 0.f;\nif (c < %ld)\nfor (int b = lane_b; b < %d; b += %d) a += b%d[b * %ld + c];\n"
                     "const float v = ad_gsum<%d>(a, fscr);\nif (lane_b == 0 && c < %ld) {\n",
                     S, S, TOT, g.blocks, S, g.part_buf, TOT, S, TOT);
        k.grid = 1;
    } else {
        int CW = TOT >= 32 ? 32 : 16, RL = kBlock / CW;
        body += strf("__shared__ float s[%d][%d];\nconst int tx = threadIdx.x %% %d, ty = threadIdx.x / %d;\n"
                     "const long c = (long)blockIdx.x * %d + tx;\n"
                     "float a = 0.f;\nif (c < %ld)\nfor (int b = ty; b < %d; b += %d) a += b%d[b * %ld + c];\n"
                     "s[ty][tx] = a;\n__syncthreads();\n"
                     "if (ty == 0 && c < %ld) {\nfloat v = s[0][tx];\n#pragma unroll\nfor (int h = 1; h < %d; h++) v += s[h][tx];\n",
                     RL, CW + 1, CW, CW, CW, TOT, g.blocks, RL, g.part_buf, TOT, TOT, RL);
        k.grid = (int)((TOT + CW - 1) / CW);
    }
    for (const PartialSet& ps : g.partials) {
        assert(!ps.acc || L.bufs[ps.buf].dt == DType::F32);
        const char* rhs = L.bufs[ps.buf].dt == DType::Type ? "f2type(v)" : "v";
        body += strf("if (c >= %ld && c < %ld) b%d[c - %ld] %s %s;\n", ps.col0, ps.col0 + ps.cols, ps.buf, ps.col0,
                     ps.acc ? "+=" : "=", rhs);
        if (ps.acc) k.use.reads.push_back(ps.buf);
    }
    k.body = body + "}\n";
    return k;
}

static Kernel gemm_kernel(Lowering::State& S, const Region& g) {
    const Node& n = S.N(g.node);
    Kernel k;
    k.beta = g.acc ? 1.0f : 0.0f;
    int p0 = S.act_operand(n.in[0]), p1 = S.act_operand(n.in[1]), out = S.dest[g.node];
    Shape a = S.N(n.in[0]).shape, b = S.N(n.in[1]).shape;
    if (n.op == Op::Linear) k.gemm = GEMM_OP_FWD, k.gin = b.d[1], k.gout = b.d[0];
    else if (n.op == Op::GemmDx) k.gemm = GEMM_OP_DX, k.gin = b.d[1], k.gout = b.d[0];
    else k.gemm = GEMM_OP_DW, k.gin = b[-1], k.gout = a[-1];
    k.gB = (int)(a.numel() / a[-1]);
    assert(!g.acc || S.L.bufs[out].dt == DType::F32);
    assert(k.gemm == GEMM_OP_DW ? S.L.bufs[out].dt == DType::F32 : (S.L.bufs[out].dt == DType::Type && !g.acc));
    k.args = {p0, p1, out}, k.written = {0, 0, 1}, k.use.reads = {p0, p1}, k.use.writes = {out};
    if (g.acc) k.use.reads.push_back(out);
    const char* kinds[] = {"fwd", "dx", "dw"};
    k.about = strf("%sgemm %s stage %d %%%u B %d in %d out %d b%d %s b%d -> b%d%s", g.part == LOG ? "log " : "", kinds[k.gemm],
                   g.stage, g.node, k.gB, k.gin, k.gout, p0, n.op == Op::Linear ? "x" : "*", p1, out, g.acc ? " (+=)" : "");
    return k;
}

static Kernel scan_kernel(Lowering::State& S, const Region& g) {
    const Node& n = S.N(g.node);
    const Graph::SeqLayout& q = S.gi.seq;
    using K = Graph::SeqLayout;
    if (n.op != Op::Scan && q.kind != K::Sequences) fail(n.site, "%s: gradients flow through the Sequences layout only", info(n.op).name);
    assert(q.kind != K::Step);
    if (S.N(q.env.id_).dt != DType::I32 || S.N(q.done.id_).dt != DType::F32 || S.N(q.trunc.id_).dt != DType::F32)
        fail(n.site, "scan: env must be i32, done and trunc f32");
    long W = row_elems(n.shape), E = q.E, T = q.T;
    Kernel k;
    auto ld = [&](uint32_t node, const std::string& i) {
        int b = add_karg(k, S.mem_buf(node), false);
        return S.L.bufs[b].dt == DType::Type ? strf("type2f(b%d[%s])", b, i.c_str()) : strf("b%d[%s]", b, i.c_str());
    };
    int out = add_karg(k, S.dest[g.node], true);
    assert(!g.acc || S.L.bufs[out].dt == DType::F32);
    if (g.acc) k.use.reads.push_back(out);
    std::string st = strf("b%d[i] %s", out, g.acc ? "+=" : "=");
    int env = add_karg(k, S.mem_buf(q.env.id_), false), dn = add_karg(k, S.mem_buf(q.done.id_), false),
        tr = add_karg(k, S.mem_buf(q.trunc.id_), false);
    bool fwd = n.op == Op::Scan;
    auto ended = [&](const std::string& r) { return strf("(b%d[%s] != 0.f || b%d[%s] != 0.f)", dn, r.c_str(), tr, r.c_str()); };
    auto cut = [&](const char* z) { return "if (t > 0 && " + ended(strf("row - %ld", E)) + ") " + z; };
    std::string row = strf("const long row = (long)t * %ld + j, i = row * %ld + c;\n", E, W), b;
    int h0 = fwd ? add_karg(k, S.mem_buf(n.in[2]), q.kind != K::Sequences) : -1;
    std::string a = fwd ? ld(n.in[0], "i") : "", bb = fwd ? ld(n.in[1], "i") : "";
    std::string m = fwd ? "" : strf("const float m = t + 1 < %ld && !%s ? %s : 0.f;\n", T, ended("row").c_str(), ld(n.in[0], strf("i + %ld", E * W)).c_str());
    std::string dy = fwd ? "" : ld(n.in[1], "i"), state = fwd ? "h" : "lam";
    std::string sv = S.L.bufs[out].dt == DType::Type ? "f2type(" + state + ")" : state;
    auto step_body = [&](const std::string& hdr) {
        return hdr + row +
               (fwd ? cut("h = 0.f;\n") + "h = " + a + " * h + " + bb + ";\n" : m + "lam = " + dy + " + m * lam;\n") +
               st + " " + sv + ";\n}\n";
    };
    long C = 1;
    while (C < 16 && T / (2 * C) >= 8 && (E * W * C + kBlock - 1) / kBlock < 2L * std::max(S.opt.cus, 1)) C *= 2;
    long P = kBlock / C, Lc = (T + C - 1) / C;
    auto loop_hdr = [&](const char* lo, const char* hi) {
        return strf("#pragma unroll 8\nfor (int t = %s; %s; %s) {\n", lo, fwd ? (std::string("t < ") + hi).c_str() : "t >= t0",
                    fwd ? "t++" : "t--");
    };
    if (C == 1) {
        b += strf("const long x = (long)blockIdx.x * %d + threadIdx.x;\nif (x >= %ld) return;\n"
                  "const int j = (int)(x / %ld);\nconst long c = x %% %ld;\n", kBlock, E * W, W, W);
        if (fwd) b += strf("const long hs = (long)b%d[j] * %ld + c;\nfloat h = b%d[hs];\n", env, W, h0);
        else b += "float lam = 0.f;\n";
        b += step_body(strf("#pragma unroll 8\nfor (int t = %ld; %s; %s) {\n", fwd ? 0L : T - 1, fwd ? strf("t < %ld", T).c_str() : "t >= 0", fwd ? "t++" : "t--"));
        if (fwd && q.kind == K::Slots) b += strf("b%d[hs] = %s ? 0.f : h;\n", h0, ended(strf("%ld + j", (T - 1) * E)).c_str());
    } else {
        b += strf("const int e = threadIdx.x %% %ld, k = threadIdx.x / %ld;\nconst long x = (long)blockIdx.x * %ld + e;\n"
                  "const bool on = x < %ld;\nconst int j = on ? (int)(x / %ld) : 0;\nconst long c = x %% %ld;\n"
                  "const int t0 = k * %ld, t1 = min(%ld, t0 + %ld);\n__shared__ float sA[%ld][%ld], sB[%ld][%ld];\n"
                  "float A = 1.f, B = 0.f;\nif (on && %s)\n%s",
                  P, P, P, E * W, W, W, Lc, T, Lc, C, P, C, P, fwd ? strf("k < %ld", C - 1).c_str() : "k > 0",
                  fwd ? loop_hdr("t0", "t1").c_str() : loop_hdr("t1 - 1", "").c_str());
        b += fwd ? row + cut("A = 0.f, B = 0.f;\n") + "const float av = " + a + ";\nA *= av, B = av * B + " + bb + ";\n}\n"
                 : row + m + "A *= m, B = m * B + " + dy + ";\n}\n";
        b += "sA[k][e] = A, sB[k][e] = B;\n__syncthreads();\n";
        if (fwd) {
            b += strf("const long hs = on ? (long)b%d[j] * %ld + c : 0;\nfloat h = on ? b%d[hs] : 0.f;\n"
                      "for (int p = 0; p < k; p++) h = sA[p][e] * h + sB[p][e];\nif (on) {\n", env, W, h0) +
                 step_body(loop_hdr("t0", "t1"));
            if (q.kind == K::Slots) b += strf("if (k == %ld) b%d[hs] = %s ? 0.f : h;\n", C - 1, h0, ended(strf("%ld + j", (T - 1) * E)).c_str());
            b += "}\n";
        } else {
            b += strf("float lam = 0.f;\nfor (int p = %ld; p > k; p--) lam = sA[p][e] * lam + sB[p][e];\nif (on)\n", C - 1) +
                 step_body(loop_hdr("t1 - 1", ""));
        }
    }
    k.grid = (int)((E * W + P - 1) / P);
    k.body = b;
    k.about = strf("%s%s stage %d %%%u T %ld E %ld width %ld blocks %d -> b%d%s", g.part == LOG ? "log " : "", info(n.op).name,
                   g.stage, g.node, T, E, W, k.grid, out, g.acc ? " (+=)" : "");
    return k;
}

struct BmmSetup {
    bool ta, tb;
    int ad[kMaxRank], bd[kMaxRank], od[kMaxRank], a, b, out;
    long M, N, K;
    std::string batch_hdr(const char* bid_var, long TM, long TN) const {
        return strf("const long tn = %s %% %ld; %s /= %ld;\nconst long tm = %s %% %ld; %s /= %ld;\n"
                    "const long z1 = %s %% %d, z0 = %s / %d;\nconst long ao = %s, bo = %s, co = (z0 * %d + z1) * %ld;\n",
                    bid_var, TN, bid_var, TN, bid_var, TM, bid_var, TM, bid_var, od[1], bid_var, od[1],
                    bmm_batch_off(ad).c_str(), bmm_batch_off(bd).c_str(), od[1], M * N);
    }
    std::string about_str(const Region& g, const char* tag) const {
        return strf("%sbmm%s%s%s stage %d %%%u [%d,%d] %ldx%ldx%ld blocks ", g.part == LOG ? "log " : "", tag,
                    ta ? " ta" : "", tb ? " tb" : "", g.stage, g.node, od[0], od[1], M, N, K);
    }
};

static BmmSetup bmm_setup(Lowering::State& S, const Region& g, Kernel& k) {
    const Node& n = S.N(g.node);
    BmmSetup bs{bool(n.i[0] & 1), bool(n.i[0] & 2)};
    pad4(S.N(n.in[0]).shape, bs.ad), pad4(S.N(n.in[1]).shape, bs.bd), pad4(n.shape, bs.od);
    bs.M = bs.od[2], bs.N = bs.od[3], bs.K = bs.ta ? bs.ad[2] : bs.ad[3];
    bs.a = add_karg(k, S.act_operand(n.in[0]), false), bs.b = add_karg(k, S.act_operand(n.in[1]), false);
    bs.out = add_karg(k, S.dest[g.node], true);
    assert(!g.acc || S.L.bufs[bs.out].dt == DType::F32);
    if (g.acc) k.use.reads.push_back(bs.out);
    return bs;
}

static std::string bmm_idx(bool row_major, const char* r, const char* c, int ld) {
    return strf("%s * %d + %s", row_major ? r : c, ld, row_major ? c : r);
}

static Kernel bmm_kernel(Lowering::State& S, const Region& g) {
    static_assert(kBlock == 256, "bmm_kernel: a 16 x 16 thread tile");
    Kernel k;
    BmmSetup bs = bmm_setup(S, g, k);
    int BT = (bs.M <= 16 && bs.N <= 16) ? 16 : (bs.M <= 32 && bs.N <= 32) ? 32 : 64, R = BT / 16;
    long TM = (bs.M + BT - 1) / BT, TN = (bs.N + BT - 1) / BT;
    std::string s = "const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;\nlong bid = blockIdx.x;\n" +
                    bs.batch_hdr("bid", TM, TN) +
                    strf("__shared__ float sa[16][%d], sb[16][%d];\nconst long m0 = tm * %d, n0 = tn * %d;\n"
                         "float acc[%d][%d] = {};\nfor (long k0 = 0; k0 < %ld; k0 += 16) {\n", BT + 1, BT + 1, BT, BT, R, R, bs.K);
    auto load_tile = [&](char side, bool row_warp, bool trans, int ldim, long b0, long b1, int buf, const char* off) {
        const char *rc = side == 'a' ? "mm" : "nn", *gc = side == 'a' ? "gm" : "gn", *base = side == 'a' ? "m0" : "n0";
        s += strf("#pragma unroll\nfor (int u = 0; u < %d; u++) {\n", R) +
             (row_warp ? strf("const int i = tid + u * 256, %s = i >> 4, kk = i & 15;\n", rc)
                       : strf("const int i = tid + u * 256, kk = i / %d, %s = i %% %d;\n", BT, rc, BT));
        std::string idx = bmm_idx((side == 'a') != trans, gc, "gk", ldim);
        s += strf("const long %s = %s + %s, gk = k0 + kk;\ns%c[kk][%s] = %s < %ld && gk < %ld ? type2f(b%d[%s + %s]) : 0.f;\n}\n",
                  gc, base, rc, side, rc, gc, b0, b1, buf, off, idx.c_str());
    };
    load_tile('a', !bs.ta, bs.ta, bs.ad[3], bs.M, bs.K, bs.a, "ao");
    load_tile('b', bs.tb, bs.tb, bs.bd[3], bs.N, bs.K, bs.b, "bo");
    s += strf("__syncthreads();\n#pragma unroll\nfor (int kk = 0; kk < 16; kk++) {\nfloat av[%d], bv[%d];\n"
              "#pragma unroll\nfor (int i = 0; i < %d; i++) av[i] = sa[kk][ty + i * 16];\n"
              "#pragma unroll\nfor (int j = 0; j < %d; j++) bv[j] = sb[kk][tx + j * 16];\n"
              "#pragma unroll\nfor (int i = 0; i < %d; i++)\n#pragma unroll\nfor (int j = 0; j < %d; j++) acc[i][j] += av[i] * bv[j];\n"
              "}\n__syncthreads();\n}\n#pragma unroll\nfor (int i = 0; i < %d; i++) {\nconst long gm = m0 + ty + i * 16;\nif (gm < %ld) {\n"
              "#pragma unroll\nfor (int j = 0; j < %d; j++) {\nconst long gn = n0 + tx + j * 16;\n"
              "if (gn < %ld) b%d[co + gm * %ld + gn] %s %s;\n}\n}\n}\n",
              R, R, R, R, R, R, R, bs.M, R, bs.N, bs.out, bs.N, g.acc ? "+=" : "=",
              S.L.bufs[bs.out].dt == DType::Type ? "f2type(acc[i][j])" : "acc[i][j]");
    k.body = s, k.grid = (int)((long)bs.od[0] * bs.od[1] * TM * TN);
    k.about = bs.about_str(g, "") + strf("%d -> b%d%s", k.grid, bs.out, g.acc ? " (+=)" : "");
    return k;
}

static Kernel bmm_wmma_kernel(Lowering::State& S, const Region& g) {
    static_assert(kBlock == 256, "bmm_wmma_kernel: 8 wave32 tiles per block");
    Kernel k;
    BmmSetup bs = bmm_setup(S, g, k);
    long TM = (bs.M + 15) / 16, TN = (bs.N + 15) / 16, tiles = (long)bs.od[0] * bs.od[1] * TM * TN;
    std::string s = "typedef __attribute__((ext_vector_type(16))) __bf16 bf16x16;\n"
                    "typedef __attribute__((ext_vector_type(16))) unsigned short u16x16;\n"
                    "typedef __attribute__((ext_vector_type(8))) float f32x8;\n" +
                    strf("const int lane = threadIdx.x & 31, r = lane & 15;\nlong t = (long)blockIdx.x * 8 + (threadIdx.x >> 5);\n"
                         "if (t >= %ld) return;\n", tiles) +
                    bs.batch_hdr("t", TM, TN) +
                    strf("const long gm = tm * 16 + r, gn = tn * 16 + r;\nf32x8 acc = {};\nfor (long k0 = 0; k0 < %ld; k0 += 16) {\n"
                         "u16x16 av, bv;\n#pragma unroll\nfor (int j = 0; j < 16; j++) {\nconst long gk = k0 + j;\n"
                         "av[j] = gm < %ld && gk < %ld ? b%d[ao + %s] : (Type)0;\n"
                         "bv[j] = gn < %ld && gk < %ld ? b%d[bo + %s] : (Type)0;\n}\n"
                         "acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(bf16x16, av), "
                         "__builtin_bit_cast(bf16x16, bv), acc);\n}\n#pragma unroll\nfor (int i = 0; i < 8; i++) {\n"
                         "const long om = tm * 16 + 2 * i + (lane >> 4);\nif (om < %ld && gn < %ld) b%d[co + om * %ld + gn] %s %s;\n}\n",
                         bs.K, bs.M, bs.K, bs.a, bmm_idx(!bs.ta, "gm", "gk", bs.ad[3]).c_str(),
                         bs.N, bs.K, bs.b, bmm_idx(bs.tb, "gn", "gk", bs.bd[3]).c_str(),
                         bs.M, bs.N, bs.out, bs.N, g.acc ? "+=" : "=",
                         S.L.bufs[bs.out].dt == DType::Type ? "f2type(acc[i])" : "acc[i]");
    k.body = s, k.grid = (int)((tiles + 7) / 8);
    k.about = bs.about_str(g, " wmma") + strf("%d -> b%d%s", k.grid, bs.out, g.acc ? " (+=)" : "");
    return k;
}

static Kernel segment_kernel(Lowering::State& S, const Region& g) {
    static_assert(kBlock == 256, "segment_kernel: 256-row id tiles");
    const Node& n = S.N(g.node);
    long N = n.shape.d[0], W = n.shape.d[1], R = S.N(n.in[1]).shape.numel(), CW = (W + kBlock - 1) / kBlock;
    Kernel k;
    k.grid = (int)N;
    int dy = add_karg(k, S.mem_buf(n.in[0]), false), ids = add_karg(k, S.mem_buf(n.in[1]), false), out = add_karg(k, S.dest[g.node], true);
    if (S.L.bufs[ids].dt != DType::I32) fail(n.site, "embed_grad: ids must be i32");
    assert(!g.acc || S.L.bufs[out].dt == DType::F32);
    if (g.acc) k.use.reads.push_back(out);
    std::string ld = S.L.bufs[dy].dt == DType::Type ? strf("type2f(b%d[rr * %ld + c])", dy, W) : strf("b%d[rr * %ld + c]", dy, W);
    const char* sv = S.L.bufs[out].dt == DType::Type ? "f2type(acc[j])" : "acc[j]";
    k.body = strf("const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\nconst long id = blockIdx.x;\n"
                  "__shared__ int rows[%d], wsum[8];\nfloat acc[%ld];\n#pragma unroll\nfor (int j = 0; j < %ld; j++) acc[j] = 0.f;\n"
                  "for (long t0 = 0; t0 < %ld; t0 += %d) {\nconst long r = t0 + tid;\n"
                  "const int hit = r < %ld && (long)b%d[r] == id;\nint p = hit;\n"
                  "#pragma unroll\nfor (int o = 1; o < 32; o <<= 1) { int u = AD_SHFL_UP(p, o); if (lane >= o) p += u; }\n"
                  "if (lane == 31) wsum[warp] = p;\n__syncthreads();\nint woff = 0, cnt = 0;\n"
                  "#pragma unroll\nfor (int w = 0; w < 8; w++) { if (w < warp) woff += wsum[w]; cnt += wsum[w]; }\n"
                  "if (cnt == 0) { __syncthreads(); continue; }\nif (hit) rows[woff + p - 1] = (int)r;\n__syncthreads();\n"
                  "for (int q = 0; q < cnt; q++) {\nconst long rr = rows[q];\n#pragma unroll\nfor (int j = 0; j < %ld; j++) {\n"
                  "const long c = tid + j * %d;\nif (c < %ld) acc[j] += %s;\n}\n}\n__syncthreads();\n}\n"
                  "#pragma unroll\nfor (int j = 0; j < %ld; j++) {\nconst long c = tid + j * %d;\n"
                  "if (c < %ld) b%d[id * %ld + c] %s %s;\n}\n",
                  kBlock, CW, CW, R, kBlock, R, ids, CW, kBlock, W, ld.c_str(), CW, kBlock, W, out, W, g.acc ? "+=" : "=", sv);
    k.about = strf("%ssegment stage %d %%%u rows %ld -> [%ld, %ld] -> b%d%s", g.part == LOG ? "log " : "", g.stage, g.node, R, N, W,
                   out, g.acc ? " (+=)" : "");
    return k;
}

static Kernel extern_kernel(Lowering::State& S, const Region& g, const std::string& name) {
    const Node& n = S.N(g.node);
    const ExternCall& call = S.gi.externs[n.i[0]];
    const std::vector<uint32_t>& outs = extern_outputs(S.gi, g.node);
    Kernel k;
    auto in_buf = [&](size_t j) {
        uint32_t i = call.inputs[j];
        return ((call.op.act_mask >> j) & 1u) ? S.act_operand(i) : S.mem_buf(i);
    };
    if (call.op.launch) {
        k.native = call.op.launch, k.scratch_buf = g.scratch_buf, k.grid = call.op.grid;
        for (size_t j = 0; j < call.inputs.size(); j++) { int b = in_buf(j); k.in_bufs.push_back(b), k.use.reads.push_back(b); }
        for (uint32_t o : outs) { int b = S.dest[o]; k.out_bufs.push_back(b); if (b >= 0) k.use.writes.push_back(b); }
        if (g.scratch_buf >= 0) k.use.reads.push_back(g.scratch_buf), k.use.writes.push_back(g.scratch_buf);
        k.about = strf("%snative %s stage %d %%%u", g.part == LOG ? "log " : "", call.op.name.c_str(), g.stage, g.node);
        return k;
    }
    if (call.op.device.empty())
        fail(n.site, "extern %s has no device code (ExternOp::device) or native launcher (ExternOp::launch)", call.op.name.c_str());
    std::vector<int> pass;
    for (size_t j = 0; j < call.inputs.size(); j++) pass.push_back(add_karg(k, in_buf(j), false));
    for (uint32_t o : outs) pass.push_back(add_karg(k, S.dest[o], true));
    std::string s = strf("%s_x::%s(", name.c_str(), call.op.name.c_str());
    for (size_t j = 0; j < pass.size(); j++) s += strf("%sb%d", j ? ", " : "", pass[j]);
    k.body = s + ");\n";
    k.grid = call.op.grid > 0 ? call.op.grid : (int)std::max(1L, (S.N(outs[0]).shape.numel() + kBlock - 1) / kBlock);
    k.about = strf("%sextern %s stage %d %%%u blocks %d", g.part == LOG ? "log " : "", call.op.name.c_str(), g.stage, g.node, k.grid);
    return k;
}

static std::string region_about(const Lowering& L, const Region& g, bool fold) {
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

static void assemble(const Lowering& L, Kernel& k) {
    std::string sig;
    for (size_t a = 0; a < k.args.size(); a++) {
        sig += strf("%s%s%s* __restrict__ b%d", a ? ", " : "", k.written[a] ? "" : "const ",
                    buf_ctype(L.bufs[k.args[a]].dt), k.args[a]);
    }
    k.src = strf("extern \"C\" __global__ void __launch_bounds__(%d) %s(%s) {\n", k.block, k.name.c_str(), sig.c_str()) + k.body + "}\n";
}

std::vector<Kernel> generate(Lowering& L) {
    Lowering::State& S = *L.st_;
    std::vector<Kernel> ks;
    for (size_t l = 0; l < S.launches.size(); l++) {
        const Launch& la = S.launches[l];
        const Region& g = S.regions[la.region];
        std::string name = strf("ad_l%zu", l);
        Kernel k;
        if (g.kind == RegionKind::Gemm) {
            k = gemm_kernel(S, g);
        } else if (g.kind == RegionKind::Extern) {
            k = extern_kernel(S, g, name);
            if (!k.native) {
                k.name = name;
                assemble(L, k);
                const ExternCall& call = L.gi.externs[L.N(g.node).i[0]];
                std::string ns = "namespace " + name + "_x {\n";
                for (const auto& kv : call.op.consts) ns += strf("constexpr long %s = %ldL;\n", kv.first.c_str(), (long)kv.second);
                Site es = call.op.site.file ? call.op.site : L.N(g.node).site;
                if (es.file) ns += strf("#line %d \"%s\"\n", es.line, es.file);
                k.src = ns + call.op.device + "\n}\n" + k.src;
            }
        } else if (g.kind != RegionKind::Row) {
            k = g.kind == RegionKind::Segment ? segment_kernel(S, g)
              : g.kind == RegionKind::Bmm     ? (L.opt.wmma > 0 ? bmm_wmma_kernel(S, g) : bmm_kernel(S, g))
                                              : scan_kernel(S, g);
        } else {
            k = la.fold ? fold_kernel(L, g) : RowGen(S, g).kernel();
            k.about = region_about(L, g, la.fold);
            if (la.fold && k.grid == 1 && l + 1 < S.launches.size() && !S.launches[l + 1].fold) {
                Region next = S.regions[S.launches[l + 1].region];
                if (next.kind == RegionKind::Row && next.R == 1 && next.part == g.part) {
                    next.block = kBlock, next.rows_per_block = std::max(kBlock / next.threads, next.partials.empty() ? 1 : kRowTile);
                    Kernel k2 = RowGen(S, next).kernel();
                    for (size_t i = 0; i < k2.args.size(); i++) add_karg(k, k2.args[i], k2.written[i]);
                    k.use.reads.insert(k.use.reads.end(), k2.use.reads.begin(), k2.use.reads.end());
                    k.use.writes.insert(k.use.writes.end(), k2.use.writes.begin(), k2.use.writes.end());
                    k.body = "{\n" + k.body + "}\n__syncthreads();\n{\n" + k2.body + "}\n";
                    k.about += "; then " + region_about(L, next, false);
                    l++;
                }
            }
            std::vector<std::pair<int, char>> aw;
            for (size_t i = 0; i < k.args.size(); i++) aw.push_back({k.args[i], k.written[i]});
            std::sort(aw.begin(), aw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < aw.size(); i++) k.args[i] = aw[i].first, k.written[i] = aw[i].second;
        }
        k.name = name, k.log = g.part == LOG;
        if (g.kind != RegionKind::Gemm && g.kind != RegionKind::Extern) assemble(L, k);
        ks.push_back(std::move(k));
    }
    return ks;
}

CompiledPlan compile_plan(Graph& g, Tensor loss, const std::vector<Group*>& train,
                          const std::vector<Tensor>& input_grads, LowerOpts opt) {
    GraphImpl& gi = Access::of(g);
    std::vector<uint32_t> want;
    for (const Tensor& t : input_grads) want.push_back(node_of(gi, t, Site()));
    Lowering L(gi, opt);
    L.lower(loss.g_ ? node_of(gi, loss, Site()) : NONE, train, want);
    std::vector<Kernel> ks = generate(L);
    std::vector<LaunchUse> uses;
    for (const Kernel& k : ks) uses.push_back(k.use);
    plan_buffers(L, uses);

    CompiledPlan cp;
    cp.source = rtc_prelude();
    for (const Kernel& k : ks)
        if (k.gemm == GEMM_NONE && !k.native) cp.source += "// " + k.about + "\n" + k.src, cp.has_rtc = true;
    std::string s = strf("arena %ld bytes\n", L.arena_bytes);
    const char* kinds[] = {"arena", "input", "param", "grad", "param_act"};
    for (size_t b = 0; b < L.bufs.size(); b++) {
        const Buffer& x = L.bufs[b];
        const char* dts = x.dt == DType::Type ? "type" : x.dt == DType::I32 ? "i32" : x.dt == DType::U8 ? "u8" : "f32";
        s += strf("  b%zu %s %s%s %ld elems", b, kinds[x.kind], dts, x.result ? " result" : x.sink ? " sink" : "", x.elems);
        if (x.node != NONE) s += strf(" %%%u", x.node);
        if (x.kind == Buffer::Arena) s += strf(" @%ld live [%d, %d]", x.offset, x.first, x.last);
        s += "\n";
    }
    for (size_t li = 0; li < ks.size(); li++)
        s += strf("launch %zu %s grid %d x %d: %s\n", li, ks[li].name.c_str(), ks[li].grid, ks[li].block, ks[li].about.c_str());
    cp.plan = std::move(s), cp.arena_bytes = L.arena_bytes;
    for (const InputInfo& in : gi.inputs) cp.input_dev.push_back(in.dev), cp.input_node.push_back(in.node);
    for (const Param& p : gi.params) cp.param_group.push_back(p.group);
    cp.bufs = std::move(L.bufs), cp.ks = std::move(ks);
    cp.input_grads = std::move(L.input_grads), cp.outputs = std::move(L.outputs);
    cp.log_bufs = std::move(L.log_bufs), cp.log_names = std::move(L.log_names);
    return cp;
}

}  // namespace detail

std::string inspect_program(Graph& g, Tensor loss, std::vector<Group*> train, std::vector<Tensor> input_grads,
                            int cus, int wmma) {
    detail::LowerOpts opt{false, cus, wmma, true};
    detail::CompiledPlan cp = detail::compile_plan(g, loss, train, input_grads, opt);
    return cp.plan + "\n" + cp.source;
}

}  // namespace ad
