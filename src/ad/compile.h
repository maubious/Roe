// compile.h — lowering a graph to a launch list: regions, precision,
// rematerialization, row schedules, and the buffer plan. Host-only.
#pragma once

#include <cassert>
#include <map>
#include <tuple>

#include "ad/autodiff.h"
#include "ad/params.h"

namespace ad {
namespace detail {

enum class RegionKind : uint8_t { Gemm, Bmm, Row, Scan, Segment, Extern };
enum Part : uint8_t { MAIN, LOG };

constexpr int kBlock = 256;
constexpr int kRowTile = 16;
constexpr int kRowBlocksPerMp = 4;
constexpr int kMaxUnroll = 16;
constexpr int kPartialRegs = 16;
constexpr long kPartialSmem = 48 * 1024;
constexpr long kBlockSmem = 60 * 1024;
constexpr long kCacheSmem = 16 * 1024;
constexpr int kMaxCaches = 6;
constexpr int kCacheRegs = 16;
constexpr int kCacheRegBudget = 30;
#ifdef ROE_FP32
constexpr int kActBytes = 4;
#else
constexpr int kActBytes = 2;
#endif

// A materialized value. Arena buffers get an offset and a liveness interval
// from plan_buffers; results (logs, outputs, input gradients) live to the end.
struct Buffer {
    enum Kind : uint8_t { Arena, Input, ParamW, ParamG, ParamA } kind = Arena;
    uint32_t node = NONE;  // the node whose value (or gradient) it holds, for its dtype and the dump
    DType dt = DType::F32;
    long elems = 0;
    int index = -1;       // Input: input index; ParamW / ParamG / ParamA: parameter slot
    bool result = false;
    bool sink = false;
    bool act = false;
    int terms = 0;        // sink: how many writers
    long offset = -1;     // Arena: bytes into the arena; ParamW / ParamG / ParamA: elements into the group store
    int first = -1, last = -1;  // first writing and last reading launch
    long bytes() const { return elems * (dt == DType::U8 ? 1 : dt == DType::Act ? kActBytes : 4); }
};

struct Store {  // a row region writes node's value into buf
    uint32_t node;
    int buf;
    bool acc = false;
    uint32_t rows = NONE;  // store_rows: row r goes to row rows[r] of buf
};
struct PartialSet {  // SumRows nodes accumulated into one column set; the fold writes buf
    std::vector<uint32_t> sums;  // graph order; same per-row element count
    int buf;
    long cols = 0, col0 = 0;
    bool acc = false;
};
struct Region {
    RegionKind kind = RegionKind::Row;
    Part part = MAIN;
    int stage = 0, R = 1;
    uint32_t first_node = NONE;     // ordering tie-break
    std::vector<uint32_t> reduces;  // in-row reductions computed here, graph order
    std::vector<Store> stores;
    std::vector<PartialSet> partials;
    long part_cols = 0;
    int part_buf = -1;  // [blocks, part_cols] partials, summed by the fold launch
    int threads = 0, block = 0, rows_per_block = 0, blocks = 0;  // Row schedule
    uint32_t node = NONE;  // Gemm, Bmm, Segment, Scan: its node; Extern: the call
    bool acc = false;       // Gemm, Bmm, Segment, Scan: adds into its output (a sink's later term)
    int scratch_buf = -1;   // Extern with scratch_bytes > 0: temporary arena buffer
};
struct Launch {
    int region;
    bool fold;  // the fixed-order fold of the region's partials
};

struct LowerOpts {
    bool unfused = false;
    int cus = 0;
    int wmma = -1;
};

inline bool is_launch_out(Op op) {
    switch (op) {
    case Op::SumRows: case Op::EmbedGrad: case Op::ExternOut:
    case Op::Linear: case Op::GemmDx: case Op::GemmDw: case Op::Bmm:
    case Op::Scan: case Op::ScanRev: return true;
    default: return false;
    }
}
inline bool is_gemm(Op op) { return op == Op::Linear || op == Op::GemmDx || op == Op::GemmDw; }
inline bool is_leaf_value(Op op) { return op == Op::Input || op == Op::Param; }
inline bool is_literal(Op op) { return op == Op::Const || op == Op::Iota; }
inline long row_elems(Shape s) { return s.numel() / s.d[0]; }

// Does consumer c read input slot j only at c's own row (same index on axis 0)?
inline bool same_row(const GraphImpl& gi, const Node& c, int j) {
    const Node& x = gi.nodes[c.in[j]];
    bool aligned = x.shape.rank == c.shape.rank && x.shape.d[0] == c.shape.d[0];
    switch (c.op) {
    case Op::Reshape: return x.shape.d[0] == c.shape.d[0];  // a row keeps its elements
    case Op::Permute: return (c.i[0] & 3) == 0;
    case Op::Slice: case Op::Pad: case Op::Concat: return c.i[0] != 0 && aligned;
    case Op::Gather: return j == 0 ? c.i[0] != 0 && aligned : aligned;
    case Op::Embed: case Op::TableLookup: return j == 1 && aligned;
    case Op::Normal: case Op::ScanPrev: return false;
    default: return aligned;
    }
}

struct Dep {
    uint32_t node;
    bool same_row;  // read only at the anchor's own row
    bool mem;       // read from memory (leaf, launch output, stored value)
};

struct Lowering {
    GraphImpl& gi;
    LowerOpts opt;
    std::vector<char> live_main, live_log;
    std::vector<int> users;          // live consumers, sinks excluded
    std::vector<int> holds;          // node -> the buffer a reader finds its value in
    std::vector<int> dest;           // launch output -> the buffer its launch writes
    std::vector<int8_t> store_part;  // the part that writes holds[node] (-1: none yet)
    std::vector<int> leaf_buf;       // leaf node -> its Input / ParamW buffer
    std::vector<int> act_buf;        // GEMM operand -> the act_t buffer the GEMM reads
    std::vector<Buffer> bufs;
    std::vector<Region> regions;
    std::vector<Launch> launches;
    std::vector<int> log_bufs;  // log j -> its buffer
    std::vector<std::string> log_names;
    std::vector<std::pair<std::string, int>> outputs;
    std::vector<std::pair<uint32_t, int>> input_grads;  // input node -> buffer
    long arena_bytes = 0;

    struct StoreReq {
        uint32_t node;
        int buf;
        Part part;
        uint32_t rows = NONE;
    };
    std::vector<StoreReq> store_reqs;
    std::vector<int> stage[2], region[2];
    std::map<std::tuple<int, int, int, long>, int> region_key;
    std::map<std::pair<uint32_t, int>, int> store_stage;

    Lowering(GraphImpl& g, LowerOpts o) : gi(g), opt(o) {}

    const Node& N(uint32_t k) const { return gi.nodes[k]; }
    int new_buf(Buffer b) {
        bufs.push_back(b);
        return (int)bufs.size() - 1;
    }
    int arena_buf(uint32_t node, bool result) {
        Buffer b;
        b.node = node, b.dt = N(node).dt, b.elems = N(node).shape.numel(), b.result = result;
        return new_buf(b);
    }
    int mem_buf(uint32_t k) {
        const Node& n = N(k);
        if (n.op == Op::Input || n.op == Op::Param) {
            if (leaf_buf[k] < 0) {
                Buffer b;
                b.node = k, b.dt = n.dt, b.elems = n.shape.numel(), b.index = (int)n.i[0];
                if (n.op == Op::Input) {
                    b.kind = Buffer::Input;
                } else {
                    const Param& p = gi.params[n.i[0]];
                    if (!p.group->dev_w) fail(n.site, "parameter group %s has no device store", p.group->name.c_str());
                    b.kind = Buffer::ParamW, b.offset = p.group->specs[p.id].offset;
                }
                leaf_buf[k] = new_buf(b);
            }
            return leaf_buf[k];
        }
        assert(holds[k] >= 0);
        return holds[k];
    }
    // where a GEMM finds operand k as act_t: a parameter's act_t shadow, an
    // act-typed input or launch output itself, else an act_t copy a row region stores
    int act_operand(uint32_t k) {
        if (act_buf[k] >= 0) return act_buf[k];
        uint32_t base = k;
        while (N(base).op == Op::Reshape) base = N(base).in[0];
        const Node& nb = N(base);
        if (nb.op == Op::Param) {
            if (act_buf[base] >= 0) return act_buf[k] = act_buf[base];
            const Param& p = gi.params[nb.i[0]];
            if (!p.group->dev_wa) fail(nb.site, "parameter group %s has no act_t shadow for its GEMMs", p.group->name.c_str());
            Buffer b;
            b.kind = Buffer::ParamA, b.node = base, b.dt = DType::Act, b.elems = nb.shape.numel(), b.index = (int)nb.i[0];
            b.offset = p.group->specs[p.id].offset;
            return act_buf[k] = act_buf[base] = new_buf(b);
        }
        bool same_bits = nb.dt == DType::Act;
#ifdef ROE_FP32
        same_bits = same_bits || nb.dt == DType::F32;
#endif
        if (same_bits && (nb.op == Op::Input || is_launch_out(nb.op))) return act_buf[k] = mem_buf(base);
        Buffer b;
        b.node = k, b.dt = DType::Act, b.act = true, b.elems = N(k).shape.numel();
        return act_buf[k] = new_buf(b);
    }

    void lower(uint32_t loss, const std::vector<Group*>& train, const std::vector<uint32_t>& grads_of);
    void sinks(uint32_t loss, const std::vector<Group*>& train, const std::vector<uint32_t>& grads_of);
    void partition();
    void rematerialize();
    void assign_precision();
    void order_launches();
    void schedule();

    void deps(uint32_t root, bool from_inputs, std::vector<Dep>& out) const;
    int ready(uint32_t k, Part p);  // the first stage at which k's value is in memory
    int stage_anchor(const std::vector<Dep>& d, Part p, int R);
    int stage_red(uint32_t r, Part p);
    int stage_store(uint32_t v, int buf, Part p, uint32_t rows = NONE);
    int stage_partial(uint32_t s, Part p);
    int stage_gemm(uint32_t k);
    int stage_bmm(uint32_t k);
    int stage_segment(uint32_t k);
    int stage_extern(uint32_t k);
    int stage_scan(uint32_t k);
    int ready_act(uint32_t k, Part p);
    int region_for(Part p, int R, int st, uint32_t anchor, RegionKind kind = RegionKind::Row);
    void must_store(uint32_t r, Part p);
};

inline void count_users(const GraphImpl& gi, const std::vector<char>& live, std::vector<int>& users) {
    users.assign(gi.nodes.size(), 0);
    for (size_t k = 0; k < gi.nodes.size(); k++) {
        if (!live[k] || info(gi.nodes[k].op).kind == OpKind::Sink) continue;
        for (uint32_t i : node_inputs(gi, gi.nodes[k])) users[i]++;
    }
}

// Split gradients into terms across direct-accumulating launches (folds, GEMMs, bmm, segment, scan_rev).
inline void Lowering::sinks(uint32_t loss, const std::vector<Group*>& train, const std::vector<uint32_t>& grads_of) {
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
            fail(n.site, "a gradient is asked of something that is not an f32 / act input");
        if (loss != NONE && k <= loss && !(n.flags & NF_NONDIFF)) wrt.push_back(k);
    }
    Adjoints adj;
    if (loss != NONE) adj = backward(gi, loss, wrt);
    auto adjoint = [&](uint32_t k) { return k < adj.of.size() ? adj.of[k] : NONE; };

    struct Raw {
        uint32_t value;
        int buf;
        bool grad;
        Part part;
        uint32_t rows = NONE;
    };
    std::vector<Raw> raw;
    for (uint32_t k : wrt) {
        const Node& n = N(k);
        if (n.op != Op::Param || adjoint(k) == NONE) continue;
        const Param& p = gi.params[n.i[0]];
        if (!p.group->dev_w || !p.group->dev_g) fail(n.site, "parameter group %s has no device store", p.group->name.c_str());
        Buffer b;
        b.kind = Buffer::ParamG, b.node = k, b.index = (int)n.i[0], b.elems = n.shape.numel(), b.sink = true;
        b.offset = p.group->specs[p.id].offset;
        raw.push_back({adjoint(k), new_buf(b), true, MAIN});
    }
    for (uint32_t k : grads_of) {
        uint32_t d = adjoint(k);
        if (d == NONE) d = expand(gi, konst(gi, 0.0, N(k).site), N(k).shape, N(k).site);
        Buffer b;
        b.node = k, b.elems = N(k).shape.numel(), b.result = true, b.sink = true;
        int bi = new_buf(b);
        input_grads.push_back({k, bi});
        raw.push_back({d, bi, true, MAIN});
    }
    for (const Named& o : gi.outputs) {
        int bi = arena_buf(N(o.node).in[0], true);
        outputs.push_back({o.name, bi});
        raw.push_back({N(o.node).in[0], bi, false, MAIN});
    }
    for (uint32_t k : gi.stores) {  // store_rows: into the destination input's own buffer
        const Node& n = N(k);
        Buffer b;
        b.kind = Buffer::Input, b.node = n.in[2], b.dt = DType::F32, b.elems = N(n.in[2]).shape.numel();
        b.index = (int)N(n.in[2]).i[0];
        raw.push_back({n.in[0], new_buf(b), false, MAIN, n.in[1]});
    }
    for (const Named& l : gi.logs) {
        Buffer b;
        b.node = N(l.node).in[0], b.elems = 1, b.result = true;
        int bi = new_buf(b);
        log_bufs.push_back(bi), log_names.push_back(l.name);
        raw.push_back({N(l.node).in[0], bi, false, LOG});
    }

    std::vector<uint32_t> roots;
    std::vector<int> raw_refs(gi.nodes.size(), 0);
    for (const Raw& r : raw) roots.push_back(r.value), raw_refs[r.value]++;
    count_users(gi, live_from(gi, roots), users);

    struct Term {
        uint32_t node;
        int buf;
        Part part;
        bool launch;  // its own launch writes it into buf
        uint32_t rows = NONE;
    };
    std::vector<Term> terms;
    for (const Raw& r : raw) {
        if (!r.grad || opt.unfused) {
            terms.push_back({r.value, r.buf, r.part, false, r.rows});
            continue;
        }
        Shape to = N(r.value).shape;
        std::vector<uint32_t> leaves;
        std::function<void(uint32_t, bool)> split = [&](uint32_t d, bool top) {
            const Node& n = N(d);
            bool own = top ? (users[d] == 0 && raw_refs[d] == 1) : (users[d] == 1 && raw_refs[d] == 0);
            if (own && n.op == Op::Add && same_shape(N(n.in[0]).shape, n.shape) && same_shape(N(n.in[1]).shape, n.shape))
                split(n.in[0], false), split(n.in[1], false);
            else if (own && n.op == Op::Reshape)
                split(n.in[0], false);
            else
                leaves.push_back(d);
        };
        split(r.value, true);
        uint32_t rest = NONE;
        for (uint32_t t : leaves) {
            Op op = N(t).op;
            bool can_acc = op == Op::SumRows || op == Op::GemmDx || op == Op::GemmDw || op == Op::Bmm ||
                           op == Op::EmbedGrad || op == Op::ScanRev;
            bool sole = t == r.value ? (users[t] == 0 && raw_refs[t] == 1) : (users[t] == 1 && raw_refs[t] == 0);
            if (can_acc && sole) {
                terms.push_back({t, r.buf, r.part, true});
                continue;
            }
            uint32_t v = reshape(gi, t, to, N(t).site);
            rest = rest == NONE ? v : binary(gi, Op::Add, rest, v, N(t).site);
        }
        if (rest != NONE) terms.push_back({rest, r.buf, r.part, false});
    }

    std::vector<uint32_t> main_roots, log_roots;
    for (const Term& t : terms) (t.part == MAIN ? main_roots : log_roots).push_back(t.node);
    live_main = live_from(gi, main_roots);
    live_log = live_from(gi, log_roots);
    size_t nn = gi.nodes.size();
    std::vector<char> all(nn);
    for (size_t k = 0; k < nn; k++) all[k] = live_main[k] || live_log[k];
    count_users(gi, all, users);
    holds.assign(nn, -1), dest.assign(nn, -1), store_part.assign(nn, -1), leaf_buf.assign(nn, -1), act_buf.assign(nn, -1);
    for (int p = 0; p < 2; p++) stage[p].assign(nn, -1), region[p].assign(nn, -1);

    for (const Term& t : terms) bufs[t.buf].terms++;
    for (const Term& t : terms) {
        Op op = N(t.node).op;
        if (t.launch) {
            dest[t.node] = t.buf;
        } else if (t.rows != NONE) {
            store_reqs.push_back({t.node, t.buf, t.part, t.rows});
        } else if (bufs[t.buf].terms == 1 && holds[t.node] < 0 && op != Op::Input && op != Op::Param &&
                   op != Op::Const && op != Op::Iota) {
            holds[t.node] = t.buf;
            if (is_launch_out(op)) dest[t.node] = t.buf;
            else store_reqs.push_back({t.node, t.buf, t.part});
        } else {
            store_reqs.push_back({t.node, t.buf, t.part});
        }
    }

    for (size_t k = 0; opt.unfused && k < nn; k++) {
        Op op = N(k).op;
        if (!all[k] || holds[k] >= 0 || op == Op::Input || op == Op::Param || op == Op::Const || op == Op::Iota ||
            is_launch_out(op) || op == Op::Extern || info(op).kind == OpKind::Sink)
            continue;
        holds[k] = arena_buf((uint32_t)k, false);
        store_reqs.push_back({(uint32_t)k, holds[k], live_main[k] ? MAIN : LOG});
    }
    for (size_t k = 0; k < nn; k++)
        if (all[k] && is_launch_out(N(k).op) && dest[k] < 0) holds[k] = dest[k] = arena_buf((uint32_t)k, false);
}

// ------------------------------------------------------------- staging
// The memory and reduction dependencies of an anchor's per-row value: a
// walk through the recomputed (inline) nodes.
inline void Lowering::deps(uint32_t root, bool from_inputs, std::vector<Dep>& out) const {
    std::vector<uint8_t> seen(gi.nodes.size(), 0);
    std::function<void(uint32_t, bool, bool)> walk = [&](uint32_t m, bool sr, bool is_root) {
        uint8_t bit = sr ? 1 : 2;
        if (seen[m] & bit) return;
        seen[m] |= bit;
        const Node& n = N(m);
        if (n.op == Op::Const || n.op == Op::Iota) return;
        bool is_red = n.op == Op::Sum || n.op == Op::ReduceMax || n.op == Op::ArgMax;
        bool inline_node = !is_red && !is_launch_out(n.op) && n.op != Op::Input && n.op != Op::Param;
        if (!(is_root && (from_inputs || inline_node))) {
            if (!inline_node) {
                out.push_back({m, sr, !is_red || opt.unfused});
                return;
            }
            if (opt.unfused) {
                out.push_back({m, sr, true});
                return;
            }
        }
        bool rows = is_root && n.op == Op::SumRows;
        for (int j = 0; j < 3; j++)
            if (n.in[j] != NONE) walk(n.in[j], rows || (sr && same_row(gi, n, j)), false);
        if (n.op == Op::ScanPrev)
            for (uint32_t i : {gi.seq.env.id_, gi.seq.done.id_, gi.seq.trunc.id_}) walk(i, false, false);
    };
    walk(root, true, true);
}

inline int Lowering::region_for(Part p, int R, int st, uint32_t anchor, RegionKind kind) {
    bool own = opt.unfused || kind != RegionKind::Row;
    auto key = own ? std::make_tuple((int)p, -1, (int)kind, (long)anchor) : std::make_tuple((int)p, R, st, -1L);
    auto it = region_key.find(key);
    if (it != region_key.end()) {
        Region& rg = regions[it->second];
        rg.first_node = std::min(rg.first_node, anchor);
        return it->second;
    }
    Region rg;
    rg.kind = kind, rg.part = p, rg.stage = st, rg.R = R, rg.first_node = anchor;
    regions.push_back(rg);
    region_key[key] = (int)regions.size() - 1;
    return (int)regions.size() - 1;
}

inline void Lowering::must_store(uint32_t r, Part p) {
    if (store_part[r] == MAIN || store_part[r] == (int8_t)p) return;
    stage_red(r, p);
    if (holds[r] < 0) holds[r] = arena_buf(r, false);
    store_part[r] = (int8_t)p;
    regions[region[p][r]].stores.push_back({r, holds[r]});
}

inline int Lowering::ready(uint32_t k, Part p) {
    const Node& n = N(k);
    if (n.op == Op::Input || n.op == Op::Param) return 0;
    if (n.op == Op::SumRows) return stage_partial(k, live_main[k] ? MAIN : LOG) + 1;
    if (n.op == Op::Linear || n.op == Op::GemmDx || n.op == Op::GemmDw) return stage_gemm(k) + 1;
    if (n.op == Op::Bmm) return stage_bmm(k) + 1;
    if (n.op == Op::EmbedGrad) return stage_segment(k) + 1;
    if (n.op == Op::ExternOut) return stage_extern(n.in[0]) + 1;
    if (n.op == Op::Scan || n.op == Op::ScanRev) return stage_scan(k) + 1;
    Part q = store_part[k] >= 0 ? (Part)store_part[k] : p;
    if (n.op == Op::Sum || n.op == Op::ReduceMax || n.op == Op::ArgMax) {
        must_store(k, q);
        return stage_red(k, (Part)store_part[k]) + 1;
    }
    return stage_store(k, mem_buf(k), q) + 1;
}

inline int Lowering::stage_anchor(const std::vector<Dep>& ds, Part p, int R) {
    struct Red {
        uint32_t node;
        bool cross;
    };
    std::vector<Red> reds;
    int s = 0;
    for (const Dep& d : ds) {
        if (d.mem) {
            s = std::max(s, ready(d.node, p));
            continue;
        }
        if (p == LOG && store_part[d.node] == MAIN) {
            s = std::max(s, stage_red(d.node, MAIN) + 1);
            continue;
        }
        int sb = stage_red(d.node, p);
        bool cross = N(d.node).shape.d[0] != R || !d.same_row;
        s = std::max(s, sb + (cross ? 1 : 0));
        reds.push_back({d.node, cross});
    }
    for (const Red& r : reds)
        if (r.cross || stage[p][r.node] != s) must_store(r.node, p);
    return s;
}

inline int Lowering::stage_red(uint32_t r, Part p) {
    if (stage[p][r] >= 0) return stage[p][r];
    std::vector<Dep> ds;
    deps(r, true, ds);
    int s = stage_anchor(ds, p, N(r).shape.d[0]);
    stage[p][r] = s;
    int rg = region_for(p, N(r).shape.d[0], s, r);
    region[p][r] = rg;
    regions[rg].reduces.push_back(r);
    return s;
}

inline int Lowering::stage_store(uint32_t v, int buf, Part p, uint32_t rows) {
    auto key = std::make_pair(v, buf);
    auto it = store_stage.find(key);
    if (it != store_stage.end()) return it->second;
    int s, rg;
    if (N(v).op == Op::Sum || N(v).op == Op::ReduceMax || N(v).op == Op::ArgMax) {
        s = stage_red(v, p);
        rg = region[p][v];
    } else {
        std::vector<Dep> ds;
        deps(v, false, ds);
        s = stage_anchor(ds, p, N(v).shape.d[0]);
        rg = region_for(p, N(v).shape.d[0], s, v);
    }
    if (holds[v] == buf && store_part[v] < 0) store_part[v] = (int8_t)p;
    regions[rg].stores.push_back({v, buf, false, rows});
    store_stage[key] = s;
    return s;
}

inline int Lowering::stage_partial(uint32_t sr, Part p) {
    if (stage[p][sr] >= 0) return stage[p][sr];
    std::vector<Dep> ds;
    deps(sr, true, ds);
    int R = N(N(sr).in[0]).shape.d[0];
    int s = stage_anchor(ds, p, R);
    stage[p][sr] = s;
    int rg = region_for(p, R, s, sr);
    region[p][sr] = rg;
    Region& g = regions[rg];
    int d = dest[sr];
    for (PartialSet& ps : g.partials)
        if (ps.buf == d && bufs[d].sink) {
            ps.sums.push_back(sr);
            return s;
        }
    g.partials.push_back({{sr}, d});
    return s;
}

inline int Lowering::stage_gemm(uint32_t k) {
    Part p = live_main[k] ? MAIN : LOG;
    if (stage[p][k] >= 0) return stage[p][k];
    const Node& n = N(k);
    int s = std::max(ready_act(n.in[0], p), ready_act(n.in[1], p));
    if (n.op == Op::Linear) s = std::max(s, ready(n.in[2], p));
    stage[p][k] = s;
    int rg = region_for(p, n.shape.d[0], s, k, RegionKind::Gemm);
    region[p][k] = rg;
    regions[rg].node = k;
    return s;
}

inline int Lowering::stage_bmm(uint32_t k) {
    Part p = live_main[k] ? MAIN : LOG;
    if (stage[p][k] >= 0) return stage[p][k];
    const Node& n = N(k);
    int s = std::max(ready_act(n.in[0], p), ready_act(n.in[1], p));
    stage[p][k] = s;
    int rg = region_for(p, n.shape.d[0], s, k, RegionKind::Bmm);
    region[p][k] = rg;
    regions[rg].node = k;
    return s;
}

inline int Lowering::stage_segment(uint32_t k) {
    Part p = live_main[k] ? MAIN : LOG;
    if (stage[p][k] >= 0) return stage[p][k];
    const Node& n = N(k);
    int s = 0;
    for (uint32_t i : {n.in[0], n.in[1]}) {
        if (N(i).op == Op::Const || N(i).op == Op::Iota) fail(n.site, "embed_grad: a constant operand");
        if (N(i).op != Op::Input && N(i).op != Op::Param && !is_launch_out(N(i).op) && holds[i] < 0)
            holds[i] = arena_buf(i, false);
        s = std::max(s, ready(i, p));
    }
    stage[p][k] = s;
    int rg = region_for(p, n.shape.d[0], s, k, RegionKind::Segment);
    region[p][k] = rg;
    regions[rg].node = k;
    return s;
}

inline int Lowering::stage_extern(uint32_t k) {
    Part p = live_main[k] ? MAIN : LOG;
    if (stage[p][k] >= 0) return stage[p][k];
    const Node& n = N(k);
    const ExternCall& call = gi.externs[n.i[0]];
    int s = 0;
    for (size_t j = 0; j < call.inputs.size(); j++) {
        uint32_t i = call.inputs[j];
        if (N(i).op == Op::Const || N(i).op == Op::Iota)
            fail(n.site, "extern %s: a constant input (pass it as a graph input)", call.op.name.c_str());
        if ((call.op.act_mask >> j) & 1u) {
            s = std::max(s, ready_act(i, p));
            continue;
        }
        if (N(i).op != Op::Input && N(i).op != Op::Param && !is_launch_out(N(i).op) && holds[i] < 0)
            holds[i] = arena_buf(i, false);
        s = std::max(s, ready(i, p));
    }
    if (!call.op.launch) {
        for (uint32_t o : extern_outputs(gi, k))
            if (dest[o] < 0) holds[o] = dest[o] = arena_buf(o, false);
    }
    stage[p][k] = s;
    int rg = region_for(p, 1, s, k, RegionKind::Extern);
    region[p][k] = rg;
    regions[rg].node = k;
    if (call.op.scratch_bytes > 0) {
        Buffer sb;
        sb.dt = DType::U8, sb.elems = call.op.scratch_bytes;
        regions[rg].scratch_buf = new_buf(sb);
    }
    return s;
}

inline int Lowering::stage_scan(uint32_t k) {
    Part p = live_main[k] ? MAIN : LOG;
    if (stage[p][k] >= 0) return stage[p][k];
    int s = 0;
    for (uint32_t i : node_inputs(gi, N(k))) {
        const Node& ni = N(i);
        if (ni.op == Op::Const || ni.op == Op::Iota)
            fail(ni.site, "a scan operand is a constant: broadcast it to the state's shape");
        if (ni.op != Op::Input && ni.op != Op::Param && !is_launch_out(ni.op) && holds[i] < 0)
            holds[i] = arena_buf(i, false);
        mem_buf(i);
        s = std::max(s, ready(i, p));
    }
    stage[p][k] = s;
    int rg = region_for(p, N(k).shape.d[0], s, k, RegionKind::Scan);
    region[p][k] = rg;
    regions[rg].node = k;
    return s;
}
inline int Lowering::ready_act(uint32_t k, Part p) {
    int b = act_operand(k);
    uint32_t base = k;
    while (N(base).op == Op::Reshape) base = N(base).in[0];
    if (N(base).op == Op::Param) return 0;
    if (!bufs[b].act) return ready(base, p);
    return stage_store(k, b, p) + 1;
}

inline void Lowering::partition() {
    for (Part p : {MAIN, LOG}) {
        const std::vector<char>& live = p == MAIN ? live_main : live_log;
        for (const StoreReq& s : store_reqs)
            if (s.part == p) stage_store(s.node, s.buf, p, s.rows);
        for (size_t k = 0; k < gi.nodes.size(); k++) {
            if (!live[k] || (p == LOG && live_main[k])) continue;
            Op op = N(k).op;
            if (op == Op::SumRows) stage_partial((uint32_t)k, p);
            if (op == Op::Linear || op == Op::GemmDx || op == Op::GemmDw) stage_gemm((uint32_t)k);
            if (op == Op::Bmm) stage_bmm((uint32_t)k);
            if (op == Op::EmbedGrad) stage_segment((uint32_t)k);
            if (op == Op::Extern) stage_extern((uint32_t)k);
            if (op == Op::Scan || op == Op::ScanRev) stage_scan((uint32_t)k);
        }
    }
}

inline void Lowering::rematerialize() {
    for (Region& g : regions) {
        if (g.kind != RegionKind::Row) continue;
        std::sort(g.reduces.begin(), g.reduces.end());
        g.reduces.erase(std::unique(g.reduces.begin(), g.reduces.end()), g.reduces.end());
        std::stable_sort(g.stores.begin(), g.stores.end(),
                         [](const Store& a, const Store& b) { return a.node != b.node ? a.node < b.node : a.buf < b.buf; });
        auto same = [](const Store& a, const Store& b) { return a.node == b.node && a.buf == b.buf; };
        g.stores.erase(std::unique(g.stores.begin(), g.stores.end(), same), g.stores.end());
        long col = 0;
        for (PartialSet& ps : g.partials) {
            ps.col0 = col, ps.cols = N(N(ps.sums[0]).in[0]).shape.numel() / N(N(ps.sums[0]).in[0]).shape.d[0];
            col += ps.cols;
        }
        g.part_cols = col;
    }
}

inline void Lowering::assign_precision() {
    for (Buffer& b : bufs) {
        if (b.kind != Buffer::Arena) continue;
        b.dt = b.act ? DType::Act : b.sink ? DType::F32 : b.node == NONE ? b.dt : N(b.node).dt;
    }
    for (int bi : log_bufs) bufs[bi].dt = DType::F32;
}

inline void Lowering::order_launches() {
    std::vector<int> order(regions.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const Region &x = regions[a], &y = regions[b];
        if (x.stage != y.stage) return x.stage < y.stage;
        if (x.part != y.part) return x.part < y.part;
        return x.first_node < y.first_node;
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
    std::vector<char> written(bufs.size(), 0);
    auto write = [&](int b) {
        bool acc = written[b];
        assert(!acc || bufs[b].sink);
        written[b] = 1;
        return acc;
    };
    for (const Launch& l : launches) {
        Region& g = regions[l.region];
        if (!l.fold)
            for (Store& s : g.stores) s.acc = write(s.buf);
        if (g.kind == RegionKind::Gemm || g.kind == RegionKind::Bmm || g.kind == RegionKind::Segment || g.kind == RegionKind::Scan)
            g.acc = write(dest[g.node]);
        if (l.fold)
            for (PartialSet& ps : g.partials) ps.acc = write(ps.buf);
    }
}

inline bool lane_reduce(const GraphImpl& gi, const Node& r) {
    Shape x = gi.nodes[r.in[0]].shape;
    for (int a = (int)r.i[0] + 1; a < x.rank; a++)
        if (x.d[a] != 1) return false;
    return (r.shape.numel() / r.shape.d[0]) <= kMaxUnroll;
}
inline void Lowering::schedule() {
    for (Region& g : regions) {
        if (g.kind != RegionKind::Row) continue;
        long lane = 1;
        for (uint32_t r : g.reduces) {
            const Node& n = N(r);
            lane = std::max(lane, lane_reduce(gi, n) ? (long)N(n.in[0]).shape.d[n.i[0]] : (n.shape.numel() / n.shape.d[0]));
        }
        for (const Store& s : g.stores) {
            long re = N(s.node).shape.numel() / N(s.node).shape.d[0];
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
        int G = kBlock / T, rpb = G;
        auto blocks = [&](int r) { return (g.R + r - 1) / r; };
        if (g.partials.empty()) {
            while (opt.cus > 0 && G > 1 && G * T > 32 && blocks(G) < 2 * opt.cus) G /= 2;
            rpb = G;
        } else {
            // a block's groups loop over a tile of rows, each block writes one partial row: up to
            // kRowTile rows per block, fewer (then smaller blocks) while the grid leaves CUs idle
            rpb = std::max(G, std::min(kRowTile, ((g.R + G - 1) / G) * G));
            long want = (long)kRowBlocksPerMp * opt.cus;
            while (opt.cus > 0 && blocks(rpb) < want) {
                if (rpb > G) rpb /= 2;
                else if (G > 1 && G * T > 32) G /= 2, rpb = G;
                else break;
            }
        }
        g.threads = T, g.block = G * T;
        g.rows_per_block = rpb;
        g.blocks = (g.R + g.rows_per_block - 1) / g.rows_per_block;
        if (!g.partials.empty()) {
            Buffer b;
            b.elems = (long)g.blocks * g.part_cols;
            g.part_buf = new_buf(b);
        }
    }
}

inline void Lowering::lower(uint32_t loss, const std::vector<Group*>& train, const std::vector<uint32_t>& grads_of) {
    sinks(loss, train, grads_of);
    partition();
    rematerialize();
    schedule();
    assign_precision();
    order_launches();
}

// First-fit inclusive-liveness buffer allocation into one 256-byte aligned arena.
struct LaunchUse {
    std::vector<int> reads, writes;
};
inline void plan_buffers(Lowering& L, const std::vector<LaunchUse>& use) {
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
    std::vector<int> tmp;
    for (size_t i = 0; i < B.size(); i++)
        if (B[i].kind == Buffer::Arena && !B[i].result && B[i].first >= 0) tmp.push_back((int)i);
    std::sort(tmp.begin(), tmp.end(), [&](int a, int b) {
        if (B[a].bytes() != B[b].bytes()) return B[a].bytes() > B[b].bytes();
        if (B[a].first != B[b].first) return B[a].first < B[b].first;
        return a < b;
    });
    std::vector<int> placed;
    long end = base;
    for (int i : tmp) {
        long o = base, sz = up(B[i].bytes());
        for (bool moved = true; moved;) {
            moved = false;
            for (int j : placed) {
                bool time = B[i].first <= B[j].last && B[j].first <= B[i].last;
                bool space = o < B[j].offset + up(B[j].bytes()) && B[j].offset < o + sz;
                if (time && space) o = B[j].offset + up(B[j].bytes()), moved = true;
            }
        }
        B[i].offset = o;
        placed.push_back(i);
        end = std::max(end, o + sz);
    }
    L.arena_bytes = std::max(end, A);
    for (size_t l = 0; l < use.size(); l++) {
        std::vector<int> all = use[l].reads;
        all.insert(all.end(), use[l].writes.begin(), use[l].writes.end());
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        for (size_t a = 0; a < all.size(); a++)
            for (size_t b = a + 1; b < all.size(); b++) {
                const Buffer &x = B[all[a]], &y = B[all[b]];
                if (x.kind != Buffer::Arena || y.kind != Buffer::Arena || x.offset < 0 || y.offset < 0) continue;
                assert(!(x.offset < y.offset + y.bytes() && y.offset < x.offset + x.bytes()));
            }
    }
}

}  // namespace detail
}  // namespace ad
