// launch.h — ProgramImpl: lower, codegen, plan, JIT, allocate, run, and profile.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ad/codegen.h"
#include "ad/compile.h"
#include "ad/jit.h"
#include "ad/program.h"
#include "gemm.cuh"
#include "gpu.h"

namespace ad {
namespace detail {

struct ProgramImpl {
    std::vector<Buffer> bufs;
    std::vector<Kernel> ks;
    std::vector<gpuFunction_t> fns;
    Jit jit;
    GemmLane* lane = nullptr;
    char* arena = nullptr;
    long arena_bytes = 0;
    std::vector<const void*> input_dev;
    std::vector<uint32_t> input_node;
    std::vector<Group*> param_group;
    std::vector<std::pair<uint32_t, int>> input_grads;
    std::vector<std::pair<std::string, int>> outputs;
    std::vector<int> log_bufs;
    std::vector<std::string> log_names;
    std::string source, plan;

    ProgramImpl() = default;
    ProgramImpl(const ProgramImpl&) = delete;
    ~ProgramImpl() {
        if (arena) (void)gpuFree(arena);
        if (jit.mod) (void)gpuModuleUnload(jit.mod);
    }

    void* ptr(int b, const Feed& feed) const {
        const Buffer& x = bufs[b];
        switch (x.kind) {
        case Buffer::Arena: return arena + x.offset;
        case Buffer::ParamW: return param_group[x.index]->dev_w + x.offset;
        case Buffer::ParamG: return param_group[x.index]->dev_g + x.offset;
        case Buffer::ParamA: return (char*)param_group[x.index]->dev_wa + x.offset * kActBytes;
        case Buffer::Input: {
            const void* p = input_dev[x.index];
            if (!feed.v.empty()) {
                uint32_t id = input_node[x.index];
                for (const auto& f : feed.v)
                    if (f.first == id) p = f.second;
            }
            if (!p) fail(Site(), "input %u has no device pointer (Graph::input dev or a Feed)", input_node[x.index]);
            return const_cast<void*>(p);
        }
        }
        return nullptr;
    }

    void run_one(size_t l, gpuStream_t st, const Feed& feed, std::vector<void*>& vals, std::vector<void*>& argp) const {
        const Kernel& k = ks[l];
        if (k.gemm != GEMM_NONE) {
            const act_t *p0 = (const act_t*)ptr(k.args[0], feed), *p1 = (const act_t*)ptr(k.args[1], feed);
            void* out = ptr(k.args[2], feed);
            switch (k.gemm) {
            case GEMM_OP_FWD: gemm_fwd(lane, p0, p1, (const float*)ptr(k.args[3], feed), (float*)out, k.gB, k.gin, k.gout, st); break;
            case GEMM_OP_FWD16: gemm_fwd16(lane, p0, p1, (const float*)ptr(k.args[3], feed), (act_t*)out, k.gB, k.gin, k.gout, st); break;
            case GEMM_OP_DX: gemm_dx(lane, p0, p1, (float*)out, k.gB, k.gin, k.gout, k.beta, st); break;
            default: gemm_dw(lane, p0, p1, (float*)out, k.gB, k.gin, k.gout, k.beta, st); break;
            }
            return;
        }
        if (k.native) {
            const void* in_ptrs[32];
            void* out_ptrs[32];
            assert(k.in_bufs.size() <= 32 && k.out_bufs.size() <= 32);
            for (size_t i = 0; i < k.in_bufs.size(); i++) in_ptrs[i] = ptr(k.in_bufs[i], feed);
            for (size_t i = 0; i < k.out_bufs.size(); i++)
                out_ptrs[i] = k.out_bufs[i] >= 0 ? ptr(k.out_bufs[i], feed) : nullptr;
            void* scratch = k.scratch_buf >= 0 ? ptr(k.scratch_buf, feed) : nullptr;
            k.native({in_ptrs, out_ptrs, scratch, (void*)st, (void*)lane});
            return;
        }
        size_t na = k.args.size();
        vals.resize(na), argp.resize(na);
        for (size_t a = 0; a < na; a++) vals[a] = ptr(k.args[a], feed), argp[a] = &vals[a];
        GPU_CHECK(gpuModuleLaunchKernel(fns[l], k.grid, 1, 1, k.block, 1, 1, 0, st, argp.data(), nullptr));
    }

    void run(gpuStream_t st, const Feed& feed, bool log, const std::function<void(size_t)>& after = nullptr) const {
        std::vector<void*> vals, argp;
        for (size_t l = 0; l < ks.size(); l++) {
            if (ks[l].log && !log) continue;
            run_one(l, st, feed, vals, argp);
            if (after) after(l);
        }
    }

    std::vector<LaunchProfile> profile(gpuStream_t st, const Feed& feed, bool log, int passes = 1) const {
        std::vector<size_t> ran;
        std::vector<void*> vals, argp;
        for (size_t l = 0; l < ks.size(); l++)
            if (!ks[l].log || log) ran.push_back(l);
        std::vector<gpuEvent_t> evs(ran.size() + 1);
        for (auto& e : evs) GPU_CHECK(gpuEventCreateTimed(&e));
        std::vector<std::vector<float>> ms(ran.size());
        if (passes > 1)
            for (size_t i = 0; i < ran.size(); i++) run_one(ran[i], st, feed, vals, argp);
        for (int p = 0; p < passes; p++) {
            GPU_CHECK(gpuEventRecord(evs[0], st));
            for (size_t i = 0; i < ran.size(); i++) {
                run_one(ran[i], st, feed, vals, argp);
                GPU_CHECK(gpuEventRecord(evs[i + 1], st));
            }
            GPU_CHECK(gpuEventSynchronize(evs.back()));
            for (size_t i = 0; i < ran.size(); i++) {
                float t = 0.0f;
                GPU_CHECK(gpuEventElapsedTime(&t, evs[i], evs[i + 1]));
                ms[i].push_back(t);
            }
        }
        std::vector<LaunchProfile> out;
        for (size_t i = 0; i < ran.size(); i++) {
            const Kernel& k = ks[ran[i]];
            std::sort(ms[i].begin(), ms[i].end());
            auto once = [&](std::vector<int> v) {
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
                double b = 0;
                for (int x : v) b += (double)bufs[x].bytes();
                return b;
            };
            out.push_back({k.name, k.about, k.grid, k.block, ms[i][ms[i].size() / 2], once(k.use.reads) + once(k.use.writes)});
        }
        for (auto& e : evs) (void)gpuEventDestroy(e);
        return out;
    }
};

inline std::shared_ptr<ProgramImpl> compile_program(Graph& g, Tensor loss, const std::vector<Group*>& train,
                                                    const std::vector<Tensor>& input_grads, gpuStream_t st,
                                                    LowerOpts opt, GemmLane* lane = nullptr) {
    gpuCaptureStatus_t cs = gpuCaptureNone;
    GPU_CHECK(gpuStreamIsCapturing(st, &cs));
    if (cs != gpuCaptureNone) fail(Site(), "Program::compile on a capturing stream");
    GraphImpl& gi = Access::of(g);
    int dev = 0;
    GPU_CHECK(gpuGetDevice(&dev));
    if (!opt.cus) GPU_CHECK(gpuDeviceGetMPCount(&opt.cus, dev));
    if (opt.wmma < 0) {
        opt.wmma = 0;
#if defined(ROE_HIP) && !defined(ROE_FP32)
        hipDeviceProp_t prop;
        GPU_CHECK(hipGetDeviceProperties(&prop, dev));
        opt.wmma = strncmp(prop.gcnArchName, "gfx11", 5) == 0;
#endif
    }
    std::vector<uint32_t> want;
    for (const Tensor& t : input_grads) want.push_back(node_of(gi, t, Site()));
    uint32_t l = loss.g_ ? node_of(gi, loss, Site()) : NONE;
    Lowering L(gi, opt);
    L.lower(l, train, want);
    std::vector<Kernel> ks = generate(L);
    std::vector<LaunchUse> uses;
    for (const Kernel& k : ks) uses.push_back(k.use);
    plan_buffers(L, uses);

    gemm_init();
    if (!lane) lane = gemm_lane(0);
    auto P = std::make_shared<ProgramImpl>();
    P->lane = lane;
    P->source = rtc_prelude();
    bool has_rtc = false;
    for (const Kernel& k : ks)
        if (k.gemm == GEMM_NONE && !k.native) P->source += "// " + k.about + "\n" + k.src, has_rtc = true;
    {
        std::string s = strf("arena %ld bytes\n", L.arena_bytes);
        const char* kinds[] = {"arena", "input", "param", "grad", "param_act"};
        for (size_t b = 0; b < L.bufs.size(); b++) {
            const Buffer& x = L.bufs[b];
            const char* dts = x.dt == DType::Act ? "act" : x.dt == DType::I32 ? "i32" : x.dt == DType::U8 ? "u8" : "f32";
            s += strf("  b%zu %s %s%s %ld elems", b, kinds[x.kind], dts,
                      x.result ? " result" : x.sink ? " sink" : "", x.elems);
            if (x.node != NONE) s += strf(" %%%u", x.node);
            if (x.kind == Buffer::Arena) s += strf(" @%ld live [%d, %d]", x.offset, x.first, x.last);
            s += "\n";
        }
        for (size_t li = 0; li < ks.size(); li++)
            s += strf("launch %zu %s grid %d x %d: %s\n", li, ks[li].name.c_str(), ks[li].grid, ks[li].block,
                      ks[li].about.c_str());
        P->plan = std::move(s);
    }
    if (has_rtc) P->jit = jit_load(P->source);
    for (const Kernel& k : ks) {
        gpuFunction_t f = nullptr;
        if (k.gemm != GEMM_NONE) gemm_plan(lane, k.gemm, k.gB, k.gin, k.gout, NULL, NULL);
        else if (!k.native) GPU_CHECK(gpuModuleGetFunction(&f, P->jit.mod, k.name.c_str()));
        P->fns.push_back(f);
    }
    P->arena_bytes = L.arena_bytes;
    GPU_CHECK(gpuMalloc((void**)&P->arena, P->arena_bytes));
    GPU_CHECK(gpuMemsetAsync(P->arena, 0, P->arena_bytes, st));
    GPU_CHECK(gpuStreamSynchronize(st));
    for (const InputInfo& in : gi.inputs) P->input_dev.push_back(in.dev), P->input_node.push_back(in.node);
    for (const Param& p : gi.params) P->param_group.push_back(p.group);
    P->bufs = L.bufs, P->ks = std::move(ks);
    P->input_grads = L.input_grads, P->outputs = L.outputs, P->log_bufs = L.log_bufs, P->log_names = L.log_names;
    return P;
}

}  // namespace detail
}  // namespace ad
