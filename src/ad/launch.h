// launch.h — ProgramImpl: lower, codegen, plan, JIT, allocate, run, and profile.
#pragma once

#include <algorithm>
#include <cassert>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ad/codegen.h"
#include "ad/jit.h"
#include "ad/program.h"
#include "gemm.cuh"
#include "gpu.h"

namespace ad {
namespace detail {

struct ProgramImpl {
    CompiledPlan cp;
    std::vector<gpuFunction_t> fns;
    Jit jit;
    GemmLane* lane = nullptr;
    char* arena = nullptr;

    ProgramImpl() = default;
    ProgramImpl(const ProgramImpl&) = delete;
    ~ProgramImpl() {
        if (arena) (void)gpuFree(arena);
        if (jit.mod) (void)gpuModuleUnload(jit.mod);
    }

    void* ptr(int b, const Feed& feed) const {
        const Buffer& x = cp.bufs[b];
        switch (x.kind) {
        case Buffer::Arena: return arena + x.offset;
        case Buffer::ParamW: return cp.param_group[x.index]->dev_w + x.offset;
        case Buffer::ParamG: return cp.param_group[x.index]->dev_g + x.offset;
        case Buffer::ParamA: return (char*)cp.param_group[x.index]->dev_wa + x.offset * kActBytes;
        case Buffer::Input: {
            const void* p = cp.input_dev[x.index];
            if (!feed.v.empty()) {
                uint32_t id = cp.input_node[x.index];
                for (const auto& f : feed.v)
                    if (f.first == id) p = f.second;
            }
            if (!p) fail(Site(), "input %u has no device pointer (Graph::input dev or a Feed)", cp.input_node[x.index]);
            return const_cast<void*>(p);
        }
        }
        return nullptr;
    }

    void run_one(size_t l, gpuStream_t st, const Feed& feed, std::vector<void*>& vals, std::vector<void*>& argp) const {
        const Kernel& k = cp.ks[l];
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
        for (size_t l = 0; l < cp.ks.size(); l++) {
            if (cp.ks[l].log && !log) continue;
            run_one(l, st, feed, vals, argp);
            if (after) after(l);
        }
    }

    std::vector<LaunchProfile> profile(gpuStream_t st, const Feed& feed, bool log, int passes = 1) const {
        std::vector<size_t> ran;
        std::vector<void*> vals, argp;
        for (size_t l = 0; l < cp.ks.size(); l++)
            if (!cp.ks[l].log || log) ran.push_back(l);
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
            const Kernel& k = cp.ks[ran[i]];
            std::sort(ms[i].begin(), ms[i].end());
            auto once = [&](std::vector<int> v) {
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
                double b = 0;
                for (int x : v) b += (double)cp.bufs[x].bytes();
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
    gemm_init();
    if (!lane) lane = gemm_lane(0);
    auto P = std::make_shared<ProgramImpl>();
    P->lane = lane;
    P->cp = compile_plan(g, loss, train, input_grads, opt);
    if (P->cp.has_rtc) P->jit = jit_load(P->cp.source);
    for (const Kernel& k : P->cp.ks) {
        gpuFunction_t f = nullptr;
        if (k.gemm != GEMM_NONE) gemm_plan(lane, k.gemm, k.gB, k.gin, k.gout, NULL, NULL);
        else if (!k.native) GPU_CHECK(gpuModuleGetFunction(&f, P->jit.mod, k.name.c_str()));
        P->fns.push_back(f);
    }
    GPU_CHECK(gpuMalloc((void**)&P->arena, P->cp.arena_bytes));
    GPU_CHECK(gpuMemsetAsync(P->arena, 0, P->cp.arena_bytes, st));
    GPU_CHECK(gpuStreamSynchronize(st));
    return P;
}

}  // namespace detail
}  // namespace ad
