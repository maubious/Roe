// codegen.h — CUDA/HIP kernel structs and host codegen entry points. Implementation in ad_compile.cpp.
#pragma once

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ad/compile.h"

namespace ad {
namespace detail {

// gemm.cuh's GemmKind values
enum GemmOp : int { GEMM_NONE = -1, GEMM_OP_FWD = 0, GEMM_OP_DX = 1, GEMM_OP_DW = 2, GEMM_OP_FWD16 = 3 };

struct Kernel {
    std::string name, body, src, about;
    int grid = 1, block = kBlock;
    std::vector<int> args;
    std::vector<char> written;
    LaunchUse use;
    bool log = false;
    int gemm = GEMM_NONE;
    int gB = 0, gin = 0, gout = 0;
    float beta = 0.0f;
    std::function<void(const LaunchCtx&)> native;
    std::vector<int> in_bufs, out_bufs;
    int scratch_buf = -1;
};

struct CompiledPlan {
    std::vector<Buffer> bufs;
    std::vector<Kernel> ks;
    long arena_bytes = 0;
    std::vector<const void*> input_dev;
    std::vector<uint32_t> input_node;
    std::vector<Group*> param_group;
    std::vector<std::pair<uint32_t, int>> input_grads;
    std::vector<std::pair<std::string, int>> outputs;
    std::vector<int> log_bufs;
    std::vector<std::string> log_names;
    std::string source, plan;
    bool has_rtc = false;
};

std::string rtc_prelude();
std::vector<Kernel> generate(Lowering& L);
CompiledPlan compile_plan(Graph& g, Tensor loss, const std::vector<Group*>& train,
                          const std::vector<Tensor>& input_grads, LowerOpts opt);

}  // namespace detail
}  // namespace ad
