// compile.h — lowering data structures and declarations. Host-only implementation in ad_compile.cpp.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ad/ir.h"
#include "ad/params.h"

namespace ad {
namespace detail {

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
constexpr int kTypeBytes = 4;
#else
constexpr int kTypeBytes = 2;
#endif

// A materialized value. Arena buffers get an offset and a liveness interval
// from plan_buffers; results (logs, outputs, input gradients) live to the end.
struct Buffer {
    enum Kind : uint8_t { Arena, Input, ParamW, ParamG, ParamA } kind = Arena;
    uint32_t node = NONE;
    DType dt = DType::F32;
    long elems = 0;
    int index = -1;
    bool result = false;
    bool sink = false;
    bool act = false;
    int terms = 0;
    long offset = -1;
    int first = -1, last = -1;
    long bytes() const { return elems * (dt == DType::U8 ? 1 : dt == DType::Type ? kTypeBytes : 4); }
};

struct LowerOpts {
    bool unfused = false;
    int cus = 0;
    int wmma = -1;
    bool allow_unbound = false;
};

struct LaunchUse {
    std::vector<int> reads, writes;
};

struct Lowering {
    GraphImpl& gi;
    LowerOpts opt;
    std::vector<Buffer> bufs;
    std::vector<int> log_bufs;
    std::vector<std::string> log_names;
    std::vector<std::pair<std::string, int>> outputs;
    std::vector<std::pair<uint32_t, int>> input_grads;
    long arena_bytes = 0;
    struct State;
    std::unique_ptr<State> st_;

    Lowering(GraphImpl& g, LowerOpts o);
    ~Lowering();

    const Node& N(uint32_t k) const { return gi.nodes[k]; }
    void lower(uint32_t loss, const std::vector<Group*>& train, const std::vector<uint32_t>& grads_of);
};

void plan_buffers(Lowering& L, const std::vector<LaunchUse>& use);

}  // namespace detail
}  // namespace ad
