// program.h — a graph compiled to GPU launches (explicit GemmLane, capture-safe).
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ad/api.h"
#include "gemm.cuh"
#include "gpu.h"

namespace ad {

struct Feed {
    std::vector<std::pair<uint32_t, const void*>> v;
    Feed& set(Tensor input, const void* dev) {
        v.push_back({input.id_, dev});
        return *this;
    }
};

void bind_group(Group&, float* w, const void* wa, float* g, long n, const std::function<long(const Param&)>& offset);
void attach_group(Group&, float* w, const void* wa, float* g);

struct LaunchProfile {
    std::string name, about;
    int grid = 0, block = 0;
    float ms = 0.0f;   // median over the profiled passes
    double bytes = 0;  // the buffers it reads plus those it writes, each once
};

class Program {
  public:
    static Program compile(Graph&, Tensor loss, std::vector<Group*> train, std::vector<Tensor> input_grads,
                           gpuStream_t stream, GemmLane* lane = nullptr);
    void run(gpuStream_t, const Feed& feed = Feed(), bool log = false) const;
    // Times every launch: `passes` runs with an event between launches after one untimed run; ms is the median.
    std::vector<LaunchProfile> profile(gpuStream_t, const Feed& feed = Feed(), bool log = false, int passes = 1) const;
    float* grad(Tensor input) const;
    void* output(const char* name) const;
    const float* logs() const;
    std::vector<std::string> log_names() const;
    long arena_bytes() const;
    size_t num_launches() const;
    std::string dump() const;

    std::shared_ptr<detail::ProgramImpl> impl_;
};

}  // namespace ad
