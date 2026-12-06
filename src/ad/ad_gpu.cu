// ad_gpu.cu — compiled GPU entry points for ad::Program.
#include "ad/launch.h"

namespace ad {

void bind_group(Group& g, float* w, const void* wa, float* gr, long n, const std::function<long(const Param&)>& offset) {
    if (g.finalized) detail::fail(AD_SITE, "group %s bound after Registry::finalize or twice", g.name.c_str());
    for (size_t k = 0; k < g.specs.size(); k++) {
        ParamSpec& s = g.specs[k];
        long off = offset(Param{&g, (int)k, s.rows, s.cols});
        if (off < 0 || off + (long)s.rows * s.cols > n) detail::fail(AD_SITE, "%s: offset %ld outside the store", s.path.c_str(), off);
        s.offset = off;
    }
    g.dev_w = w, g.dev_wa = wa, g.dev_g = gr, g.finalized = g.bound = true;
}

void attach_group(Group& g, float* w, const void* wa, float* gr) {
    if (!g.finalized || g.bound) detail::fail(AD_SITE, "group %s: attach a store to a finalized group", g.name.c_str());
    g.dev_w = w, g.dev_wa = wa, g.dev_g = gr;
}

Program Program::compile(Graph& g, Tensor loss, std::vector<Group*> train, std::vector<Tensor> input_grads,
                         gpuStream_t st, GemmLane* lane) {
    Program p;
    p.impl_ = detail::compile_program(g, loss, train, input_grads, st, {}, lane);
    return p;
}

void Program::run(gpuStream_t st, const Feed& feed, bool log) const { impl_->run(st, feed, log); }

std::vector<LaunchProfile> Program::profile(gpuStream_t st, const Feed& feed, bool log, int passes) const {
    return impl_->profile(st, feed, log, passes);
}

float* Program::grad(Tensor input) const {
    for (const auto& g : impl_->cp.input_grads)
        if (g.first == input.id_) return (float*)(impl_->arena + impl_->cp.bufs[g.second].offset);
    detail::fail(AD_SITE, "no gradient of input %u was compiled", input.id_);
}

void* Program::output(const char* name) const {
    for (const auto& o : impl_->cp.outputs)
        if (o.first == name) return impl_->arena + impl_->cp.bufs[o.second].offset;
    detail::fail(AD_SITE, "no output %s", name);
}

const float* Program::logs() const {
    return impl_->cp.log_bufs.empty() ? nullptr : (const float*)(impl_->arena + impl_->cp.bufs[impl_->cp.log_bufs[0]].offset);
}

std::vector<std::string> Program::log_names() const { return impl_->cp.log_names; }
long Program::arena_bytes() const { return impl_->cp.arena_bytes; }
size_t Program::num_launches() const { return impl_->cp.ks.size(); }
std::string Program::dump() const { return impl_->cp.plan + "\n" + impl_->cp.source; }

}  // namespace ad
