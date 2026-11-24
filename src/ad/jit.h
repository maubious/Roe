// jit.h — RTC (hiprtc / nvrtc) compilation with an on-disk cache in roe_cache_dir().
#pragma once

#include <unistd.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ad/codegen.h"
#include "cache.h"
#include "gpu.h"

namespace ad {
namespace detail {

inline uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

inline void write_atomic(const std::string& path, const std::string& data) {
    std::string tmp = strf("%s.tmp.%d.%lx", path.c_str(), (int)getpid(), (unsigned long)fnv1a64(data));
    {
        std::ofstream f(tmp, std::ios::binary);
        f.write(data.data(), (std::streamsize)data.size());
        if (!f) fail(Site(), "jit cache: cannot write %s", tmp.c_str());
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) fail(Site(), "jit cache: cannot rename %s", tmp.c_str());
}

#define AD_RTC_CHECK(x)                                                                          \
    do {                                                                                         \
        gpuRtcResult_t r = (x);                                                                  \
        if (r != gpuRtcSuccess) fail(Site(), "rtc: %s", gpuRtcGetErrorString(r));                \
    } while (0)

struct Jit {
    gpuModule_t mod = nullptr;
};

inline Jit jit_load(const std::string& src) {
    int dev = 0, ver = 0;
    GPU_CHECK(gpuGetDevice(&dev));
    GPU_CHECK(gpuRuntimeGetVersion(&ver));
#ifdef ROE_FP32
    const char* build = "fp32";
#else
    const char* build = "bf16";
#endif
    std::string arch;
    std::vector<std::string> opts;
#ifdef ROE_HIP
    hipDeviceProp_t prop;
    GPU_CHECK(hipGetDeviceProperties(&prop, dev));
    arch = prop.gcnArchName;
    arch = arch.substr(0, arch.find(':'));
    opts = {"--offload-arch=" + arch, "-O3", "-std=c++17", "-ffp-contract=fast-honor-pragmas"};
    const char* ext = ".hip";
    const char* bin_ext = ".co";
#else
    cudaDeviceProp prop;
    GPU_CHECK(cudaGetDeviceProperties(&prop, dev));
    arch = strf("compute_%d%d", prop.major, prop.minor);
    opts = {"--gpu-architecture=" + arch, "-std=c++17", "--fmad=true"};
    const char* ext = ".cu";
    const char* bin_ext = ".ptx";
#endif
    std::string id = arch + "|" + std::to_string(ver) + "|" + build;
    for (const std::string& o : opts) id += "|" + o;
    std::string key = strf("%016llx", (unsigned long long)fnv1a64(id + "|" + src));
    const char* env_dir = getenv("AD_JIT_DIR");
    std::string dir = env_dir && *env_dir ? env_dir : (roe_cache_dir() + "/ad_jit");
    mkdir_p(dir);
    std::string path = dir + "/" + key + bin_ext, code;
    bool hit = false;
    {
        std::ifstream f(path, std::ios::binary);
        if (f) {
            std::stringstream ss;
            ss << f.rdbuf();
            code = ss.str();
            hit = true;
        }
    }
    if (!hit) {
        gpuRtcProgram_t prog;
        AD_RTC_CHECK(gpuRtcCreateProgram(&prog, src.c_str(), (key + ext).c_str(), 0, nullptr, nullptr));
        std::vector<const char*> o;
        for (const std::string& s : opts) o.push_back(s.c_str());
        gpuRtcResult_t r = gpuRtcCompileProgram(prog, (int)o.size(), o.data());
        if (r != gpuRtcSuccess) {
            size_t n = 0;
            gpuRtcGetProgramLogSize(prog, &n);
            std::string log(n, '\0');
            gpuRtcGetProgramLog(prog, &log[0]);
            write_atomic(dir + "/" + key + ".failed" + ext, src);
            fprintf(stderr, "%s\n", log.c_str());
            fail(Site(), "rtc could not compile %s/%s.failed%s", dir.c_str(), key.c_str(), ext);
        }
        size_t n = 0;
        AD_RTC_CHECK(gpuRtcGetCodeSize(prog, &n));
        code.assign(n, '\0');
        AD_RTC_CHECK(gpuRtcGetCode(prog, &code[0]));
        gpuRtcDestroyProgram(&prog);
        write_atomic(dir + "/" + key + ext, src);
        write_atomic(path, code);
    }
    Jit j;
    GPU_CHECK(gpuModuleLoadData(&j.mod, code.data()));
    return j;
}

}  // namespace detail
}  // namespace ad
