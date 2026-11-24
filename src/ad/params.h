// params.h — parameter Group storage.
#pragma once

#include <string>
#include <vector>

#include "ad/api.h"

namespace ad {

struct Group {
    std::string name;
    std::vector<ParamSpec> specs;
    std::vector<float> w;
    bool finalized = false;
    float* dev_w = nullptr;
    const void* dev_wa = nullptr;
    float* dev_g = nullptr;
    bool bound = false;
};

}  // namespace ad
