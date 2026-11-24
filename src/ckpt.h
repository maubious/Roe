// ckpt.h — self-describing named-tensor checkpoints (ROEPQN04: JSON manifest + raw tensor bytes).
#pragma once

#include <stdint.h>

#include "config.h"
#include "env.h"
#include "pqn/kernels.cuh"
#include "runner.h"

struct CkptMeta {
    long steps = 0;
    int iter = 0;
    uint32_t step_counter = 0;
    double train_seconds = 0.0;
};

void ckpt_apply_config(Config* c, const char* path, const char* expected_env);
void ckpt_save(const char* path, const EnvPlugin* ep, const Config* cfg, const Model* m, const ObsNorm* norm,
               int normalize_obs, CkptMeta meta, bool quiet = false);
CkptMeta ckpt_load(const char* path, const EnvPlugin* ep, Model* m, ObsNorm* norm, int normalize_obs, gpuStream_t st);
