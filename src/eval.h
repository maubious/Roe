// eval.h — unbiased evaluation, lookahead oracle, action-ranking probe, panel scoring, and eval render.
#pragma once

#include "config.h"
#include "env.h"
#include "pqn/kernels.cuh"
#include "runner.h"

struct EvalResult {
    double score, ret, len;
    int episodes, unfinished;
};

struct Tui;

struct EvalCtx {
    const EnvPlugin* env;
    const Model* model;
    ObsNorm* norm;
    int normalize_obs;
    float obs_clip;
    float gamma, reward_clip, reward_scale;
    float eps_max, eps_ratio;
    uint32_t seed;
    gpuStream_t st_roll;
    Tui* tui = nullptr;
};

EvalResult evaluate(const EvalCtx& ctx, const Config* c);
EvalResult run_eval_render(const EvalCtx& ctx, const Config* c);
void run_eval_probe(const EvalCtx& ctx, const Config* c);
void run_eval_score(const EvalCtx& ctx, const Config* c);
int run_eval(const EnvPlugin* ep, Config* c);
