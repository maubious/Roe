// runner.h — Model, QProgram, PinnedVec, and PolicyRunner (shared by trainer, eval, probe, render).
#pragma once

#include <stdint.h>

#include <vector>

#include "ad/program.h"
#include "config.h"
#include "env.h"
#include "gemm.cuh"
#include "gpu.h"
#include "nn.cuh"
#include "pqn/kernels.cuh"
#include "pqn/model.h"
#include "vec.h"

#define LANE_LEARN 0
#define LANE_ROLL 1

struct Model {
    int D, A;
    int obs_raw;
    int obs_row_bytes;
    int action_dim;
    ActionHeads heads;
    int mask_bytes;
    int hidden;
    int gru;
    int gru_width;
    int res;
    ad::Registry *reg, *snap_reg;
    PqnModel *pm, *snap_pm;
    Net net;
    NorMuon nm;
    Net snap_net;
    float *bn_run, *snap_bn_run;
    float bn_mom;
    int dueling;
    int term;
    BinSpec bins;
    float sigma_ratio;
    float* enc_tab;
};

void model_create(Model* m, const EnvPlugin* ep, const Config* c, uint64_t seed, GemmLane* learn_lane);
void model_destroy(Model* m);
void model_snapshot(Model* m, gpuStream_t st);

// Compiled Q(s, .) program for acting, value refresh, eval, probe, or scoring.
struct QProgram {
    ad::Graph g;
    ad::Tensor obs, mask, done, trunc;
    std::vector<ad::Tensor> h, hn;
    long NH = 0;
    int* env = NULL;
    ad::Program prog;
    const float *q = NULL, *v = NULL, *ht = NULL;
};

QProgram* qprog_create(const Model* m, const PqnModel& pm, const float* bn, int B, int N, GemmLane* lane,
                       gpuStream_t st, ad::Graph::SeqLayout::Kind seq, bool diag = false);
void qprog_destroy(QProgram* qp);
const float* qprog_run(const QProgram* qp, const void* obs, gpuStream_t st, const float* done = NULL,
                       const float* trunc = NULL, float* h = NULL, float* hn = NULL,
                       const unsigned char* mask = NULL);

// VecEnv backed by GPU-pinned host transport buffers.
struct PinnedVec {
    VecEnv vec;
    float* obs;
    void* obs_act;         // act_t* when !obs_raw, uint8_t* when obs_raw
    int* actions;          // [num_envs * action_dim]
    unsigned char* mask;   // [num_envs * mask_bytes] (NULL when mask_bytes == 0)
    float* rewards;
    unsigned char* dones;
    unsigned char* truncs;
};

void pinned_vec_create(PinnedVec* pv, const EnvPlugin* ep, const Config* cfg, int num_envs, int num_threads,
                       uint32_t seed);
void pinned_vec_destroy(PinnedVec* pv);

// Unified inference wrapper: obs H2D staging + ObsNorm + QProgram + recurrent state ping-pong & reset.
struct PolicyRunner {
    const Model* model;
    const PqnModel* pm;
    ObsNorm* norm;
    int normalize_obs;
    float obs_clip;
    int B;
    gpuStream_t st;
    QProgram* qp;
    act_t* raw_act;
    float* raw_f32;
    unsigned char* obs;
    unsigned char* mask_dev;
    int* act_dev;
    float *h, *hn, *zero;
};

void policy_runner_create(PolicyRunner* r, const Model* m, const PqnModel& pm, const float* bn, ObsNorm* norm,
                          int normalize_obs, float obs_clip, int B, GemmLane* lane, gpuStream_t st, bool diag = false);
void policy_runner_destroy(PolicyRunner* r);
// Upload host obs (or float32 obs when from_f32 != 0) + optional mask, normalize, run QProgram.
const float* policy_runner_q(PolicyRunner* r, const void* host_obs, int rows, bool from_f32 = false,
                             const unsigned char* host_mask = NULL);
// Same + decoder action selection (writes act_host) and recurrent state swap.
const float* policy_runner_act(PolicyRunner* r, const void* host_obs, int rows, uint32_t seed, uint32_t step,
                               float eps, int* act_host, bool from_f32 = false,
                               const unsigned char* host_mask = NULL);
void policy_runner_reset_states(PolicyRunner* r, const unsigned char* done, const unsigned char* trunc);
