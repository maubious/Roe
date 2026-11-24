// env.h — the contract between RoeLib and an environment, plus the EnvPlugin ABI.
#pragma once

#include <assert.h>
#include <math.h>
#include <stdint.h>

#include "config.h"

#ifdef ROE_RAYLIB
#include <stdarg.h>
#include <stdbool.h>
namespace rl {
#include <raylib.h>
#include <rlgl.h>
}
#endif

typedef struct EnvIO {
    union {
        float* obs;            // ENV_OBS_SIZE floats when !obs_raw
        unsigned char* obs_u8; // ENV_OBS_SIZE bytes when obs_raw
    };
    const int* action;         // action_dim ints (1 for flat discrete)
    float* reward;
    unsigned char* done;       // terminal
    unsigned char* trunc;      // truncated (time limit)
    unsigned char* mask;       // mask_bytes bytes (NULL when mask_bytes == 0)
} EnvIO;

#define ENV_MAX_TASKS 4
#define ENV_MAX_STATS 64

typedef struct EpisodeLog {
    double episode_return;
    double episode_length;
    double score;
    double n;
    double task_score[ENV_MAX_TASKS];
    double task_n[ENV_MAX_TASKS];
    double stat[ENV_MAX_STATS];
} EpisodeLog;

static inline void env_episode_stats(EpisodeLog* log, const double* v, int n) {
    assert(n >= 0 && n <= ENV_MAX_STATS);
    for (int i = 0; i < n; i++) log->stat[i] += v[i];
}

static inline void env_episode_end_task(EpisodeLog* log, double ret, double len, double score, int task) {
    log->episode_return += ret;
    log->episode_length += len;
    log->score += score;
    log->n += 1;
    log->task_score[task] += score;
    log->task_n[task] += 1;
}

static inline void env_episode_end(EpisodeLog* log, double ret, double len, double score) {
    env_episode_end_task(log, ret, len, score, 0);
}

static inline void episode_log_add(EpisodeLog* a, const EpisodeLog* b, double sign) {
    a->episode_return += sign * b->episode_return;
    a->episode_length += sign * b->episode_length;
    a->score += sign * b->score;
    a->n += sign * b->n;
    for (int t = 0; t < ENV_MAX_TASKS; t++) {
        a->task_score[t] += sign * b->task_score[t];
        a->task_n[t] += sign * b->task_n[t];
    }
    for (int s = 0; s < ENV_MAX_STATS; s++) a->stat[s] += sign * b->stat[s];
}

static inline double episode_log_score(const EpisodeLog* l) {
    double s = 0;
    int k = 0;
    for (int t = 0; t < ENV_MAX_TASKS; t++)
        if (l->task_n[t] > 0) s += l->task_score[t] / l->task_n[t], k++;
    return k ? s / k : NAN;
}

// Runtime plugin ABI for dynamically loaded environments (build/envs/<name>.so).
// The hot path (step_range) makes one indirect call per worker slice, keeping
// the inner env_step loop a direct inlined C call.
typedef struct EnvPlugin {
    const char* name;
    int obs_size;
    int obs_raw;             // 0 = float32 obs (packed to act_t), 1 = raw uint8_t bytes (ENV_OBS_RAW)
    int num_actions;         // total flat actions: sum(action_sizes) when action_sizes != NULL
    int action_dim;          // ints per step: 1 (default), len(ENV_ACTION_SIZES), or ENV_ACTION_DIM
    const int* action_sizes; // length action_dim for flat/multi-discrete envs (NULL for custom decoders)
    int mask_bytes;          // bytes per step: 0 (default) or ENV_MASK_BYTES
    int stochastic;
    int grid_planes;
    int grid_size;
    int stats_n;
    const char* const* stat_names;
    int diag_n;
    const char* const* diag_names;
    int has_diag;
    int has_render;
    int render_fps;

    void* (*alloc_envs)(int n);
    void (*free_envs)(void* envs, int n);
    void (*init)(void* envs, int i, const Config* cfg, uint32_t seed, EnvIO io);
    void (*reset)(void* envs, int i);
    // Step envs [lo, hi). If pack_dst != NULL, pack each env's obs into pack_dst
    // (bf16 when pack_bf16 != 0, else float copy) while hot in L1 cache.
    void (*step_range)(void* envs, int lo, int hi, void* pack_dst, int pack_bf16);
    void (*copy_env)(void* dst_envs, int di, const void* src_envs, int si);
    void (*reseed_noise)(void* envs, int i, uint32_t key);
    void (*bind_io)(void* envs, int i, EnvIO io);
    EpisodeLog (*read_log)(const void* envs, int i);
    EpisodeLog (*drain_log)(void* envs, int i);

    // Optional diagnostics (has_diag != 0)
    void (*diag_read)(const void* envs, int i, float* out);
    int (*diag_death)(const void* envs, int i);
    int (*diag_surv)(const void* envs, int i, int action, int max_depth);

    // Optional raylib renderer (has_render != 0)
    void (*render_init)(void);
    void (*render_close)(void);
    void (*render)(void* envs, int i, int last_act, float last_rew, int ep, const char* subtitle);
    int (*render_busy)(const void* envs, int i);
    int (*human_action)(void* envs, int i, int* action_out);
    int (*window_should_close)(void);
    void (*set_target_fps)(int fps);
    int (*key_pressed)(int key);
} EnvPlugin;

#define ROE_KEY_SPACE 32
#define ROE_KEY_PERIOD 46
#define ROE_KEY_R 82
#define ROE_KEY_LEFT_BRACKET 91
#define ROE_KEY_RIGHT_BRACKET 93
