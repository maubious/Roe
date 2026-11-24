// env_plugin.cpp — compiled once per environment into build/envs/<name>.so.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "env.h"
#include ENV_HEADER

#ifndef ENV_NAME
#define ENV_NAME "unknown"
#endif

static uint32_t env_pcg_hash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static void* ep_alloc_envs(int n) { return calloc(n, sizeof(Env)); }

static void ep_free_envs(void* envs, int n) {
    Env* e = (Env*)envs;
    for (int i = 0; i < n; i++) env_free(&e[i]);
    free(e);
}

static void ep_init(void* envs, int i, const Config* cfg, uint32_t seed, EnvIO io) {
    Env* e = &((Env*)envs)[i];
    e->io = io;
    env_init(e, cfg, seed);
    env_reset(e);
}

static void ep_reset(void* envs, int i) { env_reset(&((Env*)envs)[i]); }

static void ep_step_range(void* envs, int lo, int hi, void* pack_dst, int pack_bf16) {
    Env* e = (Env*)envs;
#ifdef ENV_OBS_RAW
    (void)pack_dst;
    (void)pack_bf16;
    for (int i = lo; i < hi; i++) env_step(&e[i]);
    return;
#else
    if (!pack_dst) {
        for (int i = lo; i < hi; i++) env_step(&e[i]);
        return;
    }
    if (!pack_bf16) {
        float* dst = (float*)pack_dst;
        for (int i = lo; i < hi; i++) {
            env_step(&e[i]);
            memcpy(dst + (long)i * ENV_OBS_SIZE, e[i].io.obs, sizeof(float) * ENV_OBS_SIZE);
        }
        return;
    }
    uint16_t* dst = (uint16_t*)pack_dst;
    for (int i = lo; i < hi; i++) {
        env_step(&e[i]);
        const uint32_t* __restrict__ s = (const uint32_t*)e[i].io.obs;
        uint16_t* __restrict__ d = dst + (long)i * ENV_OBS_SIZE;
        for (int k = 0; k < ENV_OBS_SIZE; k++) {
            uint32_t u = s[k];
            d[k] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
    }
#endif
}

static void ep_copy_env(void* dst_envs, int di, const void* src_envs, int si) {
    Env* d = &((Env*)dst_envs)[di];
    EnvIO io = d->io;
    *d = ((const Env*)src_envs)[si];
    d->io = io;
}

static void ep_reseed_noise(void* envs, int i, uint32_t key) {
    Env* e = &((Env*)envs)[i];
#ifdef ENV_NOISE
    env_set_noise(e, key);
#else
    e->rng = env_pcg_hash(e->rng ^ key) | 1u;
#endif
}

static void ep_bind_io(void* envs, int i, EnvIO io) { ((Env*)envs)[i].io = io; }

static EpisodeLog ep_read_log(const void* envs, int i) { return ((const Env*)envs)[i].log; }

static EpisodeLog ep_drain_log(void* envs, int i) {
    Env* e = &((Env*)envs)[i];
    EpisodeLog l = e->log;
    memset(&e->log, 0, sizeof(EpisodeLog));
    return l;
}

#ifdef ENV_DIAG
static int ep_diag_surv_rec(const Env* e, int a, int k, int D) {
    Env c = *e;
    float obs[ENV_OBS_SIZE];
    int act = a;
    float rew = 0.0f;
    unsigned char done = 0, trunc = 0;
    c.io = {obs, &act, &rew, &done, &trunc};
    env_step(&c);
    if (done && env_diag_death(&c)) return k;
    if (done || trunc || k + 1 >= D) return D;
    int best = k + 1;
    for (int b = 0; b < ENV_NUM_ACTIONS && best < D; b++) {
        int s = ep_diag_surv_rec(&c, b, k + 1, D);
        if (s > best) best = s;
    }
    return best;
}
static void ep_diag_read(const void* envs, int i, float* out) { env_diag(&((const Env*)envs)[i], out); }
static int ep_diag_death(const void* envs, int i) { return env_diag_death(&((const Env*)envs)[i]); }
static int ep_diag_surv(const void* envs, int i, int a, int D) {
    return ep_diag_surv_rec(&((const Env*)envs)[i], a, 0, D);
}
#endif

#if defined(ROE_RAYLIB) && defined(ENV_RENDER)
static void ep_render_init(void) { env_render_init(); }
static void ep_render_close(void) { env_render_close(); }
static void ep_render(void* envs, int i, int last_act, float last_rew, int ep, const char* sub) {
    env_render(&((Env*)envs)[i], last_act, last_rew, ep, sub);
}
#ifdef ENV_RENDER_BUSY
static int ep_render_busy(const void* envs, int i) { return env_render_busy(&((const Env*)envs)[i]); }
#endif
static int ep_human_action(void* envs, int i, int* action_out) {
#ifdef ENV_HUMAN_ACTION_VEC
    return env_human_action_vec(&((Env*)envs)[i], action_out);
#else
    int a = env_human_action(&((const Env*)envs)[i]);
    if (a < 0) return 0;
    action_out[0] = a;
    return 1;
#endif
}
static int ep_window_should_close(void) { return rl::WindowShouldClose(); }
static void ep_set_target_fps(int fps) { rl::SetTargetFPS(fps); }
static int ep_key_pressed(int key) { return rl::IsKeyPressed(key); }
#endif

#ifdef ENV_ACTION_SIZES
static const int ep_action_sizes[] = ENV_ACTION_SIZES;
static constexpr int ep_action_dim = (int)(sizeof(ep_action_sizes) / sizeof(ep_action_sizes[0]));
static constexpr int ep_total_actions() {
    int s = 0;
    for (int i = 0; i < ep_action_dim; i++) s += ep_action_sizes[i];
    return s;
}
#define EP_NUM_ACTIONS ep_total_actions()
#define EP_ACTION_DIM ep_action_dim
#define EP_ACTION_SIZES ep_action_sizes
#elif defined(ENV_ACTION_DIM)
#define EP_NUM_ACTIONS ENV_NUM_ACTIONS
#define EP_ACTION_DIM ENV_ACTION_DIM
#define EP_ACTION_SIZES NULL
#else
static const int ep_action_sizes[] = {ENV_NUM_ACTIONS};
#define EP_NUM_ACTIONS ENV_NUM_ACTIONS
#define EP_ACTION_DIM 1
#define EP_ACTION_SIZES ep_action_sizes
#endif

static const EnvPlugin g_plugin = {
    ENV_NAME,
    ENV_OBS_SIZE,
#ifdef ENV_OBS_RAW
    1,
#else
    0,
#endif
    EP_NUM_ACTIONS,
    EP_ACTION_DIM,
    EP_ACTION_SIZES,
#ifdef ENV_MASK_BYTES
    ENV_MASK_BYTES,
#else
    0,
#endif
    ENV_STOCHASTIC,
#ifdef ENV_GRID_PLANES
    ENV_GRID_PLANES,
    ENV_GRID_SIZE,
#else
    0,
    0,
#endif
#ifdef ENV_STATS_N
    ENV_STATS_N,
    env_stat_names,
#else
    0,
    NULL,
#endif
#ifdef ENV_DIAG
    ENV_DIAG_N,
    env_diag_names,
    1,
#else
    0,
    NULL,
    0,
#endif
#if defined(ROE_RAYLIB) && defined(ENV_RENDER)
    1,
    ENV_RENDER_FPS,
#else
    0,
    0,
#endif
    ep_alloc_envs,
    ep_free_envs,
    ep_init,
    ep_reset,
    ep_step_range,
    ep_copy_env,
    ep_reseed_noise,
    ep_bind_io,
    ep_read_log,
    ep_drain_log,
#ifdef ENV_DIAG
    ep_diag_read,
    ep_diag_death,
    ep_diag_surv,
#else
    NULL,
    NULL,
    NULL,
#endif
#if defined(ROE_RAYLIB) && defined(ENV_RENDER)
    ep_render_init,
    ep_render_close,
    ep_render,
#ifdef ENV_RENDER_BUSY
    ep_render_busy,
#else
    NULL,
#endif
    ep_human_action,
    ep_window_should_close,
    ep_set_target_fps,
    ep_key_pressed,
#else
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
#endif
};

extern "C" const EnvPlugin* roe_env_plugin() { return &g_plugin; }
