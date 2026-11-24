// vec.h — CPU threaded vector environment over EnvPlugin.
// IO buffers are supplied by the caller; workers own a fixed slice of envs and wait via park.h.
#pragma once

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"
#include "park.h"

struct VecEnv;

struct VecWorker {
    VecEnv* vec;
    int id;
    pthread_t thread;
};

struct VecEnv {
    const EnvPlugin* env;
    int num_envs, num_threads;
    void* envs;
    float* obs;            // [num_envs, obs_size] host (NULL when obs_raw != 0)
    void* obs_pack;        // packed H2D obs (bf16/float when !obs_raw; raw uint8_t when obs_raw)
    int pack_bf16;
    int* actions;          // [num_envs, action_dim]
    unsigned char* mask;   // [num_envs, mask_bytes] (NULL when mask_bytes == 0)
    float* rewards;        // [num_envs]
    unsigned char* dones;  // [num_envs]
    unsigned char* truncs; // [num_envs]
    VecWorker* workers;
    volatile int requested;
    volatile int finished;
    volatile int shutdown;
    volatile int requested_sleepers, finished_sleepers;
};

static void vec_pack_obs(VecEnv* v) {
    if (!v->obs_pack || v->env->obs_raw) return;
    long n = (long)v->num_envs * v->env->obs_size;
    if (!v->pack_bf16) {
        memcpy(v->obs_pack, v->obs, sizeof(float) * n);
        return;
    }
    const uint32_t* __restrict__ s = (const uint32_t*)v->obs;
    uint16_t* __restrict__ d = (uint16_t*)v->obs_pack;
    for (long i = 0; i < n; i++) {
        uint32_t u = s[i];
        d[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}

static void* vec_worker_main(void* arg) {
    VecWorker* wk = (VecWorker*)arg;
    VecEnv* v = wk->vec;
    int per = v->num_envs / v->num_threads, rem = v->num_envs % v->num_threads;
    int lo = wk->id * per + (wk->id < rem ? wk->id : rem);
    int hi = lo + per + (wk->id < rem ? 1 : 0);
    int seen = 0;
    for (;;) {
        seen = park_wait(&v->requested, seen, &v->requested_sleepers);
        if (__atomic_load_n(&v->shutdown, __ATOMIC_ACQUIRE)) break;
        v->env->step_range(v->envs, lo, hi, v->obs_pack, v->pack_bf16);
        if (__atomic_add_fetch(&v->finished, 1, __ATOMIC_SEQ_CST) == v->num_threads)
            park_wake(&v->finished, &v->finished_sleepers, 1);
    }
    return NULL;
}

static void vec_init(VecEnv* v, const EnvPlugin* ep, const Config* cfg, int num_envs, int num_threads,
                     uint32_t seed, float* obs, void* obs_pack, int pack_bf16, int* actions,
                     float* rewards, unsigned char* dones, unsigned char* truncs, unsigned char* mask = NULL) {
    assert(ep != NULL && num_envs > 0 && num_threads > 0);
    memset(v, 0, sizeof(*v));
    v->env = ep;
    v->num_envs = num_envs;
    v->num_threads = num_threads;
    v->envs = ep->alloc_envs(num_envs);
    v->obs = obs;
    v->obs_pack = obs_pack;
    v->pack_bf16 = pack_bf16;
    v->actions = actions;
    v->mask = mask;
    v->rewards = rewards;
    v->dones = dones;
    v->truncs = truncs;
    memset(actions, 0, sizeof(int) * (long)num_envs * ep->action_dim);
    memset(rewards, 0, sizeof(float) * num_envs);
    memset(dones, 0, num_envs);
    memset(truncs, 0, num_envs);
    if (mask && ep->mask_bytes > 0) memset(mask, 0, (long)num_envs * ep->mask_bytes);
    int D = ep->obs_size, AD = ep->action_dim, MB = ep->mask_bytes;
    for (int i = 0; i < num_envs; i++) {
        EnvIO io{};
        if (ep->obs_raw) io.obs_u8 = (unsigned char*)obs_pack + (long)i * D;
        else io.obs = obs + (long)i * D;
        io.action = actions + (long)i * AD;
        io.reward = rewards + i;
        io.done = dones + i;
        io.trunc = truncs + i;
        io.mask = mask && MB > 0 ? mask + (long)i * MB : NULL;
        uint32_t s = seed * 2654435761u + (uint32_t)i * 40503u + 1u;
        ep->init(v->envs, i, cfg, s, io);
    }
    vec_pack_obs(v);
    v->workers = (VecWorker*)calloc(num_threads, sizeof(VecWorker));
    v->finished = num_threads;
    for (int t = 0; t < num_threads; t++) {
        v->workers[t].vec = v;
        v->workers[t].id = t;
        pthread_create(&v->workers[t].thread, NULL, vec_worker_main, &v->workers[t]);
    }
}

static void vec_step(VecEnv* v) {
    __atomic_store_n(&v->finished, 0, __ATOMIC_RELEASE);
    __atomic_fetch_add(&v->requested, 1, __ATOMIC_SEQ_CST);
    park_wake(&v->requested, &v->requested_sleepers, v->num_threads);
}

static void vec_wait(VecEnv* v) {
    int f;
    while ((f = __atomic_load_n(&v->finished, __ATOMIC_ACQUIRE)) < v->num_threads)
        park_wait(&v->finished, f, &v->finished_sleepers);
}

static EpisodeLog vec_drain_log(VecEnv* v) {
    EpisodeLog out = {};
    for (int i = 0; i < v->num_envs; i++) {
        EpisodeLog l = v->env->drain_log(v->envs, i);
        episode_log_add(&out, &l, 1);
    }
    return out;
}

static void vec_shutdown(VecEnv* v) {
    vec_wait(v);
    __atomic_store_n(&v->shutdown, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&v->requested, 1, __ATOMIC_SEQ_CST);
    park_wake(&v->requested, &v->requested_sleepers, v->num_threads);
    for (int t = 0; t < v->num_threads; t++) pthread_join(v->workers[t].thread, NULL);
    v->env->free_envs(v->envs, v->num_envs);
    free(v->workers);
}
