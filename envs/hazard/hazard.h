// Hazard — random gridworld with exact value-iteration Q* diagnostics.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define HZ_N 13
#define HZ_CELLS (HZ_N * HZ_N)
#define HZ_PLANES 7
#define HZ_MAX_KEYS 4
#define HZ_MAX_PERIOD 8

#define ENV_OBS_SIZE (HZ_PLANES * HZ_CELLS + 1)  // 1184
#define ENV_NUM_ACTIONS 5

#define HZ_FLOOR 0
#define HZ_WALL 1
#define HZ_LAVA 2
#define HZ_SPIKE 3

#define HZ_ALIVE 0
#define HZ_DEATH 1
#define HZ_SUCCESS 2

static const int hz_dx[5] = {0, 0, 1, 0, -1};
static const int hz_dy[5] = {0, -1, 0, 1, 0};

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    float wall_density, lava_density, spike_density, slip, gamma;
    int period, spike_on, num_keys, max_steps;
    // episode state
    unsigned char cell[HZ_CELLS];
    unsigned char offset[HZ_CELLS];
    short key_pos[HZ_MAX_KEYS];
    short goal, agent;
    int mask;  // keys held, bit k = key k
    int t;
    float episode_return;
    bool dead;  // last step was a death; survives the auto-reset (env_diag_death)
    unsigned int episode_id;
    unsigned int rng;
} Env;

static inline float hz_uniform(Env* e) { return (rand_r(&e->rng) & 0xFFFFFF) * (1.0f / 16777216.0f); }
static inline int hz_cw(int d) { return d % 4 + 1; }
static inline int hz_ccw(int d) { return (d + 2) % 4 + 1; }
static inline int hz_full(const Env* e) { return (1 << e->num_keys) - 1; }

static inline bool hz_spike_active(const Env* e, int c, int t) {
    return e->cell[c] == HZ_SPIKE && (t + e->offset[c]) % e->period < e->spike_on;
}

// The cell a move in direction d (0 = stay) from c lands on.
static inline int hz_target(const Env* e, int c, int d) {
    int n = c + hz_dy[d] * HZ_N + hz_dx[d];
    return e->cell[n] == HZ_WALL ? c : n;
}

// The outcomes of action a from c: landing cells and probabilities.
static inline int hz_outcomes(const Env* e, int c, int a, int* to, float* p) {
    if (a == 0 || e->slip <= 0.0f) {
        to[0] = hz_target(e, c, a), p[0] = 1.0f;
        return 1;
    }
    to[0] = hz_target(e, c, a), p[0] = 1.0f - e->slip;
    to[1] = hz_target(e, c, hz_cw(a)), p[1] = 0.5f * e->slip;
    to[2] = hz_target(e, c, hz_ccw(a)), p[2] = 0.5f * e->slip;
    return 3;
}

// Landing on n at step t1 holding mask: the outcome, its reward and the new mask.
static inline int hz_resolve(const Env* e, int n, int t1, int mask, float* r, int* mask1) {
    *r = 0.0f;
    *mask1 = mask;
    if (e->cell[n] == HZ_LAVA || hz_spike_active(e, n, t1)) return HZ_DEATH;
    for (int k = 0; k < e->num_keys; k++)
        if (e->key_pos[k] == n && !(mask >> k & 1)) *mask1 |= 1 << k, *r = 1.0f;
    if (n == e->goal && *mask1 == hz_full(e)) {
        *r += 1.0f;
        return HZ_SUCCESS;
    }
    return HZ_ALIVE;
}

// Slip-free reachability on (cell, phase) from every phase of src; reach[c] = 1
// if c is reachable at some phase.
static void hz_reach(const Env* e, int src, unsigned char* reach) {
    static __thread unsigned char seen[HZ_CELLS * HZ_MAX_PERIOD];
    static __thread short queue[HZ_CELLS * HZ_MAX_PERIOD];
    int P = e->period, head = 0, tail = 0;
    memset(seen, 0, sizeof(seen));
    memset(reach, 0, HZ_CELLS);
    for (int ph = 0; ph < P; ph++) {
        if (hz_spike_active(e, src, ph)) continue;
        seen[src * P + ph] = 1;
        queue[tail++] = (short)(src * P + ph);
    }
    while (head < tail) {
        int s = queue[head++], c = s / P, ph = s % P, ph1 = (ph + 1) % P;
        reach[c] = 1;
        for (int d = 0; d < 5; d++) {
            int n = hz_target(e, c, d);
            if (e->cell[n] == HZ_LAVA || hz_spike_active(e, n, ph1)) continue;
            int s1 = n * P + ph1;
            if (!seen[s1]) seen[s1] = 1, queue[tail++] = (short)s1;
        }
    }
}

static bool hz_valid(const Env* e) {
    unsigned char reach[HZ_CELLS];
    short pts[HZ_MAX_KEYS + 2];
    int n = 0;
    pts[n++] = e->agent;
    for (int k = 0; k < e->num_keys; k++) pts[n++] = e->key_pos[k];
    pts[n++] = e->goal;
    for (int i = 0; i < n; i++) {
        hz_reach(e, pts[i], reach);
        for (int j = 0; j < n; j++)
            if (!reach[pts[j]]) return false;
    }
    return true;
}

static int hz_random_floor(Env* e, const short* taken, int ntaken) {
    for (;;) {
        int c = (int)(rand_r(&e->rng) % HZ_CELLS);
        if (e->cell[c] != HZ_FLOOR) continue;
        bool used = false;
        for (int i = 0; i < ntaken; i++) used |= taken[i] == c;
        if (!used) return c;
    }
}

static void hz_generate(Env* e) {
    for (int attempt = 0;; attempt++) {
        // after many failures fall back to an open floor (always valid)
        float wd = attempt < 1000 ? e->wall_density : 0.0f;
        float ld = attempt < 1000 ? e->lava_density : 0.0f;
        float sd = attempt < 1000 ? e->spike_density : 0.0f;
        for (int y = 0; y < HZ_N; y++)
            for (int x = 0; x < HZ_N; x++) {
                int c = y * HZ_N + x;
                e->offset[c] = 0;
                if (x == 0 || y == 0 || x == HZ_N - 1 || y == HZ_N - 1) {
                    e->cell[c] = HZ_WALL;
                    continue;
                }
                float u = hz_uniform(e);
                e->cell[c] = u < wd ? HZ_WALL : u < wd + ld ? HZ_LAVA : u < wd + ld + sd ? HZ_SPIKE : HZ_FLOOR;
                if (e->cell[c] == HZ_SPIKE) e->offset[c] = (unsigned char)(rand_r(&e->rng) % e->period);
            }
        int nfloor = 0;
        for (int c = 0; c < HZ_CELLS; c++) nfloor += e->cell[c] == HZ_FLOOR;
        if (nfloor < e->num_keys + 2) continue;
        short taken[HZ_MAX_KEYS + 2];
        int n = 0;
        for (int i = 0; i < e->num_keys + 2; i++, n++) taken[n] = (short)hz_random_floor(e, taken, n);
        e->agent = taken[0];
        for (int k = 0; k < e->num_keys; k++) e->key_pos[k] = taken[1 + k];
        e->goal = taken[1 + e->num_keys];
        if (hz_valid(e)) return;
    }
}

static void hz_observe(Env* e) {
    float* o = e->io.obs;
    memset(o, 0, sizeof(float) * ENV_OBS_SIZE);
    for (int c = 0; c < HZ_CELLS; c++) {
        o[0 * HZ_CELLS + c] = e->cell[c] == HZ_WALL;
        o[1 * HZ_CELLS + c] = e->cell[c] == HZ_LAVA;
        if (e->cell[c] == HZ_SPIKE) {
            o[2 * HZ_CELLS + c] = hz_spike_active(e, c, e->t);
            o[3 * HZ_CELLS + c] = (float)((e->t + e->offset[c]) % e->period + 1) / e->period;
        }
    }
    int held = 0;
    for (int k = 0; k < e->num_keys; k++) {
        if (e->mask >> k & 1) held++;
        else o[4 * HZ_CELLS + e->key_pos[k]] = 1.0f;
    }
    o[5 * HZ_CELLS + e->goal] = 1.0f;
    o[6 * HZ_CELLS + e->agent] = 1.0f;
    o[HZ_PLANES * HZ_CELLS] = e->num_keys ? (float)held / e->num_keys : 1.0f;
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->wall_density = cfg_float(cfg, "env.wall_density");
    e->lava_density = cfg_float(cfg, "env.lava_density");
    e->spike_density = cfg_float(cfg, "env.spike_density");
    e->slip = cfg_float(cfg, "env.slip");
    e->period = cfg_int(cfg, "env.spike_period");
    e->spike_on = cfg_int(cfg, "env.spike_on");
    e->num_keys = cfg_int(cfg, "env.num_keys");
    e->max_steps = cfg_int(cfg, "env.max_steps");
    e->gamma = cfg_float(cfg, "train.gamma");
    if (e->period < 1) e->period = 1;
    if (e->period > HZ_MAX_PERIOD) e->period = HZ_MAX_PERIOD;
    if (e->spike_on > e->period - 1) e->spike_on = e->period - 1;  // every spike has a safe phase
    if (e->spike_on < 0) e->spike_on = 0;
    if (e->num_keys < 0) e->num_keys = 0;
    if (e->num_keys > HZ_MAX_KEYS) e->num_keys = HZ_MAX_KEYS;
    e->rng = seed ? seed : 1;
    e->dead = false;
    e->episode_id = 0;
}

void env_reset(Env* e) {
    e->t = 0;
    e->mask = 0;
    e->episode_return = 0.0f;
    e->episode_id++;
    hz_generate(e);
    hz_observe(e);
}

void env_step(Env* e) {
    int a = *e->io.action;
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->dead = false;
    int d = a;
    if (a != 0 && e->slip > 0.0f) {
        float u = hz_uniform(e);
        if (u < 0.5f * e->slip) d = hz_cw(a);
        else if (u < e->slip) d = hz_ccw(a);
    }
    e->t++;
    e->agent = (short)hz_target(e, e->agent, d);
    float r;
    int mask1;
    int out = hz_resolve(e, e->agent, e->t, e->mask, &r, &mask1);
    e->mask = mask1;
    *e->io.reward = r;
    e->episode_return += r;
    bool limit = out == HZ_ALIVE && e->t >= e->max_steps;
    if (out != HZ_ALIVE || limit) {
        e->dead = out == HZ_DEATH;
        env_episode_end(&e->log, e->episode_return, e->t, e->episode_return);
        *e->io.done = out != HZ_ALIVE;
        *e->io.trunc = limit;
        env_reset(e);
    } else {
        hz_observe(e);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1; }
void env_free(Env* e) { (void)e; }

// ------------------------------------------------------------- ground truth
// V*(cell, phase, mask) by Gauss-Seidel value iteration, masks from most keys
// held down (a mask's values depend only on its own and its supersets').

static inline int hz_vidx(const Env* e, int c, int ph, int m) { return (m * HZ_CELLS + c) * e->period + ph; }

static float hz_q_from(const Env* e, const float* V, int c, int ph, int m, int a) {
    int to[3];
    float p[3];
    int n = hz_outcomes(e, c, a, to, p), ph1 = (ph + 1) % e->period;
    float q = 0.0f;
    for (int i = 0; i < n; i++) {
        float r;
        int m1;
        int out = hz_resolve(e, to[i], ph1, m, &r, &m1);
        q += p[i] * (r + (out == HZ_ALIVE ? e->gamma * V[hz_vidx(e, to[i], ph1, m1)] : 0.0f));
    }
    return q;
}

static void hz_value_iteration(const Env* e, float* V) {
    int P = e->period, full = hz_full(e);
    memset(V, 0, sizeof(float) * (full + 1) * HZ_CELLS * P);
    for (int m = full; m >= 0; m--) {
        for (int it = 0; it < 100000; it++) {
            float delta = 0.0f;
            for (int c = 0; c < HZ_CELLS; c++) {
                if (e->cell[c] == HZ_WALL || e->cell[c] == HZ_LAVA) continue;
                for (int ph = 0; ph < P; ph++) {
                    float best = 0.0f;
                    for (int a = 0; a < ENV_NUM_ACTIONS; a++) {
                        float q = hz_q_from(e, V, c, ph, m, a);
                        if (a == 0 || q > best) best = q;
                    }
                    float* v = &V[hz_vidx(e, c, ph, m)];
                    float dv = fabsf(best - *v);
                    if (dv > delta) delta = dv;
                    *v = best;
                }
            }
            if (delta < 1e-6f) break;
        }
    }
}

// Per-env cache of the current episode's V* (keyed by Env address and episode).
typedef struct HzCache {
    const Env* env;
    unsigned int episode_id;
    float* V;
} HzCache;
static HzCache* hz_cache = NULL;
static int hz_cache_n = 0;

static const float* hz_vstar(const Env* e) {
    int i = 0;
    while (i < hz_cache_n && hz_cache[i].env != e) i++;
    if (i == hz_cache_n) {
        hz_cache = (HzCache*)realloc(hz_cache, sizeof(HzCache) * (hz_cache_n + 1));
        hz_cache[i].env = e;
        hz_cache[i].episode_id = 0;
        hz_cache[i].V = (float*)malloc(sizeof(float) * (1 << HZ_MAX_KEYS) * HZ_CELLS * HZ_MAX_PERIOD);
        hz_cache_n++;
    }
    if (hz_cache[i].episode_id != e->episode_id) {
        hz_value_iteration(e, hz_cache[i].V);
        hz_cache[i].episode_id = e->episode_id;
    }
    return hz_cache[i].V;
}

// Q*(s, a) for the env's current state.
static void hz_qstar(const Env* e, float* q) {
    const float* V = hz_vstar(e);
    for (int a = 0; a < ENV_NUM_ACTIONS; a++) q[a] = hz_q_from(e, V, e->agent, e->t % e->period, e->mask, a);
}

// Probability that action a dies on this step.
static float hz_pdeath(const Env* e, int a) {
    int to[3];
    float p[3];
    int n = hz_outcomes(e, e->agent, a, to, p);
    float pd = 0.0f;
    for (int i = 0; i < n; i++) {
        float r;
        int m1;
        if (hz_resolve(e, to[i], e->t + 1, e->mask, &r, &m1) == HZ_DEATH) pd += p[i];
    }
    return pd;
}

// Behaviour diagnostic (eval.dump): per state, exact Q* and one-step death risk.
#define ENV_DIAG 1
#define ENV_DIAG_N 13
static const char* env_diag_names[ENV_DIAG_N] = {"t", "keys", "vstar", "qs0", "qs1", "qs2", "qs3",
                                                 "qs4", "pd0", "pd1", "pd2", "pd3", "pd4"};
static int env_diag_death(const Env* e) { return e->dead; }
static void env_diag(const Env* e, float* f) {
    float q[ENV_NUM_ACTIONS];
    hz_qstar(e, q);
    float v = q[0];
    for (int a = 1; a < ENV_NUM_ACTIONS; a++) v = fmaxf(v, q[a]);
    int held = 0;
    for (int k = 0; k < e->num_keys; k++) held += e->mask >> k & 1;
    f[0] = (float)e->t, f[1] = (float)held, f[2] = v;
    for (int a = 0; a < ENV_NUM_ACTIONS; a++) f[3 + a] = q[a], f[8 + a] = hz_pdeath(e, a);
}
