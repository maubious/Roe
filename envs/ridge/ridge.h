// Ridge — mountaineering season environment.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define RG_MAX_L 8
#define RG_MAX_E 8
#define RG_MAX_ROPES 3
#define RG_MAX_DAYS 200
#define RG_NR 93  // rope sets of at most 3 of 8 pitches: 1 + 8 + 28 + 56
#define RG_PITCH_FEAT 6

#define ENV_OBS_SIZE (RG_MAX_L * RG_PITCH_FEAT + (RG_MAX_L + 1) + (RG_MAX_E + 1) + 1 + 3 + 3 + 1 + 1)  // 75
#define ENV_NUM_ACTIONS 4

#define RG_REST 0
#define RG_CLIMB 1
#define RG_DESCEND 2
#define RG_FIX 3

#define RG_CLEAR 0
#define RG_WIND 1
#define RG_STORM 2

static const float RG_WEATHER[3][3] = {{0.65f, 0.25f, 0.10f}, {0.35f, 0.40f, 0.25f}, {0.25f, 0.35f, 0.40f}};
static const float RG_FALL[3][4] = {{0, 0.0f, 0.005f, 0.02f}, {0, 0.01f, 0.03f, 0.08f}, {0, 0.05f, 0.15f, 0.30f}};
static const float RG_BIVY[3] = {0.0f, 0.01f, 0.08f};  // staying on a hanging stance

typedef struct RgState {
    int pos, energy, flag, ropes;  // ropes: bit k - 1 = pitch k roped
} RgState;

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    int L, emax, nropes, days;
    float p_easy, p_hard, p_exposed, p_ledge, risk, gamma;
    // route (index k = pitch k, 1 .. L; ledge[k] = the stance on top of pitch k)
    unsigned char diff[RG_MAX_L + 1], exposed[RG_MAX_L + 1], ledge[RG_MAX_L + 1];
    // season state
    RgState s;
    int w, w2;  // today's and tomorrow's weather
    int t;      // days elapsed
    float summits;
    bool dead;  // last step was a fall; survives the auto-reset (env_diag_death)
    unsigned int episode_id;
    unsigned int rng;
} Env;

static inline float rg_uniform(Env* e) { return (rand_r(&e->rng) & 0xFFFFFF) * (1.0f / 16777216.0f); }
static inline int rg_popcount(int m) { return __builtin_popcount((unsigned)m); }

static inline int rg_sample_weather(Env* e, int w) {
    float u = rg_uniform(e);
    return u < RG_WEATHER[w][0] ? RG_CLEAR : u < RG_WEATHER[w][0] + RG_WEATHER[w][1] ? RG_WIND : RG_STORM;
}

static inline float rg_fall(const Env* e, int k, int w) {
    float p = e->risk * RG_FALL[w][e->diff[k]] * (e->exposed[k] && w != RG_CLEAR ? 2.0f : 1.0f);
    return p < 0.9f ? p : 0.9f;
}

static inline float rg_stay_risk(const Env* e, int pos, int w) {
    if (pos == 0 || (pos < e->L && e->ledge[pos])) return 0.0f;
    float p = e->risk * RG_BIVY[w];
    return p < 0.9f ? p : 0.9f;
}

// The rest that an impossible action falls back to.
static inline void rg_rest(const Env* e, const RgState* s, int w, RgState* n, float* pd) {
    *n = *s;
    int gain = s->pos == 0 ? e->emax : s->pos < e->L && e->ledge[s->pos] ? 2 : 1;
    n->energy = s->energy + gain < e->emax ? s->energy + gain : e->emax;
    *pd = rg_stay_risk(e, s->pos, w);
}

// Action a from s in today's weather w: the state if it survives, the fall
// probability and the reward (paid only if it survives).
static inline void rg_apply(const Env* e, const RgState* s, int w, int a, RgState* n, float* pd, float* r) {
    *r = 0.0f;
    *n = *s;
    int p = s->pos;
    if (a == RG_CLIMB && p < e->L) {
        int k = p + 1, roped = s->ropes >> (k - 1) & 1, cost = roped ? 1 : e->diff[k];
        if (s->energy >= cost) {
            n->pos = k, n->energy = s->energy - cost;
            if (k == e->L) n->flag = 1;
            *pd = roped ? 0.0f : rg_fall(e, k, w);
            return;
        }
    } else if (a == RG_DESCEND && p > 0) {
        int roped = s->ropes >> (p - 1) & 1, cost = roped ? 0 : 1;
        if (s->energy >= cost) {
            n->pos = p - 1, n->energy = s->energy - cost;
            if (p - 1 == 0 && s->flag) n->flag = 0, *r = 1.0f;
            *pd = roped ? 0.0f : 0.5f * rg_fall(e, p, w);
            return;
        }
    } else if (a == RG_FIX && p > 0) {
        bool roped = s->ropes >> (p - 1) & 1;
        if (!roped && rg_popcount(s->ropes) < e->nropes && s->energy >= 1) {
            n->ropes = s->ropes | 1 << (p - 1), n->energy = s->energy - 1;
            *pd = rg_stay_risk(e, p, w);
            return;
        }
    }
    rg_rest(e, s, w, n, pd);
}

static void rg_generate(Env* e) {
    memset(e->diff, 0, sizeof(e->diff));
    memset(e->exposed, 0, sizeof(e->exposed));
    memset(e->ledge, 0, sizeof(e->ledge));
    for (int k = 1; k <= e->L; k++) {
        float u = rg_uniform(e);
        e->diff[k] = u < e->p_easy ? 1 : u < e->p_easy + e->p_hard ? 3 : 2;
        e->exposed[k] = rg_uniform(e) < e->p_exposed;
        e->ledge[k] = k < e->L && rg_uniform(e) < e->p_ledge;
    }
}

static void rg_observe(Env* e) {
    float* o = e->io.obs;
    memset(o, 0, sizeof(float) * ENV_OBS_SIZE);
    for (int k = 1; k <= e->L; k++) {
        float* f = o + (k - 1) * RG_PITCH_FEAT;
        f[e->diff[k] - 1] = 1.0f;
        f[3] = e->exposed[k];
        f[4] = e->s.ropes >> (k - 1) & 1;
        f[5] = e->ledge[k];
    }
    int off = RG_MAX_L * RG_PITCH_FEAT;
    o[off + e->s.pos] = 1.0f, off += RG_MAX_L + 1;
    o[off + e->s.energy] = 1.0f, off += RG_MAX_E + 1;
    o[off++] = (float)e->s.flag;
    o[off + e->w] = 1.0f, off += 3;
    o[off + e->w2] = 1.0f, off += 3;
    o[off++] = e->nropes ? (float)(e->nropes - rg_popcount(e->s.ropes)) / e->nropes : 0.0f;
    o[off++] = (float)(e->days - e->t) / e->days;
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->L = cfg_int(cfg, "env.length");
    e->emax = cfg_int(cfg, "env.energy");
    e->nropes = cfg_int(cfg, "env.ropes");
    e->days = cfg_int(cfg, "env.days");
    e->p_easy = cfg_float(cfg, "env.p_easy");
    e->p_hard = cfg_float(cfg, "env.p_hard");
    e->p_exposed = cfg_float(cfg, "env.p_exposed");
    e->p_ledge = cfg_float(cfg, "env.p_ledge");
    e->risk = cfg_float(cfg, "env.risk");
    e->gamma = cfg_float(cfg, "train.gamma");
    if (e->L < 1) e->L = 1;
    if (e->L > RG_MAX_L) e->L = RG_MAX_L;
    if (e->emax < 3) e->emax = 3;  // every pitch must be climbable
    if (e->emax > RG_MAX_E) e->emax = RG_MAX_E;
    if (e->nropes < 0) e->nropes = 0;
    if (e->nropes > RG_MAX_ROPES) e->nropes = RG_MAX_ROPES;
    if (e->days < 1) e->days = 1;
    if (e->days > RG_MAX_DAYS) e->days = RG_MAX_DAYS;
    e->rng = seed ? seed : 1;
    e->dead = false;
    e->episode_id = 0;
}

void env_reset(Env* e) {
    e->t = 0;
    e->summits = 0.0f;
    e->episode_id++;
    rg_generate(e);
    e->s.pos = 0, e->s.energy = e->emax, e->s.flag = 0, e->s.ropes = 0;
    e->w = rg_sample_weather(e, RG_CLEAR);
    e->w2 = rg_sample_weather(e, e->w);
    rg_observe(e);
}

void env_step(Env* e) {
    int a = *e->io.action;
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->dead = false;
    RgState n;
    float pd, r;
    rg_apply(e, &e->s, e->w, a, &n, &pd, &r);
    bool fell = rg_uniform(e) < pd;
    e->t++;
    if (fell) {
        r = 0.0f;
    } else {
        e->s = n;
        e->w = e->w2;
        e->w2 = rg_sample_weather(e, e->w);
    }
    *e->io.reward = r;
    e->summits += r;
    if (fell || e->t >= e->days) {
        e->dead = fell;
        env_episode_end(&e->log, e->summits, e->t, e->summits);
        *e->io.done = 1;
        env_reset(e);
    } else {
        rg_observe(e);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1; }
void env_free(Env* e) { (void)e; }

// ------------------------------------------------------------- ground truth

// Index of a rope set among the sets of at most RG_MAX_ROPES of RG_MAX_L pitches.
static inline int rg_rope_index(int ropes) {
    static short idx[1 << RG_MAX_L];
    static bool built = false;
    if (!built) {
        int n = 0;
        for (int m = 0; m < 1 << RG_MAX_L; m++) idx[m] = rg_popcount(m) <= RG_MAX_ROPES ? (short)n++ : (short)-1;
        built = true;
    }
    return idx[ropes];
}

static inline long rg_uidx(const Env* e, int t, int ri, const RgState* s, int w) {
    return (((((long)t * RG_NR + ri) * (e->L + 1) + s->pos) * (e->emax + 1) + s->energy) * 2 + s->flag) * 3 + w;
}

static inline long rg_usize(const Env* e) { return (long)(e->days + 1) * RG_NR * (e->L + 1) * (e->emax + 1) * 2 * 3; }

// Q*_t(s, w, w2, a) given U (U_{t+1} for the day after).
static inline float rg_q_from(const Env* e, const float* U, int t, const RgState* s, int w, int w2, int a) {
    RgState n;
    float pd, r;
    rg_apply(e, s, w, a, &n, &pd, &r);
    float fut = t + 1 < e->days ? U[rg_uidx(e, t + 1, rg_rope_index(n.ropes), &n, w2)] : 0.0f;
    return (1.0f - pd) * (r + e->gamma * fut);
}

static void rg_solve(const Env* e, float* U) {
    for (int t = e->days; t >= 0; t--) {
        for (int m = 0; m < 1 << RG_MAX_L; m++) {
            int ri = rg_rope_index(m);
            if (ri < 0 || m >> e->L) continue;  // too many ropes, or a rope beyond the route
            for (int pos = 0; pos <= e->L; pos++)
                for (int en = 0; en <= e->emax; en++)
                    for (int fl = 0; fl < 2; fl++) {
                        RgState s = {pos, en, fl, m};
                        for (int w = 0; w < 3; w++) {
                            float u = 0.0f;
                            if (t < e->days)
                                for (int w2 = 0; w2 < 3; w2++) {
                                    float v = 0.0f;
                                    for (int a = 0; a < ENV_NUM_ACTIONS; a++) v = fmaxf(v, rg_q_from(e, U, t, &s, w, w2, a));
                                    u += RG_WEATHER[w][w2] * v;
                                }
                            U[rg_uidx(e, t, ri, &s, w)] = u;
                        }
                    }
        }
    }
}

// Per-env cache of the current season's U (keyed by Env address and episode).
typedef struct RgCache {
    const Env* env;
    unsigned int episode_id;
    float* U;
} RgCache;
static RgCache* rg_cache = NULL;
static int rg_cache_n = 0;

static const float* rg_ustar(const Env* e) {
    int i = 0;
    while (i < rg_cache_n && rg_cache[i].env != e) i++;
    if (i == rg_cache_n) {
        rg_cache = (RgCache*)realloc(rg_cache, sizeof(RgCache) * (rg_cache_n + 1));
        rg_cache[i].env = e;
        rg_cache[i].episode_id = 0;
        rg_cache[i].U = (float*)malloc(sizeof(float) * rg_usize(e));
        rg_cache_n++;
    }
    if (rg_cache[i].episode_id != e->episode_id) {
        rg_solve(e, rg_cache[i].U);
        rg_cache[i].episode_id = e->episode_id;
    }
    return rg_cache[i].U;
}

// Q*(s, a) for the env's current state.
static void rg_qstar(const Env* e, float* q) {
    const float* U = rg_ustar(e);
    for (int a = 0; a < ENV_NUM_ACTIONS; a++) q[a] = rg_q_from(e, U, e->t, &e->s, e->w, e->w2, a);
}

// Probability that action a falls on this step.
static float rg_pdeath(const Env* e, int a) {
    RgState n;
    float pd, r;
    rg_apply(e, &e->s, e->w, a, &n, &pd, &r);
    return pd;
}

// Behaviour diagnostic (eval.dump): per state, exact Q* and one-step fall risk.
#define ENV_DIAG 1
#define ENV_DIAG_N 16
static const char* env_diag_names[ENV_DIAG_N] = {"t",   "pos", "energy", "flag", "ropes", "weather", "forecast", "vstar",
                                                 "qs0", "qs1", "qs2",    "qs3",  "pd0",   "pd1",     "pd2",      "pd3"};
static int env_diag_death(const Env* e) { return e->dead; }
static void env_diag(const Env* e, float* f) {
    float q[ENV_NUM_ACTIONS];
    rg_qstar(e, q);
    float v = q[0];
    for (int a = 1; a < ENV_NUM_ACTIONS; a++) v = fmaxf(v, q[a]);
    f[0] = (float)e->t, f[1] = (float)e->s.pos, f[2] = (float)e->s.energy, f[3] = (float)e->s.flag;
    f[4] = (float)rg_popcount(e->s.ropes), f[5] = (float)e->w, f[6] = (float)e->w2, f[7] = v;
    for (int a = 0; a < ENV_NUM_ACTIONS; a++) f[8 + a] = q[a], f[12 + a] = rg_pdeath(e, a);
}
