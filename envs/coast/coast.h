// Coast — racing gridworld with exact DP Q* diagnostics.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define CO_L 64
#define CO_W 24  // observed cells ahead (offsets 0 .. CO_W - 1)
#define CO_LANES 3
#define CO_VMAX 6   // cap on env.vmax (obs one-hot size)
#define CO_FMAX 10  // cap on env.fuel
#define CO_PMAX 8   // cap on env.period
#define CO_FEAT 9
#define CO_MAX_STATES ((CO_L - 1) * CO_LANES * (CO_VMAX + 1) * (CO_FMAX + 1) * CO_PMAX)

#define ENV_OBS_SIZE (CO_W * CO_LANES * CO_FEAT + (CO_VMAX + 1) + (CO_FMAX + 1) + CO_LANES)  // 669
#define ENV_NUM_ACTIONS 5

enum { CO_FLOOR, CO_PIT, CO_ICE, CO_MUD, CO_PAD, CO_COIN, CO_GATE };
enum { CO_COAST, CO_ACCEL, CO_BRAKE, CO_UP, CO_DOWN };
enum { CO_ALIVE, CO_DEATH, CO_GOAL };

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    float p_pit, p_ice, p_mud, p_pad, p_coin, p_gate, gust, slip, goal_reward, gamma;
    int vmax, fmax, period, closed, max_steps, diag_depth;
    float random_start;
    // episode
    unsigned char cell[CO_LANES][CO_L];
    unsigned char val[CO_LANES][CO_L];  // coin value or gate offset
    unsigned char code[CO_LANES][CO_L]; // observation template per cell (co_code)
    int x, lane, v, fuel, t;
    float episode_return;
    bool dead;      // last step was a death; survives the auto-reset (env_diag_death)
    bool rstart;    // this episode began at a random state (not logged)
    uint64_t rng;
    uint64_t uid;   // the course's identity (rng state it was drawn from): copies share it
} Env;

// ------------------------------------------------------------------ helpers
static inline uint64_t co_mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static inline uint64_t co_next(Env* e) {
    uint64_t x = e->rng;
    x ^= x >> 12, x ^= x << 25, x ^= x >> 27;
    e->rng = x;
    return x * 0x2545F4914F6CDD1Dull;
}
static inline float co_unif(Env* e) { return (float)(co_next(e) >> 40) * (1.0f / 16777216.0f); }

static inline bool co_closed(const Env* e, int l, int c, int t) {
    return e->cell[l][c] == CO_GATE && (t + e->val[l][c]) % e->period < e->closed;
}

// One outcome of an action: probability, reward, status and the next state.
typedef struct CoOut {
    float p, r;
    int status, x, lane, v, f;
} CoOut;

// Moving vf > 0 cells from x along lane l, arriving at step t1.
static inline void co_move(const Env* e, int x, int l, int vf, int f, int t1, CoOut* o) {
    o->r = 0.0f, o->lane = l, o->v = vf, o->f = f, o->x = x + vf;
    for (int c = x + 1; c <= x + vf; c++) {
        if (c >= CO_L - 1) {
            o->status = CO_GOAL, o->r = e->goal_reward, o->x = CO_L - 1;
            return;
        }
        if (co_closed(e, l, c, t1)) {
            o->status = CO_DEATH;
            return;
        }
    }
    int c = x + vf;
    switch (e->cell[l][c]) {
        case CO_PIT: o->status = CO_DEATH; return;
        case CO_COIN: o->r = (float)e->val[l][c]; break;
        case CO_MUD: o->v = vf < 1 ? vf : 1; break;
        case CO_PAD: o->f = e->fmax; break;
        default: break;
    }
    o->status = CO_ALIVE;
}

// Every outcome of action a from (x, l, v, f), arriving at step t1 (or any t1 with
// the same residue mod period). gust/slip: the noise (0 for the deterministic model).
static inline int co_outcomes(const Env* e, int x, int l, int v, int f, int t1, int a, float gust, float slip,
                              CoOut* out) {
    bool trac = e->cell[l][x] != CO_ICE;
    int v1 = v, f1 = f, tl = l;
    if (trac) {
        if (a == CO_ACCEL && f > 0 && v < e->vmax) v1 = v + 1, f1 = f - 1;
        else if (a == CO_BRAKE && f > 0 && v > 0) v1 = v - 1, f1 = f - 1;
        else if (a == CO_UP && l > 0) tl = l - 1;
        else if (a == CO_DOWN && l < CO_LANES - 1) tl = l + 1;
    }
    int gv[3], ng = 1;
    float gp[3];
    gv[0] = v1, gp[0] = 1.0f;
    if (trac && v1 > 0 && gust > 0.0f) {
        gv[0] = v1 - 1, gp[0] = 0.5f * gust;
        gv[1] = v1, gp[1] = 1.0f - gust;
        gv[2] = v1 + 1 > e->vmax ? e->vmax : v1 + 1, gp[2] = 0.5f * gust;
        ng = 3;
    }
    int n = 0;
    for (int g = 0; g < ng; g++) {
        if (gv[g] == 0) {  // no motion: no lane change, nothing happens but time; stalled without fuel
            CoOut* o = &out[n++];
            o->p = gp[g], o->r = 0.0f, o->status = f1 > 0 || !trac ? CO_ALIVE : CO_DEATH;
            o->x = x, o->lane = l, o->v = 0, o->f = f1;
            continue;
        }
        if (tl != l && slip > 0.0f) {
            co_move(e, x, tl, gv[g], f1, t1, &out[n]), out[n].p = gp[g] * (1.0f - slip), n++;
            co_move(e, x, l, gv[g], f1, t1, &out[n]), out[n].p = gp[g] * slip, n++;
        } else {
            co_move(e, x, tl, gv[g], f1, t1, &out[n]), out[n].p = gp[g], n++;
        }
    }
    return n;
}

// ------------------------------------------------------------------ course
static inline int co_ns(const Env* e) { return (CO_L - 1) * CO_LANES * (e->vmax + 1) * (e->fmax + 1) * e->period; }
static inline int co_idx(const Env* e, int x, int l, int v, int f, int ph) {
    return (((x * CO_LANES + l) * (e->vmax + 1) + v) * (e->fmax + 1) + f) * e->period + ph;
}

// Goal reachable without gusts or slips (depth-first, accelerating first: the stack
// pops the last push, so actions are pushed in reverse preference).
static bool co_solvable(const Env* e) {
    static __thread uint32_t seen[CO_MAX_STATES];  // == stamp: visited in this call (no clearing per call)
    static __thread int stack[CO_MAX_STATES];
    static __thread uint32_t stamp = 0;
    if (++stamp == 0) memset(seen, 0, sizeof(seen)), stamp = 1;
    static const int order[5] = {CO_BRAKE, CO_DOWN, CO_UP, CO_COAST, CO_ACCEL};
    int P = e->period, sp = 0, s0 = co_idx(e, 0, CO_LANES / 2, 0, e->fmax, 0);
    seen[s0] = stamp, stack[sp++] = s0;
    while (sp) {
        int s = stack[--sp], r = s;
        int ph = r % P;
        r /= P;
        int f = r % (e->fmax + 1);
        r /= e->fmax + 1;
        int v = r % (e->vmax + 1);
        r /= e->vmax + 1;
        int l = r % CO_LANES, x = r / CO_LANES;
        for (int i = 0; i < 5; i++) {
            CoOut o[6];
            int n = co_outcomes(e, x, l, v, f, ph + 1, order[i], 0.0f, 0.0f, o);
            for (int j = 0; j < n; j++) {
                if (o[j].status == CO_GOAL) return true;
                if (o[j].status != CO_ALIVE) continue;
                int s1 = co_idx(e, o[j].x, o[j].lane, o[j].v, o[j].f, (ph + 1) % P);
                if (seen[s1] != stamp) seen[s1] = stamp, stack[sp++] = s1;
            }
        }
    }
    return false;
}

// Each cell's CO_FEAT features by code: 0 floor, 1 pit, 2 ice, 3 mud, 4 pad, 5..7 coin
// worth 1..3, 8 gate (closed-next and phase patched per step), 9 at or past the goal.
static const float co_tmpl[10][CO_FEAT] = {
    {0}, {1}, {0, 1}, {0, 0, 1}, {0, 0, 0, 1}, {0, 0, 0, 0, 1.0f / 3}, {0, 0, 0, 0, 2.0f / 3},
    {0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 0, 0, 0, 1}};
static inline int co_code(const Env* e, int l, int c) {
    if (c >= CO_L - 1) return 9;
    switch (e->cell[l][c]) {
        case CO_PIT: return 1;
        case CO_ICE: return 2;
        case CO_MUD: return 3;
        case CO_PAD: return 4;
        case CO_COIN: return 4 + e->val[l][c];
        case CO_GATE: return 8;
        default: return 0;
    }
}

static void co_generate(Env* e) {
    for (int attempt = 0;; attempt++) {
        float k = attempt < 200 ? 1.0f : 0.0f;  // after many failures: an empty course (always solvable)
        float c1 = k * e->p_pit, c2 = c1 + k * e->p_ice, c3 = c2 + k * e->p_mud, c4 = c3 + k * e->p_pad,
              c5 = c4 + k * e->p_coin, c6 = c5 + k * e->p_gate;
        for (int l = 0; l < CO_LANES; l++)
            for (int c = 0; c < CO_L; c++) {
                e->val[l][c] = 0;
                if (c == 0 || c == CO_L - 1) {
                    e->cell[l][c] = CO_FLOOR;
                    continue;
                }
                float u = co_unif(e);
                int t = u < c1 ? CO_PIT : u < c2 ? CO_ICE : u < c3 ? CO_MUD : u < c4 ? CO_PAD
                        : u < c5 ? CO_COIN : u < c6 ? CO_GATE : CO_FLOOR;
                e->cell[l][c] = (unsigned char)t;
                if (t == CO_COIN) e->val[l][c] = (unsigned char)(1 + co_next(e) % 3);
                if (t == CO_GATE) e->val[l][c] = (unsigned char)(co_next(e) % e->period);
            }
        if (co_solvable(e)) break;
    }
    for (int l = 0; l < CO_LANES; l++)
        for (int c = 0; c < CO_L; c++) e->code[l][c] = (unsigned char)co_code(e, l, c);
}

static void co_observe(Env* e) {
    float* o = e->io.obs;
    for (int k = 0; k < CO_W; k++) {
        int c = e->x + k;
        for (int l = 0; l < CO_LANES; l++) {
            float* f = o + (k * CO_LANES + l) * CO_FEAT;
            int code = c < CO_L - 1 ? e->code[l][c] : 9;
            memcpy(f, co_tmpl[code], sizeof(co_tmpl[0]));
            if (code == 8) {
                f[6] = co_closed(e, l, c, e->t + 1);
                f[7] = (float)((e->t + e->val[l][c]) % e->period + 1) / e->period;
            }
        }
    }
    float* g = o + CO_W * CO_LANES * CO_FEAT;
    memset(g, 0, sizeof(float) * ((CO_VMAX + 1) + (CO_FMAX + 1) + CO_LANES));
    g[e->v] = 1.0f;
    g[CO_VMAX + 1 + e->fuel] = 1.0f;
    g[CO_VMAX + 1 + CO_FMAX + 1 + e->lane] = 1.0f;
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->p_pit = cfg_float(cfg, "env.pit");
    e->p_ice = cfg_float(cfg, "env.ice");
    e->p_mud = cfg_float(cfg, "env.mud");
    e->p_pad = cfg_float(cfg, "env.pad");
    e->p_coin = cfg_float(cfg, "env.coin");
    e->p_gate = cfg_float(cfg, "env.gate");
    e->gust = cfg_float(cfg, "env.gust");
    e->slip = cfg_float(cfg, "env.slip");
    e->goal_reward = cfg_float(cfg, "env.goal_reward");
    e->vmax = cfg_int(cfg, "env.vmax");
    e->fmax = cfg_int(cfg, "env.fuel");
    e->period = cfg_int(cfg, "env.period");
    e->closed = cfg_int(cfg, "env.closed");
    e->max_steps = cfg_int(cfg, "env.max_steps");
    e->diag_depth = cfg_int(cfg, "env.diag_depth");
    e->random_start = cfg_float(cfg, "env.random_start");
    e->gamma = cfg_float(cfg, "train.gamma");
    if (e->vmax < 1) e->vmax = 1;
    if (e->vmax > CO_VMAX) e->vmax = CO_VMAX;
    if (e->fmax < 0) e->fmax = 0;
    if (e->fmax > CO_FMAX) e->fmax = CO_FMAX;
    if (e->period < 1) e->period = 1;
    if (e->period > CO_PMAX) e->period = CO_PMAX;
    if (e->closed > e->period - 1) e->closed = e->period - 1;  // every gate opens
    if (e->closed < 0) e->closed = 0;
    if (e->diag_depth > 250) e->diag_depth = 250;
    if (e->random_start > 0.9f) e->random_start = 0.9f;  // normal starts stay frequent: eval needs them
    if (e->random_start < 0.0f) e->random_start = 0.0f;
    e->rng = co_mix(seed) | 1;
    e->dead = false;
}

void env_reset(Env* e) {
    e->uid = co_mix(e->rng);
    co_generate(e);
    e->x = 0, e->lane = CO_LANES / 2, e->v = 0, e->fuel = e->fmax, e->t = 0;
    e->rstart = e->random_start > 0.0f && co_unif(e) < e->random_start;  // no draw when off
    if (e->rstart) {
        do {
            e->x = (int)(co_next(e) % (CO_L - 1)), e->lane = (int)(co_next(e) % CO_LANES);
        } while (e->cell[e->lane][e->x] == CO_PIT);
        e->v = (int)(co_next(e) % (e->vmax + 1));
        e->fuel = (int)(co_next(e) % (e->fmax + 1));
        if (e->v == 0 && e->fuel == 0) e->fuel = 1;  // a stalled start would end at once
    }
    e->episode_return = 0.0f;
    co_observe(e);
}

void env_step(Env* e) {
    int a = *e->io.action;
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->dead = false;
    CoOut o[6];
    int n = co_outcomes(e, e->x, e->lane, e->v, e->fuel, e->t + 1, a, e->gust, e->slip, o);
    float u = co_unif(e), acc = 0.0f;
    int j = 0;
    while (j < n - 1 && u >= (acc += o[j].p)) j++;
    e->t++;
    e->x = o[j].x, e->lane = o[j].lane, e->v = o[j].v, e->fuel = o[j].f;
    *e->io.reward = o[j].r;
    e->episode_return += o[j].r;
    bool limit = o[j].status == CO_ALIVE && e->t >= e->max_steps;
    if (o[j].status != CO_ALIVE || limit) {
        e->dead = o[j].status == CO_DEATH;
        if (!e->rstart) env_episode_end(&e->log, e->episode_return, e->t, e->episode_return);
        *e->io.done = o[j].status != CO_ALIVE;
        *e->io.trunc = limit;
        env_reset(e);
    } else {
        co_observe(e);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* e, uint32_t seed) { e->rng = co_mix(seed) | 1; }
void env_free(Env* e) { (void)e; }

// ------------------------------------------------------------- ground truth
// Q of action a from state (x, l, v, f, ph) given state values V.
static inline float co_qv(const Env* e, const float* V, int x, int l, int v, int f, int ph, int a) {
    CoOut o[6];
    int ph1 = (ph + 1) % e->period, n = co_outcomes(e, x, l, v, f, ph1, a, e->gust, e->slip, o);
    float q = 0.0f;
    for (int i = 0; i < n; i++)
        q += o[i].p * (o[i].r + (o[i].status == CO_ALIVE ? e->gamma * V[co_idx(e, o[i].x, o[i].lane, o[i].v, o[i].f, ph1)] : 0.0f));
    return q;
}
// E[G^2] of action a then the policy whose values are V and second moments M.
static inline float co_mv(const Env* e, const float* V, const float* M, int x, int l, int v, int f, int ph, int a) {
    CoOut o[6];
    int ph1 = (ph + 1) % e->period, n = co_outcomes(e, x, l, v, f, ph1, a, e->gust, e->slip, o);
    float m = 0.0f, g = e->gamma;
    for (int i = 0; i < n; i++) {
        float r = o[i].r, mi = r * r;
        if (o[i].status == CO_ALIVE) {
            int s1 = co_idx(e, o[i].x, o[i].lane, o[i].v, o[i].f, ph1);
            mi += 2.0f * r * g * V[s1] + g * g * M[s1];
        }
        m += o[i].p * mi;
    }
    return m;
}
// a from (x, l, 0, f) only waits: its one outcome is (x, l, 0, f) one step later, reward 0.
static inline bool co_is_wait(const Env* e, int x, int l, int f, int a) {
    CoOut o[6];
    int n = co_outcomes(e, x, l, 0, f, 1, a, e->gust, e->slip, o);
    return n == 1 && o[0].status == CO_ALIVE && o[0].x == x && o[0].v == 0 && o[0].f == f;
}
static inline int co_argmax(const float* q) {
    int b = 0;
    for (int a = 1; a < ENV_NUM_ACTIONS; a++)
        if (q[a] > q[b]) b = a;
    return b;
}

// Exact V* and second moment M by backward DP over x.
static void co_solve(const Env* e, float* V, float* M) {
    int P = e->period;
    float g = e->gamma;
    for (int x = CO_L - 2; x >= 0; x--)
        for (int l = 0; l < CO_LANES; l++)
            for (int f = 0; f <= e->fmax; f++) {
                bool wait[ENV_NUM_ACTIONS];
                for (int a = 0; a < ENV_NUM_ACTIONS; a++) wait[a] = co_is_wait(e, x, l, f, a);
                float W[CO_PMAX];
                bool has[CO_PMAX];
                for (int ph = 0; ph < P; ph++) {
                    has[ph] = false, W[ph] = 0.0f;
                    for (int a = 0; a < ENV_NUM_ACTIONS; a++) {
                        if (wait[a]) continue;
                        float q = co_qv(e, V, x, l, 0, f, ph, a);
                        if (!has[ph] || q > W[ph]) W[ph] = q, has[ph] = true;
                    }
                }
                for (int ph = 0; ph < P; ph++) {
                    float b = 0.0f, gk = 1.0f;
                    for (int k = 0; k < P; k++, gk *= g) {
                        int p2 = (ph + k) % P;
                        if (has[p2] && gk * W[p2] > b) b = gk * W[p2];
                    }
                    V[co_idx(e, x, l, 0, f, ph)] = b;
                }
                // second moments: acting phases directly, waiting phases along the cycle
                int pol[CO_PMAX];
                for (int ph = 0; ph < P; ph++) {
                    float q[ENV_NUM_ACTIONS];
                    for (int a = 0; a < ENV_NUM_ACTIONS; a++) q[a] = co_qv(e, V, x, l, 0, f, ph, a);
                    pol[ph] = co_argmax(q);
                    if (!wait[pol[ph]]) M[co_idx(e, x, l, 0, f, ph)] = co_mv(e, V, M, x, l, 0, f, ph, pol[ph]);
                }
                for (int ph = 0; ph < P; ph++) {
                    if (!wait[pol[ph]]) continue;
                    float m = 0.0f, g2 = g * g;
                    for (int k = 1; k < P; k++, g2 *= g * g) {
                        int p2 = (ph + k) % P;
                        if (!wait[pol[p2]]) {
                            m = g2 * M[co_idx(e, x, l, 0, f, p2)];
                            break;
                        }
                    }
                    M[co_idx(e, x, l, 0, f, ph)] = m;
                }
                for (int v = 1; v <= e->vmax; v++)
                    for (int ph = 0; ph < P; ph++) {
                        float q[ENV_NUM_ACTIONS];
                        for (int a = 0; a < ENV_NUM_ACTIONS; a++) q[a] = co_qv(e, V, x, l, v, f, ph, a);
                        int b = co_argmax(q), s = co_idx(e, x, l, v, f, ph);
                        V[s] = q[b];
                        M[s] = co_mv(e, V, M, x, l, v, f, ph, b);
                    }
            }
}

#define CO_TOL 1e-5f

// Values of the k-step lookahead with zero leaf values, for every state: Vk[k-1]
// from Vprev (= V_{k-1}); V_0 = 0.
static void co_lookahead_sweep(const Env* e, const float* Vprev, float* Vk, unsigned char* best_set) {
    int ns = co_ns(e), P = e->period;
    for (int x = 0; x < CO_L - 1; x++)
        for (int l = 0; l < CO_LANES; l++)
            for (int v = 0; v <= e->vmax; v++)
                for (int f = 0; f <= e->fmax; f++)
                    for (int ph = 0; ph < P; ph++) {
                        float q[ENV_NUM_ACTIONS];
                        for (int a = 0; a < ENV_NUM_ACTIONS; a++) q[a] = co_qv(e, Vprev, x, l, v, f, ph, a);
                        int b = co_argmax(q), s = co_idx(e, x, l, v, f, ph);
                        Vk[s] = q[b];
                        if (best_set) {
                            unsigned char m = 0;
                            for (int a = 0; a < ENV_NUM_ACTIONS; a++) m |= (q[a] >= q[b] - CO_TOL) << a;
                            best_set[s] = m;
                        }
                    }
    (void)ns;
}

// Decision depth per state (header comment), K = env.diag_depth.
static void co_depth(const Env* e, const float* V, unsigned char* D) {
    int ns = co_ns(e), K = e->diag_depth;
    unsigned char* opt = (unsigned char*)malloc(ns);
    unsigned char* bs = (unsigned char*)malloc(ns);
    float* A = (float*)calloc(ns, sizeof(float));
    float* B = (float*)malloc(sizeof(float) * ns);
    co_lookahead_sweep(e, V, B, opt);  // V* -> its own greedy set (B unused)
    for (int s = 0; s < ns; s++) D[s] = opt[s] == (1 << ENV_NUM_ACTIONS) - 1 ? 0 : 1;
    for (int k = 1; k <= K; k++) {
        co_lookahead_sweep(e, A, B, bs);  // B = V_k, bs = argmax set of Q_k
        for (int s = 0; s < ns; s++)
            if (D[s] && (bs[s] & ~opt[s])) D[s] = (unsigned char)(k + 1);
        float* t = A;
        A = B, B = t;
    }
    free(opt), free(bs), free(A), free(B);
}

// Per-course cache of the exact solution, keyed by the course's uid (env copies
// share it). Not thread-safe: env_diag runs on the host's evaluation thread.
typedef struct CoSol {
    uint64_t uid;
    int ns, depth_k;
    float *V, *M;
    unsigned char* D;
} CoSol;
#define CO_CACHE 2048
static CoSol co_cache[CO_CACHE];
static int co_cache_next = 0;

static const CoSol* co_solution(const Env* e, bool need_depth) {
    CoSol* s = NULL;
    int ns = co_ns(e);
    for (int i = 0; i < CO_CACHE && !s; i++)
        if (co_cache[i].V && co_cache[i].uid == e->uid && co_cache[i].ns == ns) s = &co_cache[i];
    if (!s) {
        s = &co_cache[co_cache_next++ % CO_CACHE];
        if (s->ns != ns) {
            free(s->V), free(s->M), free(s->D);
            s->V = (float*)malloc(sizeof(float) * ns);
            s->M = (float*)malloc(sizeof(float) * ns);
            s->D = (unsigned char*)malloc(ns);
            s->ns = ns;
        }
        s->uid = e->uid, s->depth_k = -1;
        co_solve(e, s->V, s->M);
    }
    if (need_depth && s->depth_k != e->diag_depth) {
        co_depth(e, s->V, s->D);
        s->depth_k = e->diag_depth;
    }
    return s;
}

// Q*(s, a) for the env's current state.
static void co_qstar(const Env* e, float* q) {
    const CoSol* s = co_solution(e, false);
    for (int a = 0; a < ENV_NUM_ACTIONS; a++) q[a] = co_qv(e, s->V, e->x, e->lane, e->v, e->fuel, e->t % e->period, a);
}

// Per-state exact Q*, gap, return sd, and decision depth for eval.dump.
#define ENV_DIAG 1
#define ENV_DIAG_N 14
static const char* env_diag_names[ENV_DIAG_N] = {"x", "lane", "speed", "fuel", "vstar", "qs0", "qs1",
                                                 "qs2", "qs3", "qs4", "gap", "sd", "depth", "t"};
static int env_diag_death(const Env* e) { return e->dead; }
static void env_diag(const Env* e, float* f) {
    const CoSol* s = co_solution(e, e->diag_depth > 0);
    float q[ENV_NUM_ACTIONS];
    for (int a = 0; a < ENV_NUM_ACTIONS; a++) q[a] = co_qv(e, s->V, e->x, e->lane, e->v, e->fuel, e->t % e->period, a);
    float v = q[co_argmax(q)], second = -1.0f;
    for (int a = 0; a < ENV_NUM_ACTIONS; a++)
        if (q[a] < v - CO_TOL && q[a] > second) second = q[a];
    int si = co_idx(e, e->x, e->lane, e->v, e->fuel, e->t % e->period);
    f[0] = (float)e->x, f[1] = (float)e->lane, f[2] = (float)e->v, f[3] = (float)e->fuel, f[4] = v;
    for (int a = 0; a < ENV_NUM_ACTIONS; a++) f[5 + a] = q[a];
    f[10] = second < 0.0f ? 0.0f : v - second;
    f[11] = sqrtf(fmaxf(s->M[si] - v * v, 0.0f));
    f[12] = e->diag_depth > 0 ? (float)s->D[si] : -1.0f;
    f[13] = (float)e->t;
}
