// Switchyard — rail-dispatch environment.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define SY_MAXS 7
#define SY_MAXM 4
#define SY_NCOL 5
#define SY_NENT 2
#define SY_MAXE (SY_NENT + 2 * SY_MAXS + SY_MAXM)  // 20
#define SY_MAXLEN 4
#define SY_MAXQ 8
#define SY_QOBS 5
#define SY_MAXTR 96
#define SY_INF 10000

#define SY_TO_SWITCH 0
#define SY_TO_MERGE 1
#define SY_TO_STATION 2

#define SY_DUE 3      // trains listed per switch
#define SY_HORIZON 12 // merge occupancy look-ahead (ticks)
#define SY_EDGE_FEAT (1 + SY_MAXLEN + SY_MAXS + SY_MAXM + SY_NCOL + SY_NCOL + SY_MAXLEN * SY_NCOL)  // 46
#define SY_SWITCH_FEAT (3 + 2 * SY_NCOL + SY_DUE * (SY_NCOL + 3))                                // 37
#define SY_MERGE_FEAT (1 + SY_HORIZON + 1)                                                       // 14
#define SY_ENTRY_FEAT (1 + SY_QOBS * SY_NCOL + 5)                                                // 31
#define ENV_OBS_SIZE \
    (SY_MAXE * SY_EDGE_FEAT + SY_MAXS * SY_SWITCH_FEAT + SY_MAXM * SY_MERGE_FEAT + SY_NENT * SY_ENTRY_FEAT + 1)
#define ENV_NUM_ACTIONS 10
#define SY_RELEASE0 7
#define SY_WAIT 9

#define SY_ALIVE 0
#define SY_CRASH 1
#define SY_OVERFLOW 2
#define SY_TIMEUP 3

typedef struct SyEdge {
    unsigned char len, to_type, to_idx;  // to_idx: switch, merge or station colour
    unsigned char from_switch;           // 1 + switch index if an out-edge of a switch, else 0
    unsigned char reach;                 // colour bitmask reachable from this edge
} SyEdge;

typedef struct SyTrain {
    signed char edge, cell, color;
} SyTrain;

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    int smin, smax, max_len, queue_cap, max_ticks, ramp;
    float rate0, rate1, wrong_penalty;
    // network
    int S, M, E;
    SyEdge edge[SY_MAXE];
    unsigned char sw_in[SY_MAXS], sw_out[SY_MAXS][2], mg_out[SY_MAXM];
    unsigned char slot[SY_MAXE];               // observation slot of each edge (by its source)
    short dist[SY_MAXE][SY_NCOL];              // ticks from entering an edge to its colour's station
    unsigned char pref[SY_MAXS][SY_NCOL];      // the switch branch toward a colour (dist-minimising)
    short marr[SY_MAXE][SY_NCOL][SY_MAXM];     // ticks from entering an edge to entering merge m's out-edge (-1: never)
    short sarr[SY_MAXE][SY_NCOL][SY_MAXS];     // ticks from entering an edge to passing switch k (-1: never)
    // state
    unsigned char sw_state[SY_MAXS];
    SyTrain tr[SY_MAXTR];
    int ntr;
    signed char q[SY_NENT][SY_MAXQ];
    int qn[SY_NENT];
    int t, status;
    int last_status;  // how the last episode ended; survives the auto-reset (env_diag_death)
    float delivered, misdelivered;
    unsigned int rng;
} Env;

static inline float sy_uniform(Env* e) { return (rand_r(&e->rng) & 0xFFFFFF) * (1.0f / 16777216.0f); }
static inline int sy_rand(Env* e, int n) { return (int)(rand_r(&e->rng) % (unsigned)n); }
static inline float sy_rate(const Env* e) {
    float f = e->ramp > 0 ? (float)e->t / e->ramp : 1.0f, p = e->rate0 + (e->rate1 - e->rate0) * f;
    return p < 1.0f ? p : 1.0f;
}

// ------------------------------------------------------------- generation

static void sy_derive(Env* e) {
    // edges are created upstream-first, so a reverse sweep sees every edge's successors
    for (int i = e->E - 1; i >= 0; i--) {
        SyEdge* g = &e->edge[i];
        for (int c = 0; c < SY_NCOL; c++) {
            for (int m = 0; m < SY_MAXM; m++) e->marr[i][c][m] = -1;
            for (int k = 0; k < SY_MAXS; k++) e->sarr[i][c][k] = -1;
        }
        if (g->to_type == SY_TO_STATION) {
            g->reach = (unsigned char)(1 << g->to_idx);
            for (int c = 0; c < SY_NCOL; c++) e->dist[i][c] = c == g->to_idx ? g->len : SY_INF;
        } else if (g->to_type == SY_TO_MERGE) {
            int o = e->mg_out[g->to_idx];
            g->reach = e->edge[o].reach;
            for (int c = 0; c < SY_NCOL; c++) {
                e->dist[i][c] = e->dist[o][c] >= SY_INF ? SY_INF : (short)(g->len + e->dist[o][c]);
                for (int m = 0; m < SY_MAXM; m++)
                    if (e->marr[o][c][m] >= 0) e->marr[i][c][m] = (short)(g->len + e->marr[o][c][m]);
                for (int k = 0; k < SY_MAXS; k++)
                    if (e->sarr[o][c][k] >= 0) e->sarr[i][c][k] = (short)(g->len + e->sarr[o][c][k]);
                e->marr[i][c][g->to_idx] = g->len;
            }
        } else {
            int k = g->to_idx, o0 = e->sw_out[k][0], o1 = e->sw_out[k][1];
            g->reach = e->edge[o0].reach | e->edge[o1].reach;
            for (int c = 0; c < SY_NCOL; c++) {
                int p = e->dist[o1][c] < e->dist[o0][c] ? 1 : 0, o = e->sw_out[k][p];
                e->pref[k][c] = (unsigned char)p;
                e->dist[i][c] = e->dist[o][c] >= SY_INF ? SY_INF : (short)(g->len + e->dist[o][c]);
                if (e->dist[o][c] < SY_INF) {
                    for (int m = 0; m < SY_MAXM; m++)
                        if (e->marr[o][c][m] >= 0) e->marr[i][c][m] = (short)(g->len + e->marr[o][c][m]);
                    for (int kk = 0; kk < SY_MAXS; kk++)
                        if (e->sarr[o][c][kk] >= 0) e->sarr[i][c][kk] = (short)(g->len + e->sarr[o][c][kk]);
                    e->sarr[i][c][k] = g->len;
                }
            }
        }
    }
}

// Edges reachable from edge i (bitmask over edges).
static uint32_t sy_downstream(const Env* e, int i) {
    uint32_t seen = 0;
    int stack[SY_MAXE * 2], n = 0;
    stack[n++] = i;
    while (n) {
        int j = stack[--n];
        if (seen >> j & 1) continue;
        seen |= 1u << j;
        const SyEdge* g = &e->edge[j];
        if (g->to_type == SY_TO_MERGE) stack[n++] = e->mg_out[g->to_idx];
        else if (g->to_type == SY_TO_SWITCH) stack[n++] = e->sw_out[g->to_idx][0], stack[n++] = e->sw_out[g->to_idx][1];
    }
    return seen;
}

static void sy_generate(Env* e) {
    for (;;) {
        e->S = e->smin + sy_rand(e, e->smax - e->smin + 1);
        e->M = e->S - (SY_NCOL - SY_NENT);
        e->E = 0;
        int open[SY_MAXE], nopen = 0;
        for (int j = 0; j < SY_NENT; j++) {
            e->edge[e->E] = (SyEdge){(unsigned char)(1 + sy_rand(e, e->max_len)), 0, 0, 0, 0};
            open[nopen++] = e->E++;
        }
        int s = 0, m = 0;
        bool ok = true;
        while (s < e->S || m < e->M) {
            bool can_merge = m < e->M && nopen >= 2;
            bool do_merge = can_merge && (s >= e->S || sy_rand(e, e->S - s + e->M - m) >= e->S - s);
            if (do_merge) {
                int a = -1, b = -1;
                for (int tries = 0; tries < 50; tries++) {
                    int i = sy_rand(e, nopen), j = sy_rand(e, nopen);
                    if (i == j) continue;
                    int fi = e->edge[open[i]].from_switch, fj = e->edge[open[j]].from_switch;
                    if (fi && fi == fj) continue;  // both branches of one switch: a pointless loop
                    a = i, b = j;
                    break;
                }
                if (a < 0) {
                    ok = false;
                    break;
                }
                int ea = open[a], eb = open[b];
                e->edge[ea].to_type = e->edge[eb].to_type = SY_TO_MERGE;
                e->edge[ea].to_idx = e->edge[eb].to_idx = (unsigned char)m;
                if (a < b) open[b] = open[--nopen], open[a] = open[--nopen];
                else open[a] = open[--nopen], open[b] = open[--nopen];
                e->edge[e->E] = (SyEdge){(unsigned char)(1 + sy_rand(e, e->max_len)), 0, 0, 0, 0};
                e->mg_out[m++] = (unsigned char)e->E;
                open[nopen++] = e->E++;
            } else if (s < e->S) {
                int i = sy_rand(e, nopen), ei = open[i];
                open[i] = open[--nopen];
                e->edge[ei].to_type = SY_TO_SWITCH, e->edge[ei].to_idx = (unsigned char)s;
                e->sw_in[s] = (unsigned char)ei;
                for (int p = 0; p < 2; p++) {
                    e->edge[e->E] = (SyEdge){(unsigned char)(1 + sy_rand(e, e->max_len)), 0, 0, (unsigned char)(1 + s), 0};
                    e->sw_out[s][p] = (unsigned char)e->E;
                    open[nopen++] = e->E++;
                }
                s++;
            } else {
                ok = false;
                break;
            }
        }
        if (!ok || nopen != SY_NCOL) continue;
        int perm[SY_NCOL];
        for (int c = 0; c < SY_NCOL; c++) perm[c] = c;
        for (int c = SY_NCOL - 1; c > 0; c--) {
            int j = sy_rand(e, c + 1), tmp = perm[c];
            perm[c] = perm[j], perm[j] = tmp;
        }
        for (int i = 0; i < SY_NCOL; i++) e->edge[open[i]].to_type = SY_TO_STATION, e->edge[open[i]].to_idx = (unsigned char)perm[i];
        sy_derive(e);
        for (int j = 0; j < SY_NENT; j++) e->slot[j] = (unsigned char)j;
        for (int k = 0; k < e->S; k++)
            for (int p = 0; p < 2; p++) e->slot[e->sw_out[k][p]] = (unsigned char)(SY_NENT + 2 * k + p);
        for (int mm = 0; mm < e->M; mm++) e->slot[e->mg_out[mm]] = (unsigned char)(SY_NENT + 2 * SY_MAXS + mm);
        bool good = (sy_downstream(e, 0) & sy_downstream(e, 1)) != 0;
        for (int j = 0; j < SY_NENT; j++) good &= __builtin_popcount(e->edge[j].reach) >= 3;
        if (good) return;
    }
}

// ------------------------------------------------------------- dynamics

static int sy_random_color(Env* e, int entry) {
    int r = e->edge[entry].reach, n = __builtin_popcount(r), k = sy_rand(e, n);
    for (int c = 0; c < SY_NCOL; c++)
        if (r >> c & 1 && k-- == 0) return c;
    return 0;
}

static inline bool sy_locked(const Env* e, int k) {
    int in = e->sw_in[k];
    for (int i = 0; i < e->ntr; i++)
        if (e->tr[i].edge == in && e->tr[i].cell == e->edge[in].len - 1) return true;
    return false;
}

// One tick; returns the reward. Sets e->status when the episode ends.
static float sy_tick(Env* e, int a) {
    int released = -1;
    if (a < SY_MAXS) {
        if (a < e->S && !sy_locked(e, a)) e->sw_state[a] ^= 1;
    } else if (a < SY_WAIT) {
        int j = a - SY_RELEASE0;
        if (e->qn[j] > 0) {
            released = e->q[j][0];
            for (int i = 1; i < e->qn[j]; i++) e->q[j][i - 1] = e->q[j][i];
            e->qn[j]--;
        }
    }
    float r = 0.0f;
    int n = 0;
    for (int i = 0; i < e->ntr; i++) {
        SyTrain t = e->tr[i];
        const SyEdge* g = &e->edge[t.edge];
        if (t.cell < g->len - 1) {
            t.cell++;
        } else if (g->to_type == SY_TO_STATION) {
            if (g->to_idx == t.color) r += 1.0f, e->delivered += 1.0f;
            else r -= e->wrong_penalty, e->misdelivered += 1.0f;
            continue;
        } else {
            t.edge = (signed char)(g->to_type == SY_TO_MERGE ? e->mg_out[g->to_idx] : e->sw_out[g->to_idx][e->sw_state[g->to_idx]]);
            t.cell = 0;
        }
        e->tr[n++] = t;
    }
    if (released >= 0) e->tr[n++] = (SyTrain){(signed char)(a - SY_RELEASE0), 0, (signed char)released};
    e->ntr = n;
    for (int i = 0; i < n && !e->status; i++)
        for (int j = i + 1; j < n; j++)
            if (e->tr[i].edge == e->tr[j].edge && e->tr[i].cell == e->tr[j].cell) {
                e->status = SY_CRASH;
                break;
            }
    if (!e->status) {
        float p = sy_rate(e);
        for (int j = 0; j < SY_NENT; j++)
            if (sy_uniform(e) < p) {
                if (e->qn[j] >= e->queue_cap) {
                    e->status = SY_OVERFLOW;
                    break;
                }
                e->q[j][e->qn[j]++] = (signed char)sy_random_color(e, j);
            }
    }
    e->t++;
    if (!e->status && e->t >= e->max_ticks) e->status = SY_TIMEUP;
    return r;
}

static inline float sy_eta(int ticks) { return ticks >= 16 ? 1.0f : ticks / 16.0f; }

static void sy_observe(Env* e) {
    float* o = e->io.obs;
    memset(o, 0, sizeof(float) * ENV_OBS_SIZE);
    // edges
    for (int i = 0; i < e->E; i++) {
        float* f = o + e->slot[i] * SY_EDGE_FEAT;
        const SyEdge* g = &e->edge[i];
        f[0] = 1.0f;
        f[1 + g->len - 1] = 1.0f;
        f += 1 + SY_MAXLEN;
        f[g->to_type == SY_TO_SWITCH ? g->to_idx : g->to_type == SY_TO_MERGE ? SY_MAXS + g->to_idx : SY_MAXS + SY_MAXM + g->to_idx] = 1.0f;
        f += SY_MAXS + SY_MAXM + SY_NCOL;
        for (int c = 0; c < SY_NCOL; c++) f[c] = g->reach >> c & 1;
    }
    for (int i = 0; i < e->ntr; i++) {
        const SyTrain* t = &e->tr[i];
        o[e->slot[t->edge] * SY_EDGE_FEAT + SY_EDGE_FEAT - SY_MAXLEN * SY_NCOL + t->cell * SY_NCOL + t->color] = 1.0f;
    }
    // switches: the soonest trains due through each (by preferred routes)
    float* base = o + SY_MAXE * SY_EDGE_FEAT;
    for (int k = 0; k < e->S; k++) {
        float* f = base + k * SY_SWITCH_FEAT;
        int st = e->sw_state[k];
        f[0] = 1.0f, f[1] = (float)st, f[2] = sy_locked(e, k);
        for (int c = 0; c < SY_NCOL; c++) {
            f[3 + c] = e->edge[e->sw_out[k][st]].reach >> c & 1;
            f[3 + SY_NCOL + c] = e->edge[e->sw_out[k][st ^ 1]].reach >> c & 1;
        }
        int eta[SY_DUE], who[SY_DUE], n = 0;
        for (int i = 0; i < e->ntr; i++) {
            const SyTrain* t = &e->tr[i];
            int x = e->sarr[t->edge][t->color][k];
            if (x < 0) continue;
            int d = x - t->cell, pos = n < SY_DUE ? n++ : SY_DUE;
            if (pos == SY_DUE) {
                if (d >= eta[SY_DUE - 1]) continue;
                pos = SY_DUE - 1;
            }
            while (pos > 0 && eta[pos - 1] > d) eta[pos] = eta[pos - 1], who[pos] = who[pos - 1], pos--;
            eta[pos] = d, who[pos] = i;
        }
        float* g = f + 3 + 2 * SY_NCOL;
        for (int j = 0; j < n; j++, g += SY_NCOL + 3) {
            const SyTrain* t = &e->tr[who[j]];
            g[t->color] = 1.0f;
            g[SY_NCOL] = sy_eta(eta[j]);
            g[SY_NCOL + 1] = e->pref[k][t->color] != st;
            // its next switch: the first on its route (no switch passes sooner)
            bool next = true;
            for (int kk = 0; kk < e->S && next; kk++) {
                int y = e->sarr[t->edge][t->color][kk];
                if (kk != k && y >= 0 && y - t->cell < eta[j]) next = false;
            }
            g[SY_NCOL + 2] = next;
        }
    }
    // merges: arrivals per tick if the switches stay put (trains on track move deterministically)
    base += SY_MAXS * SY_SWITCH_FEAT;
    for (int m = 0; m < e->M; m++) base[m * SY_MERGE_FEAT] = 1.0f;
    {
        signed char ed[SY_MAXTR], ce[SY_MAXTR];
        bool gone[SY_MAXTR] = {false};
        for (int i = 0; i < e->ntr; i++) ed[i] = e->tr[i].edge, ce[i] = e->tr[i].cell;
        for (int d = 1; d <= SY_HORIZON; d++)
            for (int i = 0; i < e->ntr; i++) {
                if (gone[i]) continue;
                const SyEdge* g = &e->edge[ed[i]];
                if (ce[i] < g->len - 1) ce[i]++;
                else if (g->to_type == SY_TO_STATION) gone[i] = true;
                else if (g->to_type == SY_TO_SWITCH) ed[i] = (signed char)e->sw_out[g->to_idx][e->sw_state[g->to_idx]], ce[i] = 0;
                else {
                    float* f = base + g->to_idx * SY_MERGE_FEAT;
                    f[d] = f[d] > 0.0f ? 1.0f : 0.5f;
                    if (f[d] == 1.0f) f[1 + SY_HORIZON] = 1.0f;
                    ed[i] = (signed char)e->mg_out[g->to_idx], ce[i] = 0;
                }
            }
    }
    // entries: the queue, and what releasing its front train now would do
    base += SY_MAXM * SY_MERGE_FEAT;
    for (int j = 0; j < SY_NENT; j++) {
        float* f = base + j * SY_ENTRY_FEAT;
        f[0] = (float)e->qn[j] / e->queue_cap;
        for (int i = 0; i < e->qn[j] && i < SY_QOBS; i++) f[1 + i * SY_NCOL + e->q[j][i]] = 1.0f;
        if (e->qn[j] == 0) continue;
        float* g = f + 1 + SY_QOBS * SY_NCOL;
        int c = e->q[j][0], wrong = 0, first = SY_INF;
        for (int m = 0; m < e->M; m++) {
            if (e->marr[j][c][m] < 0) continue;
            int at = 1 + e->marr[j][c][m];
            for (int i = 0; i < e->ntr; i++) {
                int x = e->marr[e->tr[i].edge][e->tr[i].color][m];
                if (x >= 0 && x - e->tr[i].cell == at) g[0] = 1.0f;
            }
        }
        for (int k = 0; k < e->S; k++) {
            if (e->sarr[j][c][k] < 0) continue;
            int at = 1 + e->sarr[j][c][k];
            for (int i = 0; i < e->ntr; i++) {
                const SyTrain* t = &e->tr[i];
                int x = e->sarr[t->edge][t->color][k];
                if (x >= 0 && abs(x - t->cell - at) <= 1 && e->pref[k][t->color] != e->pref[k][c]) g[1] = 1.0f;
            }
            if (e->pref[k][c] != e->sw_state[k]) {
                wrong++;
                if (at < first) first = at;
            }
        }
        g[2] = wrong >= 4 ? 1.0f : wrong / 4.0f;
        g[3] = wrong ? sy_eta(first) : 1.0f;
        int len = 1 + e->dist[j][c];
        g[4] = len >= 20 ? 1.0f : len / 20.0f;
    }
    base += SY_NENT * SY_ENTRY_FEAT;
    base[0] = sy_rate(e);
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->smin = cfg_int(cfg, "env.switches_min");
    e->smax = cfg_int(cfg, "env.switches_max");
    e->max_len = cfg_int(cfg, "env.max_len");
    e->queue_cap = cfg_int(cfg, "env.queue");
    e->max_ticks = cfg_int(cfg, "env.max_ticks");
    e->ramp = cfg_int(cfg, "env.ramp");
    e->rate0 = cfg_float(cfg, "env.rate0");
    e->rate1 = cfg_float(cfg, "env.rate1");
    e->wrong_penalty = cfg_float(cfg, "env.wrong_penalty");
    if (e->smin < SY_NCOL - SY_NENT) e->smin = SY_NCOL - SY_NENT;
    if (e->smax > SY_MAXS) e->smax = SY_MAXS;
    if (e->smin > e->smax) e->smin = e->smax;
    if (e->max_len < 1) e->max_len = 1;
    if (e->max_len > SY_MAXLEN) e->max_len = SY_MAXLEN;
    if (e->queue_cap < 1) e->queue_cap = 1;
    if (e->queue_cap > SY_MAXQ) e->queue_cap = SY_MAXQ;
    e->rng = seed ? seed : 1;
}

void env_reset(Env* e) {
    sy_generate(e);
    memset(e->sw_state, 0, sizeof(e->sw_state));
    for (int k = 0; k < e->S; k++) e->sw_state[k] = (unsigned char)sy_rand(e, 2);
    e->ntr = 0;
    e->qn[0] = e->qn[1] = 0;
    e->t = 0, e->status = SY_ALIVE;
    e->delivered = e->misdelivered = 0.0f;
    for (int j = 0; j < SY_NENT; j++) e->q[j][e->qn[j]++] = (signed char)sy_random_color(e, j);
    sy_observe(e);
}

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    float r = sy_tick(e, *e->io.action);
    *e->io.reward = r;
    if (e->status) {
        float sc = e->delivered - e->wrong_penalty * e->misdelivered;
        env_episode_end(&e->log, sc, e->t, sc);
        e->last_status = e->status;
        *e->io.done = 1;
        env_reset(e);
    } else {
        sy_observe(e);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1; }
void env_free(Env* e) { (void)e; }

// Diagnostic counters for eval.dump.
#define ENV_DIAG 1
#define ENV_DIAG_N 4
static const char* env_diag_names[ENV_DIAG_N] = {"t", "right", "wrong", "queue_cap"};
static int env_diag_death(const Env* e) { return e->last_status == SY_CRASH || e->last_status == SY_OVERFLOW; }
static void env_diag(const Env* e, float* f) {
    f[0] = (float)e->t, f[1] = e->delivered, f[2] = e->misdelivered, f[3] = (float)e->queue_cap;
}

// ------------------------------------------------------------- reference dispatcher
// Greedy: flip the switch the nearest approaching train needs; else release a
// train (longer queue first) that clashes with no train in flight: no shared
// merge arrival tick, and no switch it passes within one tick of a train needing
// the other branch; else wait. Predictions assume preferred routes.

// Ticks until train i passes its next switch, and that switch (-1: none ahead).
static int sy_next_switch(const Env* e, const SyTrain* t, int* eta) {
    int ed = t->edge, d = e->edge[ed].len - t->cell;
    for (;;) {
        const SyEdge* g = &e->edge[ed];
        if (g->to_type == SY_TO_SWITCH) {
            *eta = d;
            return g->to_idx;
        }
        if (g->to_type == SY_TO_STATION) return -1;
        ed = e->mg_out[g->to_idx];
        d += e->edge[ed].len;
    }
}

static int sy_greedy(const Env* e) {
    int claim_eta[SY_MAXS], claim_port[SY_MAXS];
    for (int k = 0; k < SY_MAXS; k++) claim_eta[k] = SY_INF, claim_port[k] = -1;
    for (int i = 0; i < e->ntr; i++) {
        int eta, k = sy_next_switch(e, &e->tr[i], &eta);
        if (k < 0 || eta >= claim_eta[k]) continue;
        int c = e->tr[i].color, o0 = e->sw_out[k][0], o1 = e->sw_out[k][1];
        claim_eta[k] = eta;
        claim_port[k] = e->dist[o0][c] >= SY_INF && e->dist[o1][c] >= SY_INF ? -1 : e->pref[k][c];
    }
    int best = -1, beta = SY_INF;
    for (int k = 0; k < e->S; k++)
        if (claim_port[k] >= 0 && claim_port[k] != e->sw_state[k] && claim_eta[k] >= 2 && claim_eta[k] < beta)
            best = k, beta = claim_eta[k];
    if (best >= 0) return best;
    int order[2] = {0, 1};
    if (e->qn[1] > e->qn[0]) order[0] = 1, order[1] = 0;
    for (int oi = 0; oi < 2; oi++) {
        int j = order[oi];
        if (e->qn[j] == 0) continue;
        int c = e->q[j][0];
        bool clash = false;
        for (int m = 0; m < e->M && !clash; m++) {
            if (e->marr[j][c][m] < 0) continue;
            int at = 1 + e->marr[j][c][m];
            for (int i = 0; i < e->ntr; i++) {
                const SyTrain* t = &e->tr[i];
                int x = e->marr[t->edge][t->color][m];
                if (x >= 0 && x - t->cell == at) {
                    clash = true;
                    break;
                }
            }
        }
        for (int k = 0; k < e->S && !clash; k++) {
            if (e->sarr[j][c][k] < 0) continue;
            int at = 1 + e->sarr[j][c][k];
            for (int i = 0; i < e->ntr; i++) {
                const SyTrain* t = &e->tr[i];
                int x = e->sarr[t->edge][t->color][k];
                if (x >= 0 && abs(x - t->cell - at) <= 1 && e->pref[k][t->color] != e->pref[k][c]) {
                    clash = true;
                    break;
                }
            }
        }
        if (!clash) return SY_RELEASE0 + j;
    }
    return SY_WAIT;
}
