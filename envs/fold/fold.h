// Fold — sheepdog herding environment.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define FD_N 21
#define FD_CELLS (FD_N * FD_N)
#define FD_MAXSHEEP 32
#define FD_MAXWOLF 4
#define FD_PREVIEW 10
#define FD_MAXARR 16
#define FD_FLEE_R2 10
#define FD_WOLF_FEAR_R2 5
#define FD_FEED 8
#define FD_FULL 3
#define FD_GRAZE 8
#define FD_FAR 120

#define FD_PLANES 8
#define FD_GLOBAL 5
#define ENV_NUM_ACTIONS 5
#define ENV_OBS_SIZE (FD_PLANES * FD_CELLS + FD_GLOBAL)  // 3533
#define ENV_GRID_PLANES FD_PLANES  // the obs starts with these planes (model.encoder = conv)
#define ENV_GRID_SIZE FD_N
#define FD_STILL 4

#define FD_OPEN 0
#define FD_WALL 1
#define FD_GATE 2
#define FD_LANE 3

#define FD_OCC_SHEEP 1
#define FD_OCC_WOLF 2
#define FD_OCC_DOG 4

static const int FD_DX[4] = {0, 0, -1, 1}, FD_DY[4] = {-1, 1, 0, 0};

typedef struct FdArrival {
    short t, cell;
    unsigned char wolf;
} FdArrival;

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    int walls, sheep0, sheep_every, wolf_every, max_sheep, horizon, flock, funnel;
    float eaten_penalty;
    // field
    unsigned char grid[FD_CELLS];
    unsigned char gdist[FD_CELLS];  // walking distance from the gate (FD_FAR: cut off)
    int gate, gate_out;
    // state
    unsigned char occ[FD_CELLS];  // FD_OCC_* bits: who stands on each cell
    int dog;
    short sheep[FD_MAXSHEEP];
    int ns;
    short wolf[FD_MAXWOLF];
    unsigned char wolf_feed[FD_MAXWOLF];  // ticks left on a kill
    unsigned char wolf_kills[FD_MAXWOLF];
    int nw;
    FdArrival arr[FD_MAXARR];
    int narr;
    int t, penned, eaten;
    int chased, sated, wolves_in, still;  // episode counts for env_stat_names
    uint32_t noise;  // this episode's noise key
    uint32_t gen;    // draws made so far by this reset (the field and starting positions)
} Env;

#define FD_K_GEN 0
#define FD_K_GRAZE 1
#define FD_K_GRAZE_DIR 2
#define FD_K_ARRIVE 3  // + 1 for a wolf
static inline uint32_t fd_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
// A uniform draw in [0, n) for (tick, id, kind) under the episode's noise key.
static inline int fd_draw(const Env* e, int tick, int id, int kind, int n) {
    uint32_t h = fd_hash(e->noise ^ fd_hash((uint32_t)tick * 0x9E3779B1u ^
                                            fd_hash((uint32_t)id * 8u + (uint32_t)kind + 0x51ED27u)));
    return (int)(h % (unsigned)n);
}
// Reset's draws, in order: a function of the key alone.
static inline int fd_gen(Env* e, int n) { return fd_draw(e, 0, (int)e->gen++, FD_K_GEN, n); }
static unsigned char fd_xs[FD_CELLS], fd_ys[FD_CELLS];  // filled by fd_tables
static inline int fd_x(int c) { return fd_xs[c]; }
static inline int fd_y(int c) { return fd_ys[c]; }
static inline int fd_d2(int a, int b) {
    int dx = fd_x(a) - fd_x(b), dy = fd_y(a) - fd_y(b);
    return dx * dx + dy * dy;
}
static inline int fd_cheb(int a, int b) {
    int dx = abs(fd_x(a) - fd_x(b)), dy = abs(fd_y(a) - fd_y(b));
    return dx > dy ? dx : dy;
}
static short fd_nbr[FD_CELLS][4];  // neighbour in each direction (-1: off the field); filled by fd_tables
static inline int fd_step(int c, int d) { return fd_nbr[c][d]; }
static void fd_tables(void) {
    for (int c = 0; c < FD_CELLS; c++) fd_xs[c] = (unsigned char)(c % FD_N), fd_ys[c] = (unsigned char)(c / FD_N);
    for (int c = 0; c < FD_CELLS; c++)
        for (int d = 0; d < 4; d++) {
            int x = c % FD_N + FD_DX[d], y = c / FD_N + FD_DY[d];
            fd_nbr[c][d] = (short)(x < 0 || y < 0 || x >= FD_N || y >= FD_N ? -1 : y * FD_N + x);
        }
}
static inline bool fd_edge(int c) {
    int x = fd_x(c), y = fd_y(c);
    return x == 0 || y == 0 || x == FD_N - 1 || y == FD_N - 1;
}
static inline int fd_sheep_at(const Env* e, int c) {
    if (!(e->occ[c] & FD_OCC_SHEEP)) return -1;
    for (int i = 0; i < e->ns; i++)
        if (e->sheep[i] == c) return i;
    return -1;
}
static inline int fd_wolf_at(const Env* e, int c) {
    if (!(e->occ[c] & FD_OCC_WOLF)) return -1;
    for (int i = 0; i < e->nw; i++)
        if (e->wolf[i] == c) return i;
    return -1;
}
// open for a sheep: open ground or the gate, nobody there
static inline bool fd_sheep_free(const Env* e, int c) {
    return c >= 0 && (e->grid[c] == FD_OPEN || e->grid[c] == FD_GATE) && !e->occ[c];
}
// open for the dog or a wolf: open ground or the lane, nobody there
static inline bool fd_free(const Env* e, int c) {
    return c >= 0 && (e->grid[c] == FD_OPEN || e->grid[c] == FD_LANE) && !e->occ[c];
}
static inline bool fd_free_open(const Env* e, int c) { return fd_free(e, c) && e->grid[c] == FD_OPEN; }
// open cells next to the lane (where sheep wander in)
static inline bool fd_fence(int c) {
    int x = fd_x(c), y = fd_y(c);
    return x == 1 || y == 1 || x == FD_N - 2 || y == FD_N - 2;
}

static void fd_gate_dist(Env* e) {
    short q[FD_CELLS];
    int h = 0, n = 0;
    memset(e->gdist, FD_FAR, sizeof(e->gdist));
    e->gdist[e->gate] = 0, q[n++] = (short)e->gate;
    while (h < n) {
        int c = q[h++];
        for (int d = 0; d < 4; d++) {
            int b = fd_step(c, d);
            if (b < 0 || e->grid[b] != FD_OPEN || e->gdist[b] != FD_FAR) continue;
            int v = e->gdist[c] + 1;
            e->gdist[b] = (unsigned char)(v < FD_FAR ? v : FD_FAR - 1);
            q[n++] = (short)b;
        }
    }
}

// ------------------------------------------------------------- generation

static bool fd_connected(const Env* e) {
    short q[FD_CELLS];
    unsigned char seen[FD_CELLS] = {0};
    int open = 0, h = 0, n = 0;
    for (int c = 0; c < FD_CELLS; c++) open += e->grid[c] == FD_OPEN;
    seen[e->gate_out] = 1, q[n++] = (short)e->gate_out;
    while (h < n) {
        int c = q[h++];
        for (int d = 0; d < 4; d++) {
            int b = fd_step(c, d);
            if (b >= 0 && !seen[b] && e->grid[b] == FD_OPEN) seen[b] = 1, q[n++] = (short)b;
        }
    }
    return n == open;
}

// The funnel (env.funnel = n > 0) in front of the gate, with f the cells out from
// the gate and l the cells to one side: walls at |l| = 1 for f = 1 .. n (a race one
// cell wide), then flaring one cell out per cell, |l| = f - n + 1 for f = n + 1 .. 2n
// (diagonal, so nothing slips between them). Returns 1 for a wall cell, 2 for a cell
// the funnel keeps open (the race, the flare and the row past its mouth), else 0.
static int fd_funnel_part(const Env* e, int c) {
    int n = e->funnel;
    if (n <= 0) return 0;
    int dx = fd_x(e->gate_out) - fd_x(e->gate), dy = fd_y(e->gate_out) - fd_y(e->gate);
    int rx = fd_x(c) - fd_x(e->gate), ry = fd_y(c) - fd_y(e->gate);
    int f = rx * dx + ry * dy, l = abs(rx * dy + ry * dx);
    if (f >= 1 && f <= n && l == 1) return 1;
    if (f > n && f <= 2 * n && l == f - n + 1) return 1;
    if (f >= 1 && f <= 2 * n + 1 && l <= (f > n ? f - n : 0)) return 2;
    return 0;
}

static void fd_generate(Env* e) {
    for (;;) {
        memset(e->grid, FD_OPEN, sizeof(e->grid));
        for (int c = 0; c < FD_CELLS; c++)
            if (fd_edge(c)) e->grid[c] = FD_LANE;
        int cx = 3 + fd_gen(e, FD_N - 6), cy = 3 + fd_gen(e, FD_N - 6), side = fd_gen(e, 4);
        for (int y = cy - 1; y <= cy + 1; y++)
            for (int x = cx - 1; x <= cx + 1; x++) e->grid[y * FD_N + x] = FD_WALL;
        int center = cy * FD_N + cx;
        e->gate = fd_step(center, side), e->gate_out = fd_step(e->gate, side);
        e->grid[e->gate] = FD_GATE;
        unsigned char keep[FD_CELLS] = {0};  // the funnel's inside: no stone walls
        if (e->funnel > 0)
            for (int c = 0; c < FD_CELLS; c++) {
                int p = fd_funnel_part(e, c);
                if (p == 1 && e->grid[c] == FD_OPEN) e->grid[c] = FD_WALL;
                keep[c] = p == 2;
            }
        for (int s = 0; s < e->walls; s++) {
            int c = fd_gen(e, FD_CELLS), d = fd_gen(e, 4), len = 2 + fd_gen(e, 4);
            for (int k = 0; k < len && c >= 0; k++, c = fd_step(c, d))
                if (e->grid[c] == FD_OPEN && fd_cheb(c, e->gate_out) > 1 && !keep[c]) e->grid[c] = FD_WALL;
        }
        if (fd_connected(e)) break;
    }
    fd_gate_dist(e);
}

static int fd_random_open(Env* e) {
    for (;;) {
        int c = fd_gen(e, FD_CELLS);
        if (fd_free_open(e, c)) return c;
    }
}

// the nearest free cell to c (c itself if free) by walking distance: open ground
// for a sheep, open ground or the lane for a wolf
static int fd_nearest_free(const Env* e, int c, bool wolf) {
    short q[FD_CELLS];
    unsigned char seen[FD_CELLS] = {0};
    int h = 0, n = 0;
    seen[c] = 1, q[n++] = (short)c;
    while (h < n) {
        int a = q[h++];
        if (wolf ? fd_free(e, a) : fd_free_open(e, a)) return a;
        for (int d = 0; d < 4; d++) {
            int b = fd_step(a, d);
            if (b >= 0 && !seen[b] && (e->grid[b] == FD_OPEN || (wolf && e->grid[b] == FD_LANE)))
                seen[b] = 1, q[n++] = (short)b;
        }
    }
    return -1;
}

// ------------------------------------------------------------- dynamics

// The free neighbour (open ground or the gate) or staying that is farthest from
// `from`, if it beats staying; ties go to the one closer to (fx, fy) (scaled by 2),
// then the fixed order.
static int fd_flee(const Env* e, int c, int from, int fx2, int fy2) {
    int best = c, bd = fd_d2(c, from), bf = 1 << 30;
    for (int d = 0; d < 4; d++) {
        int b = fd_step(c, d);
        if (!fd_sheep_free(e, b)) continue;
        int dd = fd_d2(b, from), ex = 2 * fd_x(b) - fx2, ey = 2 * fd_y(b) - fy2, f = ex * ex + ey * ey;
        if (dd > bd || (dd == bd && best != c && f < bf)) best = b, bd = dd, bf = f;
    }
    return best;
}

// Centre of the sheep within 4 cells of sheep i, doubled; returns their count.
static int fd_flock_centre(const Env* e, int i, int* fx2, int* fy2) {
    int sx = 0, sy = 0, n = 0;
    for (int j = 0; j < e->ns; j++)
        if (j != i && fd_cheb(e->sheep[i], e->sheep[j]) <= 4) sx += fd_x(e->sheep[j]), sy += fd_y(e->sheep[j]), n++;
    if (!n) {
        *fx2 = 2 * fd_x(e->sheep[i]), *fy2 = 2 * fd_y(e->sheep[i]);
        return 0;
    }
    *fx2 = (2 * sx + n / 2) / n, *fy2 = (2 * sy + n / 2) / n;
    return n;
}

// Every sheep's flock centre (doubled) and neighbour count, from where they stand now.
static void fd_flock_all(const Env* e, int* fx2, int* fy2, int* nb) {
    int n = e->ns, xs[FD_MAXSHEEP], ys[FD_MAXSHEEP], sx[FD_MAXSHEEP] = {0}, sy[FD_MAXSHEEP] = {0};
    for (int i = 0; i < n; i++) xs[i] = fd_x(e->sheep[i]), ys[i] = fd_y(e->sheep[i]), nb[i] = 0;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            int dx = xs[i] - xs[j], dy = ys[i] - ys[j];
            if (dx > 4 || dx < -4 || dy > 4 || dy < -4) continue;
            sx[i] += xs[j], sy[i] += ys[j], nb[i]++;
            sx[j] += xs[i], sy[j] += ys[i], nb[j]++;
        }
    for (int i = 0; i < n; i++) {
        int k = nb[i];
        fx2[i] = k ? (2 * sx[i] + k / 2) / k : 2 * xs[i];
        fy2[i] = k ? (2 * sy[i] + k / 2) / k : 2 * ys[i];
    }
}

static void fd_remove_sheep(Env* e, int i) {
    e->occ[e->sheep[i]] &= ~FD_OCC_SHEEP;
    e->sheep[i] = e->sheep[--e->ns];
}
static void fd_remove_wolf(Env* e, int i) {
    e->occ[e->wolf[i]] &= ~FD_OCC_WOLF;
    e->wolf[i] = e->wolf[--e->nw];
    e->wolf_feed[i] = e->wolf_feed[e->nw];
    e->wolf_kills[i] = e->wolf_kills[e->nw];
}
static inline bool fd_wolf_hungry(const Env* e, int i) { return !e->wolf_feed[i] && e->wolf_kills[i] < FD_FULL; }
static inline int fd_lane_dist(int c) {
    int x = fd_x(c), y = fd_y(c), m = x < y ? x : y;
    if (FD_N - 1 - x < m) m = FD_N - 1 - x;
    if (FD_N - 1 - y < m) m = FD_N - 1 - y;
    return m;
}

// First step of a shortest path from wolf cell c to the nearest loose sheep (-1: none).
static int fd_wolf_path(const Env* e, int c) {
    short q[FD_CELLS], first[FD_CELLS];
    unsigned char seen[FD_CELLS] = {0};
    int h = 0, n = 0;
    seen[c] = 1, q[n++] = (short)c, first[c] = -1;
    while (h < n) {
        int a = q[h++];
        for (int d = 0; d < 4; d++) {
            int b = fd_step(a, d);
            if (b < 0 || seen[b] || (e->grid[b] != FD_OPEN && e->grid[b] != FD_LANE) || b == e->dog) continue;
            seen[b] = 1, first[b] = a == c ? (short)b : first[a];
            if (fd_sheep_at(e, b) >= 0) return first[b];
            if (fd_wolf_at(e, b) < 0) q[n++] = (short)b;
        }
    }
    return -1;
}

static void fd_wolves(Env* e, bool dog_moved) {
    bool hunt = e->t % 3 != 2;
    for (int i = 0; i < e->nw;) {
        int c = e->wolf[i];
        if (dog_moved && !fd_edge(c) && fd_d2(c, e->dog) <= FD_FLEE_R2) {
            int best = c, bd = fd_d2(c, e->dog);
            for (int d = 0; d < 4; d++) {
                int b = fd_step(c, d);
                if (!fd_free(e, b)) continue;
                int dd = fd_d2(b, e->dog);
                if (dd > bd) best = b, bd = dd;
            }
            e->wolf_feed[i] = 0;
            if (fd_edge(best)) {  // driven out over the fence
                fd_remove_wolf(e, i);
                e->chased++;
                continue;
            }
            e->occ[c] &= ~FD_OCC_WOLF, e->occ[best] |= FD_OCC_WOLF;
            e->wolf[i] = (short)best;
        } else if (e->wolf_feed[i]) {
            e->wolf_feed[i]--;
        } else if (hunt && e->wolf_kills[i] >= FD_FULL) {
            int best = c, be = 1 << 30;
            for (int d = 0; d < 4; d++) {
                int b = fd_step(c, d);
                if (!fd_free(e, b)) continue;
                int m = fd_lane_dist(b);
                if (m < be) best = b, be = m;
            }
            if (fd_edge(c) || fd_edge(best)) {
                fd_remove_wolf(e, i);
                e->sated++;
                continue;
            }
            e->occ[c] &= ~FD_OCC_WOLF, e->occ[best] |= FD_OCC_WOLF;
            e->wolf[i] = (short)best;
        } else if (hunt) {
            int b = fd_wolf_path(e, c);
            if (b >= 0) {
                int s = fd_sheep_at(e, b);
                if (s >= 0) fd_remove_sheep(e, s), e->eaten++, e->wolf_feed[i] = FD_FEED, e->wolf_kills[i]++;
                e->occ[c] &= ~FD_OCC_WOLF, e->occ[b] |= FD_OCC_WOLF;
                e->wolf[i] = (short)b;
            }
        }
        i++;
    }
}

static void fd_arrivals(Env* e) {
    // spawn what is due
    for (int k = 0; k < e->narr;) {
        FdArrival* a = &e->arr[k];
        if (a->t != e->t) {
            k++;
            continue;
        }
        int c = fd_nearest_free(e, a->cell, a->wolf);
        if (c >= 0) {
            if (a->wolf && e->nw < FD_MAXWOLF)
                e->wolf[e->nw] = (short)c, e->wolf_kills[e->nw] = 0, e->wolf_feed[e->nw++] = 0, e->occ[c] |= FD_OCC_WOLF,
                e->wolves_in += e->t >= 0;
            if (!a->wolf && e->ns < e->max_sheep) e->sheep[e->ns++] = (short)c, e->occ[c] |= FD_OCC_SHEEP;
        }
        e->arr[k] = e->arr[--e->narr];
    }
    // draw what is due FD_PREVIEW ticks from now
    int due = e->t + FD_PREVIEW;
    for (int w = 0; w < 2; w++) {
        int every = w ? e->wolf_every : e->sheep_every;
        if (every > 0 && due > 0 && due % every == 0 && due < e->horizon && e->narr < FD_MAXARR) {
            int c, j = 0;
            do c = fd_draw(e, due, j++, FD_K_ARRIVE + w, FD_CELLS);
            while (w ? e->grid[c] != FD_LANE : !fd_fence(c) || e->grid[c] != FD_OPEN);
            e->arr[e->narr].t = (short)due, e->arr[e->narr].cell = (short)c, e->arr[e->narr++].wolf = (unsigned char)w;
        }
    }
}

// One tick without arrivals or the clock: dog, sheep, wolves. Returns sheep penned.
static int fd_move(Env* e, int a) {
    int moved = 0, penned = 0;
    if (a < 4) {
        int b = fd_step(e->dog, a);
        if (fd_free(e, b)) e->occ[e->dog] &= ~FD_OCC_DOG, e->occ[b] |= FD_OCC_DOG, e->dog = b, moved = 1;
    }
    e->still += !moved;
    bool fear = false;
    if (e->t % 2 == 0)
        for (int i = 0; i < e->nw; i++) fear = fear || fd_wolf_hungry(e, i);
    // sheep, farthest from the dog first (ties: lower index)
    int ord[FD_MAXSHEEP], n = e->ns;
    int cx2[FD_MAXSHEEP], cy2[FD_MAXSHEEP], cnb[FD_MAXSHEEP];
    if (n) fd_flock_all(e, cx2, cy2, cnb);
    int key[FD_MAXSHEEP];
    for (int i = 0; i < n; i++) {
        int v = fd_d2(e->sheep[i], e->dog), j = i;  // insertion by key, stable
        for (; j > 0 && key[j - 1] < v; j--) key[j] = key[j - 1], ord[j] = ord[j - 1];
        key[j] = v, ord[j] = i;
    }
    short to[FD_MAXSHEEP];
    for (int k = 0; k < n; k++) {
        int i = ord[k], c = e->sheep[i], fx2 = cx2[i], fy2 = cy2[i], nb = cnb[i], dest = c;
        int threat = -1, td = FD_WOLF_FEAR_R2 + 1;
        if (fear)
            for (int w = 0; w < e->nw; w++)
                if (fd_wolf_hungry(e, w) && fd_d2(c, e->wolf[w]) < td) td = fd_d2(c, e->wolf[w]), threat = e->wolf[w];
        bool scared = moved && fd_d2(c, e->dog) <= FD_FLEE_R2;
        if (scared) dest = fd_flee(e, c, e->dog, fx2, fy2);
        else if (threat >= 0) dest = fd_flee(e, c, threat, fx2, fy2);
        else if (e->flock && nb && e->t % 2 == 0) {
            int ex = 2 * fd_x(c) - fx2, ey = 2 * fd_y(c) - fy2, best = ex * ex + ey * ey;
            if (best > 9) {  // farther than 1.5 cells
                for (int d = 0; d < 4; d++) {
                    int b = fd_step(c, d);
                    if (!fd_sheep_free(e, b)) continue;
                    int bx = 2 * fd_x(b) - fx2, by = 2 * fd_y(b) - fy2, f = bx * bx + by * by;
                    if (f < best) best = f, dest = b;
                }
            }
        }
        if (!scared && threat < 0 && dest == c && fd_draw(e, e->t, c, FD_K_GRAZE, FD_GRAZE) == 0) {
            int b = fd_step(c, fd_draw(e, e->t, c, FD_K_GRAZE_DIR, 4));
            if (fd_sheep_free(e, b)) dest = b;
        }
        e->occ[c] &= ~FD_OCC_SHEEP, e->occ[dest] |= FD_OCC_SHEEP;
        e->sheep[i] = (short)dest;  // move now so later sheep see the cell taken
        to[i] = (short)dest;
    }
    for (int i = n - 1; i >= 0; i--)
        if (to[i] == e->gate) fd_remove_sheep(e, i), penned++;
    e->penned += penned;
    fd_wolves(e, moved);
    return penned;
}

static float fd_tick(Env* e, int a) {
    int eaten = e->eaten, p = fd_move(e, a);
    fd_arrivals(e);
    e->t++;
    return (float)p - e->eaten_penalty * (e->eaten - eaten);
}
static inline float fd_score(const Env* e) { return e->penned - e->eaten_penalty * e->eaten; }

static inline int fd_potential(const Env* e) {
    int s = 0;
    for (int i = 0; i < e->ns; i++) s += e->gdist[e->sheep[i]];
    return s;
}

// ------------------------------------------------------------- observation

// Where field cell c appears in the planes: the dog sits at the centre and the
// field wraps around it.
static inline int fd_view(int dog, int c) {
    int u = fd_x(c) - fd_x(dog) + FD_N / 2 + FD_N, v = fd_y(c) - fd_y(dog) + FD_N / 2 + FD_N;
    return (v % FD_N) * FD_N + u % FD_N;
}

static void fd_observe(Env* e) {
    float* o = e->io.obs;
    int dog = e->dog;
    memset(o, 0, sizeof(float) * FD_PLANES * FD_CELLS);
    for (int c = 0; c < FD_CELLS; c++) {
        if (e->grid[c] == FD_WALL) o[fd_view(dog, c)] = 1;
        if (e->grid[c] == FD_GATE) o[FD_CELLS + fd_view(dog, c)] = 1;
        if (e->grid[c] == FD_LANE) o[7 * FD_CELLS + fd_view(dog, c)] = 1;
    }
    for (int i = 0; i < e->ns; i++) o[2 * FD_CELLS + fd_view(dog, e->sheep[i])] = 1;
    for (int i = 0; i < e->nw; i++) {
        int v = fd_view(dog, e->wolf[i]);
        o[3 * FD_CELLS + v] = (FD_FULL + 1 - e->wolf_kills[i]) / (float)(FD_FULL + 1);
        o[4 * FD_CELLS + v] = e->wolf_feed[i] / (float)FD_FEED;
    }
    for (int k = 0; k < e->narr; k++) {
        float v = (FD_PREVIEW - (e->arr[k].t - e->t) + 1) / (float)FD_PREVIEW;
        float* p = &o[(e->arr[k].wolf ? 6 : 5) * FD_CELLS + fd_view(dog, e->arr[k].cell)];
        if (v > *p) *p = v;
    }
    float* g = o + FD_PLANES * FD_CELLS;
    g[0] = (e->horizon - e->t) / (float)e->horizon;
    g[1] = e->t % 2 == 0;
    g[2] = e->t % 3 != 2;
    g[3] = fd_x(dog) / (float)(FD_N - 1);
    g[4] = fd_y(dog) / (float)(FD_N - 1);
}

// ------------------------------------------------------------- contract

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->walls = cfg_int(cfg, "env.walls");
    e->sheep0 = cfg_int(cfg, "env.sheep0");
    e->sheep_every = cfg_int(cfg, "env.sheep_every");
    e->wolf_every = cfg_int(cfg, "env.wolf_every");
    e->max_sheep = cfg_int(cfg, "env.max_sheep");
    e->horizon = cfg_int(cfg, "env.horizon");
    e->flock = cfg_has(cfg, "env.flock") ? cfg_int(cfg, "env.flock") : 1;
    e->funnel = cfg_has(cfg, "env.funnel") ? cfg_int(cfg, "env.funnel") : 0;
    if (e->funnel < 0) e->funnel = 0;
    if (e->funnel > 4) e->funnel = 4;  // 2n + 1 cells out must fit inside the fence
    e->eaten_penalty = cfg_has(cfg, "env.eaten_penalty") ? (float)cfg_num(cfg, "env.eaten_penalty") : 1.0f;  // 0: sheep never gather (ablation)
    if (e->max_sheep < 1 || e->max_sheep > FD_MAXSHEEP) e->max_sheep = FD_MAXSHEEP;
    if (e->sheep0 > e->max_sheep) e->sheep0 = e->max_sheep;
    if (e->horizon < 1) e->horizon = 1;
    e->noise = fd_hash(seed ^ 0x68E31DA4u);  // env_reset moves on to the first episode's key
    fd_tables();
}

void env_reset(Env* e) {
    e->noise = fd_hash(e->noise + 0x9E3779B9u);  // the next episode's key
    e->gen = 0;
    fd_generate(e);
    e->ns = e->nw = e->narr = 0;
    e->t = e->penned = e->eaten = 0;
    e->chased = e->sated = e->wolves_in = e->still = 0;
    memset(e->occ, 0, sizeof(e->occ));
    e->dog = fd_random_open(e);
    e->occ[e->dog] |= FD_OCC_DOG;
    int centre[2] = {fd_random_open(e), fd_random_open(e)};
    for (int i = 0; i < e->sheep0; i++) {
        int c = centre[i % 2], tries = 0;
        for (;; tries++) {
            int x = fd_x(c) - 2 + fd_gen(e, 5), y = fd_y(c) - 2 + fd_gen(e, 5);
            if (x >= 0 && y >= 0 && x < FD_N && y < FD_N && fd_free_open(e, y * FD_N + x)) {
                c = y * FD_N + x;
                break;
            }
            if (tries > 50) {
                c = fd_random_open(e);
                break;
            }
        }
        e->sheep[e->ns++] = (short)c;
        e->occ[c] |= FD_OCC_SHEEP;
    }
    // the first FD_PREVIEW ticks of arrivals, drawn as if the clock had run
    int t0 = e->t;
    for (e->t = -FD_PREVIEW; e->t < 0; e->t++) fd_arrivals(e);
    e->t = t0;
    fd_observe(e);
}

#define ENV_STATS_N 7
static const char* env_stat_names[ENV_STATS_N] = {"penned", "eaten", "loose_end", "wolves_in",
                                                  "chased_out", "left_full", "still_frac"};

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    *e->io.reward = fd_tick(e, *e->io.action);
    if (e->t >= e->horizon) {
        env_episode_end(&e->log, fd_score(e), e->t, fd_score(e));
        double st[ENV_STATS_N] = {(double)e->penned, (double)e->eaten, (double)e->ns,  (double)e->wolves_in,
                                  (double)e->chased, (double)e->sated, e->still / (double)e->t};
        env_episode_stats(&e->log, st, ENV_STATS_N);
        *e->io.done = 1;
        env_reset(e);
    } else {
        fd_observe(e);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* e, uint32_t seed) { e->noise = fd_hash(seed ^ 0x68E31DA4u); }
void env_free(Env* e) { (void)e; }

#define ENV_NOISE 1
static void env_set_noise(Env* e, uint32_t key) { e->noise = key; }

// Diagnostic counters for eval.dump.
#define ENV_DIAG 1
#define ENV_DIAG_N 4
static const char* env_diag_names[ENV_DIAG_N] = {"t", "penned", "eaten", "loose"};
static int env_diag_death(const Env* e) { (void)e; return 0; }
static void env_diag(const Env* e, float* f) {
    f[0] = (float)e->t, f[1] = (float)e->penned, f[2] = (float)e->eaten, f[3] = (float)e->ns;
}

// ------------------------------------------------------------- render
// The whole field from above (not the dog-centred view the policy sees). The dog's
// scare radius (FD_FLEE_R2) is drawn round it, filled on ticks it moved; arrivals
// show where they will come in with their countdown; a wolf's ring is red while
// hungry, its dots count its kills, and a feeding wolf shows the ticks it has left.
#ifdef ROE_RAYLIB
#define ENV_RENDER 1
#define ENV_RENDER_FPS 10  // below 15: `roe play` steps one tick per key

#define FD_R_CELL 30
#define FD_R_PAD 20
#define FD_R_PANEL 290

static void env_render_init(void) {
    rl::SetTraceLogLevel(rl::LOG_WARNING);
    rl::InitWindow(FD_R_PAD * 3 + FD_N * FD_R_CELL + FD_R_PANEL, FD_R_PAD * 2 + FD_N * FD_R_CELL, "Fold");
}

static void env_render_close(void) { rl::CloseWindow(); }

static int env_human_action(const Env* e) {
    (void)e;
    using namespace rl;
    if (IsKeyPressed(KEY_W) || IsKeyPressed(KEY_UP)) return 0;
    if (IsKeyPressed(KEY_S) || IsKeyPressed(KEY_DOWN)) return 1;
    if (IsKeyPressed(KEY_A) || IsKeyPressed(KEY_LEFT)) return 2;
    if (IsKeyPressed(KEY_D) || IsKeyPressed(KEY_RIGHT)) return 3;
    if (IsKeyPressed(KEY_SPACE)) return FD_STILL;
    return -1;
}

static void env_render(const Env* e, int last_action, float last_reward, int episode, const char* subtitle) {
    using namespace rl;
    static const char* ACT_NAMES[ENV_NUM_ACTIONS] = {"UP", "DOWN", "LEFT", "RIGHT", "LIE STILL"};
    const int cell = FD_R_CELL, pad = FD_R_PAD, board = FD_N * cell;
    const int panel_x = pad * 2 + board;
    const Color muted = Color{142, 160, 171, 255}, text = Color{230, 238, 242, 255};

    // Did the dog move into this tick? (Remembered per tick, so a paused redraw keeps it.)
    static int seen_t = -1, seen_dog = -1, prev_dog = -1;
    if (e->t != seen_t) {
        prev_dog = e->t == seen_t + 1 ? seen_dog : -1;
        seen_t = e->t, seen_dog = e->dog;
    }
    bool moved = prev_dog >= 0 && prev_dog != e->dog;
    // The last finished episode's score (the env resets itself the tick it ends).
    static double seen_n = 0, seen_score = 0, last_score = NAN;
    if (e->log.n < seen_n) seen_n = 0, seen_score = 0, last_score = NAN;
    if (e->log.n > seen_n) last_score = (e->log.score - seen_score) / (e->log.n - seen_n);
    seen_n = e->log.n, seen_score = e->log.score;

    BeginDrawing();
    ClearBackground(Color{17, 22, 25, 255});
    DrawRectangle(pad - 2, pad - 2, board + 4, board + 4, Color{42, 55, 63, 255});

    int fold_c = 2 * e->gate - e->gate_out;  // the fold's middle cell
    auto cx = [&](int c) { return pad + fd_x(c) * cell; };
    auto cy = [&](int c) { return pad + fd_y(c) * cell; };
    auto mid = [&](int c) { return Vector2{(float)(cx(c) + cell / 2), (float)(cy(c) + cell / 2)}; };

    // Field
    for (int c = 0; c < FD_CELLS; c++) {
        int x = cx(c), y = cy(c);
        Color bg = (fd_x(c) + fd_y(c)) & 1 ? Color{82, 124, 61, 255} : Color{88, 132, 66, 255};
        if (e->grid[c] == FD_LANE) bg = Color{112, 92, 68, 255};
        DrawRectangle(x, y, cell, cell, bg);
        if (e->grid[c] == FD_WALL) {
            if (fd_cheb(c, fold_c) <= 1 || fd_funnel_part(e, c) == 1) {
                if (c == fold_c) {
                    DrawRectangle(x + 1, y + 1, cell - 2, cell - 2, Color{201, 168, 92, 255});
                } else {
                    DrawRectangle(x + 1, y + 1, cell - 2, cell - 2, Color{139, 94, 52, 255});
                    DrawRectangleLines(x + 3, y + 3, cell - 6, cell - 6, Color{94, 60, 32, 255});
                }
            } else {
                DrawRectangle(x + 1, y + 1, cell - 2, cell - 2, Color{118, 122, 130, 255});
                DrawRectangleLines(x + 1, y + 1, cell - 2, cell - 2, Color{78, 82, 90, 255});
                DrawLine(x + 2, y + cell / 2, x + cell - 2, y + cell / 2, Color{92, 96, 104, 255});
            }
        } else if (e->grid[c] == FD_GATE) {
            DrawRectangle(x + 1, y + 1, cell - 2, cell - 2, Color{234, 179, 8, 255});
            DrawRectangleLines(x + 4, y + 4, cell - 8, cell - 8, Color{161, 98, 7, 255});
        }
    }
    {  // penned count on the fold
        const char* s = TextFormat("%d", e->penned);
        int w = MeasureText(s, 16);
        DrawText(s, cx(fold_c) + (cell - w) / 2, cy(fold_c) + (cell - 16) / 2, 16, Color{60, 40, 20, 255});
    }

    // Arrivals to come: outline where they will appear, ticks to go inside
    for (int k = 0; k < e->narr; k++) {
        const FdArrival* a = &e->arr[k];
        int c = a->cell, left = a->t - e->t;
        Color col = a->wolf ? Color{248, 113, 113, 255} : Color{241, 245, 249, 255};
        DrawCircleLines((int)mid(c).x, (int)mid(c).y, cell * 0.38f, col);
        const char* s = TextFormat("%d", left);
        int w = MeasureText(s, 12);
        DrawText(s, (int)mid(c).x - w / 2, (int)mid(c).y - 6, 12, col);
    }

    // Dog's scare radius
    float scare = sqrtf(FD_FLEE_R2 + 0.5f) * cell;  // a sheep is scared iff its centre is inside
    Vector2 dm = mid(e->dog);
    if (moved) DrawCircleV(dm, scare, Color{56, 189, 248, 38});
    DrawCircleLines((int)dm.x, (int)dm.y, scare, Color{56, 189, 248, moved ? (unsigned char)150 : (unsigned char)70});

    // Sheep
    for (int i = 0; i < e->ns; i++) {
        Vector2 m = mid(e->sheep[i]);
        DrawCircleV(m, cell * 0.36f, Color{245, 245, 240, 255});
        DrawCircleLines((int)m.x, (int)m.y, cell * 0.36f, Color{160, 160, 150, 255});
        DrawCircleV(Vector2{m.x, m.y - cell * 0.12f}, cell * 0.12f, Color{55, 55, 55, 255});
    }

    // Wolves
    for (int i = 0; i < e->nw; i++) {
        Vector2 m = mid(e->wolf[i]);
        bool full = e->wolf_kills[i] >= FD_FULL, feeding = e->wolf_feed[i] > 0;
        DrawCircleV(m, cell * 0.4f, full ? Color{120, 126, 136, 255} : Color{75, 85, 99, 255});
        if (fd_wolf_hungry(e, i)) {
            DrawCircleLines((int)m.x, (int)m.y, cell * 0.4f, Color{239, 68, 68, 255});
            DrawCircleLines((int)m.x, (int)m.y, cell * 0.4f + 1, Color{239, 68, 68, 255});
        }
        if (feeding) {
            DrawRing(m, cell * 0.42f, cell * 0.5f, -90.0f, -90.0f + 360.0f * e->wolf_feed[i] / FD_FEED, 24,
                     Color{220, 38, 38, 255});
            const char* s = TextFormat("%d", e->wolf_feed[i]);
            DrawText(s, (int)m.x - MeasureText(s, 12) / 2, (int)m.y - 6, 12, WHITE);
        } else {
            DrawCircleV(Vector2{m.x - cell * 0.12f, m.y - cell * 0.06f}, 2.0f, Color{254, 202, 202, 255});
            DrawCircleV(Vector2{m.x + cell * 0.12f, m.y - cell * 0.06f}, 2.0f, Color{254, 202, 202, 255});
        }
        for (int k = 0; k < e->wolf_kills[i]; k++)
            DrawCircleV(Vector2{m.x - 6.0f + 6.0f * k, m.y + cell * 0.24f}, 2.0f, Color{248, 113, 113, 255});
    }

    // Dog
    DrawCircleV(dm, cell * 0.4f, Color{20, 20, 24, 255});
    DrawCircleV(Vector2{dm.x, dm.y + cell * 0.1f}, cell * 0.18f, Color{240, 240, 240, 255});
    DrawCircleLines((int)dm.x, (int)dm.y, cell * 0.4f, Color{56, 189, 248, 255});
    DrawCircleLines((int)dm.x, (int)dm.y, cell * 0.4f + 1, Color{56, 189, 248, 255});

    // Side panel
    Rectangle pr = {(float)panel_x, (float)pad, (float)FD_R_PANEL, (float)board};
    DrawRectangleRounded(pr, 0.03f, 8, Color{25, 33, 38, 255});
    DrawRectangleRoundedLinesEx(pr, 0.03f, 8, 1.0f, Color{42, 55, 63, 255});
    int tx = panel_x + 16, ty = pad + 16, bw = FD_R_PANEL - 32;

    DrawText("FOLD", tx, ty, 24, Color{234, 179, 8, 255});
    DrawText(subtitle, tx, ty + 28, 13, muted);

    DrawText(TextFormat("SCORE: %.1f", fd_score(e)), tx, ty + 56, 22, Color{34, 197, 94, 255});
    DrawText(TextFormat("Penned: %d   Eaten: %d (x%.1f)", e->penned, e->eaten, e->eaten_penalty), tx, ty + 86, 15,
             text);
    DrawText(TextFormat("Loose sheep: %d / %d", e->ns, e->max_sheep), tx, ty + 106, 15, text);
    DrawText(TextFormat("Wolves in: %d  chased: %d  full: %d", e->wolves_in, e->chased, e->sated), tx, ty + 126, 14,
             text);
    DrawText(TextFormat("Still: %.0f%% of ticks", e->t ? 100.0f * e->still / e->t : 0.0f), tx, ty + 146, 14, muted);

    DrawText(TextFormat("Tick: %d / %d", e->t, e->horizon), tx, ty + 176, 16, text);
    DrawRectangle(tx, ty + 198, bw, 8, Color{38, 50, 58, 255});
    DrawRectangle(tx, ty + 198, (int)(bw * (float)e->t / e->horizon), 8, Color{234, 179, 8, 255});

    // What the coming tick does (the observation's flags)
    bool flock = e->t % 2 == 0, hunt = e->t % 3 != 2;
    DrawRectangle(tx, ty + 216, 110, 20, flock ? Color{22, 101, 52, 255} : Color{38, 50, 58, 255});
    DrawText("flock tick", tx + 8, ty + 220, 13, flock ? WHITE : muted);
    DrawRectangle(tx + 120, ty + 216, 120, 20, hunt ? Color{127, 29, 29, 255} : Color{38, 50, 58, 255});
    DrawText("wolves move", tx + 128, ty + 220, 13, hunt ? WHITE : muted);

    DrawText(TextFormat("Episode: %d", episode), tx, ty + 248, 15, muted);
    if (!isnan(last_score)) DrawText(TextFormat("Last episode score: %.1f", last_score), tx, ty + 268, 15, muted);
    DrawText(TextFormat("Last: %s (%+.2f)",
                        last_action >= 0 && last_action < ENV_NUM_ACTIONS ? ACT_NAMES[last_action] : "-",
                        last_reward),
             tx, ty + 290, 14, Color{56, 189, 248, 255});

    // Next arrivals, soonest first
    DrawText("ARRIVING", tx, ty + 320, 13, muted);
    int order[FD_MAXARR], na = e->narr;
    for (int k = 0; k < na; k++) {
        int j = k;
        for (; j > 0 && e->arr[order[j - 1]].t > e->arr[k].t; j--) order[j] = order[j - 1];
        order[j] = k;
    }
    for (int k = 0; k < na && k < 4; k++) {
        const FdArrival* a = &e->arr[order[k]];
        DrawText(TextFormat("%s in %d", a->wolf ? "wolf " : "sheep", a->t - e->t), tx, ty + 338 + 17 * k, 13,
                 a->wolf ? Color{248, 113, 113, 255} : text);
    }

    // Legend & controls
    int ly = ty + 418;
    DrawText("Blue ring = scare radius (filled: dog moved)", tx, ly, 11, muted);
    DrawText("Red ring = hungry wolf, dots = kills", tx, ly + 15, 11, muted);
    DrawText("Outline + number = arrival countdown", tx, ly + 30, 11, muted);
    DrawText("Gold cell = gate, number = penned", tx, ly + 45, 11, muted);
    DrawLine(tx, ly + 66, tx + bw, ly + 66, Color{42, 55, 63, 255});
    DrawText("Eval: Space pause, . step", tx, ly + 76, 12, muted);
    DrawText("      [ / ] speed, R reset", tx, ly + 93, 12, muted);
    DrawText("Play: WASD / arrows, Space still", tx, ly + 112, 12, muted);

    EndDrawing();
}
#endif
