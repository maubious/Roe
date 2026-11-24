// Backburn — wildland firefighting gridworld.
#pragma once

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define GRID_N 15
#define CELLS (GRID_N * GRID_N)
#define PLANES 8
#define GLOBALS 15

#define ENV_GRID_PLANES PLANES
#define ENV_GRID_SIZE GRID_N
#define ENV_OBS_SIZE (PLANES * CELLS + GLOBALS)  // 1815
#define ENV_NUM_ACTIONS 8

#define TERRAIN_WATER 0
#define TERRAIN_ROCK 1
#define TERRAIN_DIRT 2
#define TERRAIN_ASH 3
#define TERRAIN_GRASS 4
#define TERRAIN_HALF_TIMBER 5
#define TERRAIN_TIMBER 6
#define TERRAIN_TOWN 7

#define ACT_N 0
#define ACT_E 1
#define ACT_S 2
#define ACT_W 3
#define ACT_WAIT 4
#define ACT_DIG 5
#define ACT_IGNITE 6
#define ACT_DOUSE 7

static const int DIR_X[4] = {0, 1, 0, -1};
static const int DIR_Y[4] = {-1, 0, 1, 0};

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    int num_towns, horizon, max_hp, max_water, shift_min, shift_max, fire_every;
    float town_value, timber_value, grass_cost, hp_penalty, spot_prob;
    // board state
    unsigned char terrain[CELLS];
    unsigned char burn[CELLS];
    unsigned char fuse[CELLS];
    // crew & wind
    int crew, hp, water;
    int wind, wind_next, shift_in, fire_cd;
    // episode accounting
    int t, towns_init, towns_lost, timber_init;
    float initial_value, ep_return;
    int died;
    unsigned int rng;    // map generation and the noise key at reset
    unsigned int noise;  // this episode's exogenous noise key (fire spread, embers, wind)
} Env;

static int burn_duration(unsigned char ter) {
    if (ter == TERRAIN_GRASS) return 2;
    if (ter == TERRAIN_TOWN) return 4;
    if (ter == TERRAIN_HALF_TIMBER) return 4;
    assert(ter == TERRAIN_TIMBER);
    return 5;
}

static void observe(Env* e) {
    float* o = e->io.obs;
    memset(o, 0, sizeof(float) * PLANES * CELLS);
    int cx = e->crew % GRID_N, cy = e->crew / GRID_N;
    const int half = GRID_N / 2;
    for (int c = 0; c < CELLS; c++) {
        int x = c % GRID_N, y = c / GRID_N;
        int u = (x - cx + half + GRID_N) % GRID_N;
        int v = (y - cy + half + GRID_N) % GRID_N;
        int idx = v * GRID_N + u;
        unsigned char ter = e->terrain[c];
        if (ter == TERRAIN_WATER) o[idx] = 1.0f;
        else if (ter == TERRAIN_ROCK) o[idx] = 0.5f;
        else if (ter == TERRAIN_DIRT || ter == TERRAIN_ASH) o[CELLS + idx] = 1.0f;
        else if (ter == TERRAIN_GRASS) o[2 * CELLS + idx] = 1.0f;
        else if (ter == TERRAIN_HALF_TIMBER) o[3 * CELLS + idx] = 0.5f;
        else if (ter == TERRAIN_TIMBER) o[3 * CELLS + idx] = 1.0f;
        else if (ter == TERRAIN_TOWN) o[4 * CELLS + idx] = 1.0f;
        if (e->burn[c] > 0) o[5 * CELLS + idx] = e->burn[c] / 5.0f;
        if (e->fuse[c] > 0) o[6 * CELLS + idx] = 1.0f;
        if (x == 0 || y == 0 || x == GRID_N - 1 || y == GRID_N - 1) o[7 * CELLS + idx] = 1.0f;
    }

    float* g = o + PLANES * CELLS;
    for (int d = 0; d < 4; d++) {
        g[d] = (e->wind == d) ? 1.0f : 0.0f;
        g[4 + d] = (e->wind_next == d) ? 1.0f : 0.0f;
    }
    g[8] = e->shift_in / (float)e->shift_max;
    g[9] = e->water / (float)e->max_water;
    g[10] = e->hp / (float)e->max_hp;
    g[11] = (e->horizon - e->t) / (float)e->horizon;
    g[12] = cx / (float)(GRID_N - 1);
    g[13] = cy / (float)(GRID_N - 1);
    g[14] = e->fire_cd / (float)e->fire_every;
}

// A uniform 32-bit draw for (tick, cell, kind) under the episode's noise key.
static inline uint32_t noise_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
static inline uint32_t noise_draw(const Env* e, int cell, int kind) {
    return noise_hash(e->noise ^ noise_hash((uint32_t)e->t * 0x9E3779B1u ^
                                            noise_hash((uint32_t)cell * 8u + (uint32_t)kind + 0x51ED27u)));
}
#define WIND_CELL CELLS  // the wind's draws use a cell index past the board

static float advance_fire(Env* e) {
    e->t++;
    e->shift_in--;
    if (e->shift_in <= 0) {
        e->wind = e->wind_next;
        e->wind_next = (e->wind + 1 + (int)(noise_draw(e, WIND_CELL, 0) % 3)) & 3;
        e->shift_in = e->shift_min + (int)(noise_draw(e, WIND_CELL, 1) % (unsigned)(e->shift_max - e->shift_min + 1));
    }
    e->fire_cd--;
    if (e->fire_cd > 0) {
        for (int c = 0; c < CELLS; c++)
            if (e->fuse[c] == 2) e->fuse[c] = 1;
        return 0.0f;
    }
    e->fire_cd = e->fire_every;

    unsigned char ignite[CELLS];
    memset(ignite, 0, sizeof(ignite));
    int wx = DIR_X[e->wind], wy = DIR_Y[e->wind];
    int sx = -wy, sy = wx;

    for (int c = 0; c < CELLS; c++) {
        if (e->burn[c] == 0) continue;
        int x = c % GRID_N, y = c / GRID_N;
        for (int d = 0; d < 4; d++) {
            int nx = x + DIR_X[d], ny = y + DIR_Y[d];
            if (nx < 0 || ny < 0 || nx >= GRID_N || ny >= GRID_N) continue;
            int nb = ny * GRID_N + nx;
            unsigned char ter = e->terrain[nb];
            if (e->burn[nb] > 0 || ter < TERRAIN_GRASS) continue;
            int dot = DIR_X[d] * wx + DIR_Y[d] * wy;
            float p;
            if (dot > 0) p = (ter == TERRAIN_GRASS) ? 0.75f : 0.55f;
            else if (dot == 0) p = (ter == TERRAIN_GRASS) ? 0.30f : 0.18f;
            else p = (ter == TERRAIN_GRASS) ? 0.12f : 0.06f;
            if ((float)(noise_draw(e, c, d) & 0xFFFF) < p * 65536.0f) ignite[nb] = 1;
        }
        // Intense timber fires throw spotting embers 2..3 cells downwind over narrow breaks.
        if ((e->terrain[c] == TERRAIN_TIMBER || e->terrain[c] == TERRAIN_HALF_TIMBER) && e->burn[c] >= 3) {
            const int ox[4] = {2 * wx, 3 * wx, 2 * wx + sx, 2 * wx - sx};
            const int oy[4] = {2 * wy, 3 * wy, 2 * wy + sy, 2 * wy - sy};
            const float sp[4] = {e->spot_prob, e->spot_prob / 3.0f, e->spot_prob / 3.0f, e->spot_prob / 3.0f};
            for (int k = 0; k < 4; k++) {
                int nx = x + ox[k], ny = y + oy[k];
                if (nx < 0 || ny < 0 || nx >= GRID_N || ny >= GRID_N) continue;
                int nb = ny * GRID_N + nx;
                if (e->burn[nb] == 0 && e->terrain[nb] >= TERRAIN_GRASS) {
                    if ((float)(noise_draw(e, c, 4 + k) & 0xFFFF) < sp[k] * 65536.0f) ignite[nb] = 1;
                }
            }
        }
    }

    float rew = 0.0f;
    for (int c = 0; c < CELLS; c++) {
        if (e->burn[c] > 0) {
            e->burn[c]--;
            if (e->burn[c] == 0) e->terrain[c] = TERRAIN_ASH;
        } else if (e->fuse[c] == 1) {
            e->fuse[c] = 0;
            ignite[c] = 1;
        } else if (e->fuse[c] == 2) {
            e->fuse[c] = 1;
        }
        if (ignite[c] && e->burn[c] == 0 && e->terrain[c] >= TERRAIN_GRASS) {
            e->fuse[c] = 0;
            unsigned char ter = e->terrain[c];
            e->burn[c] = (unsigned char)burn_duration(ter);
            if (ter == TERRAIN_TOWN) {
                rew -= e->town_value;
                e->towns_lost++;
            } else if (ter == TERRAIN_TIMBER) {
                rew -= e->timber_value;
            } else if (ter == TERRAIN_HALF_TIMBER) {
                rew -= 0.5f * e->timber_value;
            } else {
                rew -= e->grass_cost;
            }
        }
    }
    return rew;
}

static float surviving_value(const Env* e, int* towns_out, int* active_out) {
    float val = 0.0f;
    int towns = 0, active = 0;
    for (int c = 0; c < CELLS; c++) {
        if (e->burn[c] > 0 || e->fuse[c] > 0) {
            active++;
            continue;
        }
        if (e->terrain[c] == TERRAIN_TOWN) {
            val += e->town_value;
            towns++;
        } else if (e->terrain[c] == TERRAIN_TIMBER) {
            val += e->timber_value;
        } else if (e->terrain[c] == TERRAIN_HALF_TIMBER) {
            val += 0.5f * e->timber_value;
        }
    }
    if (towns_out) *towns_out = towns;
    if (active_out) *active_out = active;
    return val;
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->num_towns = cfg_int(cfg, "env.num_towns");
    e->horizon = cfg_int(cfg, "env.horizon");
    e->max_hp = cfg_int(cfg, "env.max_hp");
    e->max_water = cfg_int(cfg, "env.max_water");
    e->shift_min = cfg_int(cfg, "env.shift_min");
    e->shift_max = cfg_int(cfg, "env.shift_max");
    e->fire_every = cfg_int(cfg, "env.fire_every");
    e->town_value = (float)cfg_num(cfg, "env.town_value");
    e->timber_value = (float)cfg_num(cfg, "env.timber_value");
    e->grass_cost = (float)cfg_num(cfg, "env.grass_cost");
    e->hp_penalty = (float)cfg_num(cfg, "env.hp_penalty");
    e->spot_prob = (float)cfg_num(cfg, "env.spot_prob");
    assert(e->num_towns >= 1 && e->num_towns <= 16);
    assert(e->horizon >= 10);
    assert(e->max_hp >= 1 && e->max_water >= 1);
    assert(e->shift_min >= 5 && e->shift_max >= e->shift_min);
    assert(e->fire_every >= 1 && e->fire_every <= 10);
    e->rng = seed ? seed : 1;
    e->died = 0;
}

void env_reset(Env* e) {
    memset(e->burn, 0, sizeof(e->burn));
    memset(e->fuse, 0, sizeof(e->fuse));
    e->noise = (uint32_t)rand_r(&e->rng);

    // Smooth value noise over a 5 x 5 control lattice for contiguous grass & timber stands.
    float noise[5][5];
    for (int j = 0; j < 5; j++)
        for (int i = 0; i < 5; i++) noise[j][i] = (rand_r(&e->rng) & 0xFFFF) / 65536.0f;

    for (int y = 0; y < GRID_N; y++) {
        float fy = (y * 4.0f) / (GRID_N - 1);
        int j0 = (int)fy, j1 = j0 < 4 ? j0 + 1 : 4;
        float ty = fy - j0;
        for (int x = 0; x < GRID_N; x++) {
            float fx = (x * 4.0f) / (GRID_N - 1);
            int i0 = (int)fx, i1 = i0 < 4 ? i0 + 1 : 4;
            float tx = fx - i0;
            float a = noise[j0][i0] * (1.0f - tx) + noise[j0][i1] * tx;
            float b = noise[j1][i0] * (1.0f - tx) + noise[j1][i1] * tx;
            float v = a * (1.0f - ty) + b * ty;
            e->terrain[y * GRID_N + x] = (v > 0.52f) ? TERRAIN_TIMBER : TERRAIN_GRASS;
        }
    }

    // Carve one crossing river (WATER, refills tank) and one crossing granite ridge (ROCK, no refill),
    // each with 2..3 cell wide dry passes between the four valleys.
    int row_b = 4 + (int)(rand_r(&e->rng) % (GRID_N - 8));
    int col_b = 4 + (int)(rand_r(&e->rng) % (GRID_N - 8));
    int pass_h1 = 1 + (int)(rand_r(&e->rng) % (col_b - 2));
    int pass_h2 = col_b + 1 + (int)(rand_r(&e->rng) % (GRID_N - col_b - 3));
    int pass_v1 = 1 + (int)(rand_r(&e->rng) % (row_b - 2));
    int pass_v2 = row_b + 1 + (int)(rand_r(&e->rng) % (GRID_N - row_b - 3));
    int w_h1 = 2 + (int)(rand_r(&e->rng) % 2);
    int w_h2 = 2 + (int)(rand_r(&e->rng) % 2);
    int w_v1 = 2 + (int)(rand_r(&e->rng) % 2);
    int w_v2 = 2 + (int)(rand_r(&e->rng) % 2);
    unsigned char h_ter = (rand_r(&e->rng) & 1) ? TERRAIN_WATER : TERRAIN_ROCK;
    unsigned char v_ter = (h_ter == TERRAIN_WATER) ? TERRAIN_ROCK : TERRAIN_WATER;

    int rcur = row_b;
    for (int x = 0; x < GRID_N; x++) {
        bool in_pass = (x >= pass_h1 && x < pass_h1 + w_h1) || (x >= pass_h2 && x < pass_h2 + w_h2);
        if (!in_pass) e->terrain[rcur * GRID_N + x] = h_ter;
        if (x % 3 == 2) {
            rcur += (int)(rand_r(&e->rng) % 3) - 1;
            if (rcur < 3) rcur = 3;
            if (rcur > GRID_N - 4) rcur = GRID_N - 4;
        }
    }
    int ccur = col_b;
    for (int y = 0; y < GRID_N; y++) {
        bool in_pass = (y >= pass_v1 && y < pass_v1 + w_v1) || (y >= pass_v2 && y < pass_v2 + w_v2);
        if (!in_pass) e->terrain[y * GRID_N + ccur] = v_ter;
        if (y % 3 == 2) {
            ccur += (int)(rand_r(&e->rng) % 3) - 1;
            if (ccur < 3) ccur = 3;
            if (ccur > GRID_N - 4) ccur = GRID_N - 4;
        }
    }

    // Initial wind and forecasted shift.
    e->wind = (int)(rand_r(&e->rng) & 3);
    e->wind_next = (e->wind + 1 + (int)(rand_r(&e->rng) % 3)) & 3;
    e->shift_in = e->shift_min + (int)(rand_r(&e->rng) % (unsigned)(e->shift_max - e->shift_min + 1));

    // Place a 3-cell intense timber crown firefront along the upwind border (cannot be cheese-doused).
    int fx = 0, fy = 0;
    for (int tries = 0; tries < 200; tries++) {
        if (e->wind == ACT_E) { fx = 1 + (int)(rand_r(&e->rng) % 2); fy = 1 + (int)(rand_r(&e->rng) % (GRID_N - 2)); }
        else if (e->wind == ACT_W) { fx = GRID_N - 2 - (int)(rand_r(&e->rng) % 2); fy = 1 + (int)(rand_r(&e->rng) % (GRID_N - 2)); }
        else if (e->wind == ACT_S) { fy = 1 + (int)(rand_r(&e->rng) % 2); fx = 1 + (int)(rand_r(&e->rng) % (GRID_N - 2)); }
        else { fy = GRID_N - 2 - (int)(rand_r(&e->rng) % 2); fx = 1 + (int)(rand_r(&e->rng) % (GRID_N - 2)); }
        if (e->terrain[fy * GRID_N + fx] >= TERRAIN_GRASS) break;
    }
    int fire0 = fy * GRID_N + fx;
    e->terrain[fire0] = TERRAIN_TIMBER;
    e->burn[fire0] = (unsigned char)burn_duration(TERRAIN_TIMBER);
    int sx = -DIR_Y[e->wind], sy = DIR_X[e->wind];
    const int front_off[2] = {-1, 1};
    for (int k = 0; k < 2; k++) {
        int nx = fx + sx * front_off[k], ny = fy + sy * front_off[k];
        if (nx >= 0 && ny >= 0 && nx < GRID_N && ny < GRID_N && e->terrain[ny * GRID_N + nx] >= TERRAIN_GRASS) {
            int nb = ny * GRID_N + nx;
            e->terrain[nb] = TERRAIN_TIMBER;
            e->burn[nb] = (unsigned char)burn_duration(TERRAIN_TIMBER);
        }
    }

    // Place protected towns at safe distance from the initial ignition.
    e->towns_init = 0;
    for (int tries = 0; tries < 500 && e->towns_init < e->num_towns; tries++) {
        int x = 1 + (int)(rand_r(&e->rng) % (GRID_N - 2));
        int y = 1 + (int)(rand_r(&e->rng) % (GRID_N - 2));
        int c = y * GRID_N + x;
        if (e->terrain[c] != TERRAIN_GRASS && e->terrain[c] != TERRAIN_TIMBER) continue;
        if (e->burn[c] > 0) continue;
        int dist = abs(x - fx) + abs(y - fy);
        if (dist < 6) continue;
        e->terrain[c] = TERRAIN_TOWN;
        e->towns_init++;
    }
    assert(e->towns_init == e->num_towns);

    // Place crew on passable, unburned ground between fire and towns.
    e->crew = -1;
    for (int tries = 0; tries < 500; tries++) {
        int x = 2 + (int)(rand_r(&e->rng) % (GRID_N - 4));
        int y = 2 + (int)(rand_r(&e->rng) % (GRID_N - 4));
        int c = y * GRID_N + x;
        if (e->terrain[c] < TERRAIN_DIRT || e->burn[c] > 0) continue;
        if (abs(x - fx) + abs(y - fy) >= 5) {
            e->crew = c;
            break;
        }
    }
    assert(e->crew >= 0);

    e->hp = e->max_hp;
    e->water = e->max_water;
    e->t = 0;
    e->fire_cd = e->fire_every;
    e->towns_lost = 0;
    e->ep_return = 0.0f;
    e->timber_init = 0;
    for (int c = 0; c < CELLS; c++)
        if (e->terrain[c] == TERRAIN_TIMBER && e->burn[c] == 0) e->timber_init++;
    e->initial_value = surviving_value(e, NULL, NULL);
    assert(e->initial_value > 0.0f);
    observe(e);
}

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->died = 0;
    int act = *e->io.action;
    assert(act >= 0 && act < ENV_NUM_ACTIONS);

    float rew = 0.0f;
    int cx = e->crew % GRID_N, cy = e->crew / GRID_N;

    if (act <= ACT_W) {
        int nx = cx + DIR_X[act], ny = cy + DIR_Y[act];
        if (nx >= 0 && ny >= 0 && nx < GRID_N && ny < GRID_N) {
            int nb = ny * GRID_N + nx;
            if (e->terrain[nb] >= TERRAIN_DIRT && e->burn[nb] == 0) {
                e->crew = nb;
                cx = nx;
                cy = ny;
            }
        }
    } else if (act == ACT_DIG) {
        unsigned char ter = e->terrain[e->crew];
        e->fuse[e->crew] = 0;
        if (ter == TERRAIN_GRASS) {
            e->terrain[e->crew] = TERRAIN_DIRT;
        } else if (ter == TERRAIN_TIMBER) {
            e->terrain[e->crew] = TERRAIN_HALF_TIMBER;
        } else if (ter == TERRAIN_HALF_TIMBER) {
            e->terrain[e->crew] = TERRAIN_DIRT;
        }
    } else if (act == ACT_IGNITE) {
        unsigned char ter = e->terrain[e->crew];
        if ((ter == TERRAIN_GRASS || ter == TERRAIN_HALF_TIMBER || ter == TERRAIN_TIMBER) &&
            e->burn[e->crew] == 0 && e->fuse[e->crew] == 0) {
            e->fuse[e->crew] = 2;
        }
    } else if (act == ACT_DOUSE && e->water > 0) {
        e->water--;
        // Spot-fire scalpel: snuffs low-intensity fire (burn <= 2) on current + 4-adjacent cells;
        // cannot extinguish roaring timber crown fire (burn >= 3).
        const int ox[5] = {0, 0, 1, 0, -1}, oy[5] = {0, -1, 0, 1, 0};
        for (int k = 0; k < 5; k++) {
            int nx = cx + ox[k], ny = cy + oy[k];
            if (nx < 0 || ny < 0 || nx >= GRID_N || ny >= GRID_N) continue;
            int nb = ny * GRID_N + nx;
            e->fuse[nb] = 0;
            if (e->burn[nb] > 0 && e->burn[nb] <= 2) {
                e->burn[nb] = 0;
                e->terrain[nb] = TERRAIN_ASH;
            }
        }
    }

    // Auto-refill backpack tank when adjacent to water.
    for (int d = 0; d < 4; d++) {
        int nx = cx + DIR_X[d], ny = cy + DIR_Y[d];
        if (nx >= 0 && ny >= 0 && nx < GRID_N && ny < GRID_N && e->terrain[ny * GRID_N + nx] == TERRAIN_WATER) {
            e->water = e->max_water;
            break;
        }
    }

    rew += advance_fire(e);

    if (e->burn[e->crew] > 0) {
        e->hp--;
        rew -= e->hp_penalty;
    }

    // If the crew is entrapped (hp == 0), fast-forward fire unchecked until burnout or horizon.
    if (e->hp <= 0) {
        e->died = 1;
        int active = 1;
        while (active > 0 && e->t < e->horizon) {
            rew += advance_fire(e);
            surviving_value(e, NULL, &active);
        }
    }

    int towns_alive = 0, active = 0;
    float saved = surviving_value(e, &towns_alive, &active);
    if (e->died || active == 0 || e->t >= e->horizon) {
        rew += saved;
        e->ep_return += rew;
        float pct_saved = 100.0f * saved / e->initial_value;
        env_episode_end(&e->log, e->ep_return, e->t, pct_saved);
        *e->io.reward = rew;
        *e->io.done = 1;
        env_reset(e);
    } else {
        e->ep_return += rew;
        *e->io.reward = rew;
        observe(e);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* e, uint32_t seed) {
    e->noise = seed;
    e->rng = seed ? seed : 1;
}
void env_free(Env* e) { (void)e; }

// The Env is plain data (a copy is a valid independent env); a copy given a new
// key continues from the same state under fresh, independent weather.
#define ENV_NOISE 1
static void env_set_noise(Env* e, uint32_t key) { e->noise = key; }

#define ENV_DIAG 1
#define ENV_DIAG_N 5
static const char* env_diag_names[ENV_DIAG_N] = {"t", "hp", "water", "towns_lost", "wind"};
static int env_diag_death(const Env* e) { return e->died; }
static void env_diag(const Env* e, float* f) {
    f[0] = (float)e->t;
    f[1] = (float)e->hp;
    f[2] = (float)e->water;
    f[3] = (float)e->towns_lost;
    f[4] = (float)e->wind;
}

#ifdef ROE_RAYLIB
#define ENV_RENDER 1
#define ENV_RENDER_FPS 12

static void env_render_init(void) {
    rl::SetTraceLogLevel(rl::LOG_WARNING);
    rl::InitWindow(920, 640, "Backburn — Tactical Wildfire Suppression");
}

static void env_render_close(void) { rl::CloseWindow(); }

static int env_human_action(const Env* e) {
    (void)e;
    using namespace rl;
    if (IsKeyPressed(KEY_W) || IsKeyPressed(KEY_UP)) return ACT_N;
    if (IsKeyPressed(KEY_D) || IsKeyPressed(KEY_RIGHT)) return ACT_E;
    if (IsKeyPressed(KEY_S) || IsKeyPressed(KEY_DOWN)) return ACT_S;
    if (IsKeyPressed(KEY_A) || IsKeyPressed(KEY_LEFT)) return ACT_W;
    if (IsKeyPressed(KEY_SPACE)) return ACT_WAIT;
    if (IsKeyPressed(KEY_J) || IsKeyPressed(KEY_Q)) return ACT_DIG;
    if (IsKeyPressed(KEY_K) || IsKeyPressed(KEY_F)) return ACT_IGNITE;
    if (IsKeyPressed(KEY_L) || IsKeyPressed(KEY_E)) return ACT_DOUSE;
    return -1;
}

static void env_render(const Env* e, int last_action, float last_reward, int episode, const char* subtitle) {
    using namespace rl;
    static const char* ACT_NAMES[ENV_NUM_ACTIONS] = {
        "MOVE N", "MOVE E", "MOVE S", "MOVE W", "WAIT", "DIG", "IGNITE", "DOUSE"};
    static const char* WIND_NAMES[4] = {"NORTH", "EAST", "SOUTH", "WEST"};
    const int pad = 20, cell = 40;
    const int panel_x = pad * 2 + GRID_N * cell;

    BeginDrawing();
    ClearBackground(Color{17, 22, 25, 255});

    // Board background
    DrawRectangle(pad - 2, pad - 2, GRID_N * cell + 4, GRID_N * cell + 4, Color{42, 55, 63, 255});
    int wx = DIR_X[e->wind], wy = DIR_Y[e->wind];

    for (int c = 0; c < CELLS; c++) {
        int x = pad + (c % GRID_N) * cell;
        int y = pad + (c / GRID_N) * cell;
        unsigned char ter = e->terrain[c];
        Color bg = Color{77, 124, 63, 255};
        if (ter == TERRAIN_WATER) bg = Color{29, 78, 216, 255};
        else if (ter == TERRAIN_ROCK) bg = Color{92, 102, 114, 255};
        else if (ter == TERRAIN_DIRT) bg = Color{107, 79, 53, 255};
        else if (ter == TERRAIN_ASH) bg = Color{39, 43, 48, 255};
        else if (ter == TERRAIN_HALF_TIMBER) bg = Color{53, 94, 59, 255};
        else if (ter == TERRAIN_TIMBER) bg = Color{27, 67, 50, 255};
        else if (ter == TERRAIN_TOWN) bg = Color{58, 63, 71, 255};
        DrawRectangle(x + 1, y + 1, cell - 2, cell - 2, bg);
        if (ter == TERRAIN_ROCK) {
            DrawRectangleLines(x + 4, y + 4, cell - 8, cell - 8, Color{130, 142, 156, 255});
        }

        if (ter == TERRAIN_TIMBER) {
            DrawCircle(x + cell / 2, y + cell / 2, cell * 0.27f, Color{16, 42, 32, 255});
        } else if (ter == TERRAIN_HALF_TIMBER) {
            DrawCircle(x + cell / 2, y + cell / 2, cell * 0.16f, Color{90, 70, 52, 255});
        } else if (ter == TERRAIN_TOWN) {
            DrawRectangle(x + 9, y + 16, cell - 18, cell - 22, Color{245, 158, 11, 255});
            DrawTriangle(Vector2{(float)(x + cell / 2), (float)(y + 6)},
                         Vector2{(float)(x + 6), (float)(y + 18)},
                         Vector2{(float)(x + cell - 6), (float)(y + 18)},
                         Color{251, 191, 36, 255});
        }

        if (e->fuse[c] > 0) {
            DrawCircleLines(x + cell / 2, y + cell / 2, cell * 0.34f, Color{253, 224, 71, 255});
            DrawCircleLines(x + cell / 2, y + cell / 2, cell * 0.28f, Color{253, 224, 71, 255});
        }
        if (e->burn[c] > 0) {
            unsigned char alpha = (unsigned char)(115 + 26 * e->burn[c]);
            Color fire = e->burn[c] >= 3 ? Color{255, 90, 20, alpha} : Color{251, 146, 60, alpha};
            DrawRectangle(x + 2, y + 2, cell - 4, cell - 4, fire);
            if ((ter == TERRAIN_TIMBER || ter == TERRAIN_HALF_TIMBER) && e->burn[c] >= 3) {
                DrawCircle(x + cell / 2, y + cell / 2, 6.0f, Color{254, 240, 138, 255});
                DrawCircle(x + cell / 2 + wx * 12, y + cell / 2 + wy * 12, 2.5f, Color{254, 240, 138, 220});
            }
        }
    }

    // Crew marker
    int cx = pad + (e->crew % GRID_N) * cell + cell / 2;
    int cy = pad + (e->crew / GRID_N) * cell + cell / 2;
    DrawCircle(cx, cy, 12.0f, Color{56, 189, 248, 255});
    DrawCircleLines(cx, cy, 12.0f, WHITE);
    DrawCircleLines(cx, cy, 13.0f, WHITE);

    // Side HUD panel
    DrawRectangleRounded(Rectangle{(float)panel_x, (float)pad, 260.0f, (float)(GRID_N * cell)},
                         0.03f, 8, Color{25, 33, 38, 255});
    DrawRectangleRoundedLinesEx(Rectangle{(float)panel_x, (float)pad, 260.0f, (float)(GRID_N * cell)},
                                0.03f, 8, 1.0f, Color{42, 55, 63, 255});

    int tx = panel_x + 16, ty = pad + 16;
    DrawText("BACKBURN", tx, ty, 24, Color{245, 158, 11, 255});
    DrawText(subtitle, tx, ty + 28, 13, Color{142, 160, 171, 255});

    int towns_alive = 0, active = 0;
    float saved = surviving_value(e, &towns_alive, &active);
    float pct = 100.0f * saved / e->initial_value;

    DrawText(TextFormat("SAVED: %.1f%%", pct), tx, ty + 62, 22, Color{34, 197, 94, 255});
    DrawText(TextFormat("Towns: %d / %d", towns_alive, e->towns_init), tx, ty + 94, 16, Color{245, 158, 11, 255});
    DrawText(TextFormat("Tick:  %d / %d", e->t, e->horizon), tx, ty + 118, 16, Color{230, 238, 242, 255});
    DrawText(TextFormat("Episode: %d", episode), tx, ty + 142, 15, Color{142, 160, 171, 255});
    DrawText(TextFormat("Return:  %.2f", e->ep_return), tx, ty + 164, 15, Color{230, 238, 242, 255});
    DrawText(TextFormat("Last: %s (%+.2f)",
                        (last_action >= 0 && last_action < ENV_NUM_ACTIONS) ? ACT_NAMES[last_action] : "-",
                        last_reward),
             tx, ty + 188, 14, Color{56, 189, 248, 255});

    // Crew HP & Water pips
    DrawText("CREW HP", tx, ty + 224, 13, Color{142, 160, 171, 255});
    for (int i = 0; i < e->max_hp; i++) {
        DrawRectangle(tx + i * 32, ty + 242, 26, 12,
                      i < e->hp ? Color{239, 68, 68, 255} : Color{45, 55, 65, 255});
    }
    DrawText("WATER TANK", tx, ty + 266, 13, Color{142, 160, 171, 255});
    for (int i = 0; i < e->max_water; i++) {
        DrawRectangle(tx + i * 32, ty + 284, 26, 12,
                      i < e->water ? Color{56, 189, 248, 255} : Color{45, 55, 65, 255});
    }

    // Wind compass & forecast
    DrawText("WIND & FORECAST", tx, ty + 318, 13, Color{142, 160, 171, 255});
    DrawText(TextFormat("Now:  %s", WIND_NAMES[e->wind]), tx, ty + 338, 18, WHITE);
    DrawText(TextFormat("Next: %s in %dt", WIND_NAMES[e->wind_next], e->shift_in),
             tx, ty + 362, 15, Color{245, 158, 11, 255});
    float frac = (float)e->shift_in / (float)e->shift_max;
    DrawRectangle(tx, ty + 384, 224, 8, Color{38, 50, 58, 255});
    DrawRectangle(tx, ty + 384, (int)(224 * fminf(1.0f, frac)), 8, Color{245, 158, 11, 255});

    // Compass rose arrow
    Vector2 cc = {(float)(tx + 188), (float)(ty + 348)};
    DrawCircleLines((int)cc.x, (int)cc.y, 24, Color{65, 82, 94, 255});
    DrawLineEx(cc, Vector2{cc.x + wx * 19.0f, cc.y + wy * 19.0f}, 3.5f, Color{56, 189, 248, 255});
    DrawCircle((int)(cc.x + wx * 19.0f), (int)(cc.y + wy * 19.0f), 4.0f, WHITE);

    // Legend & controls
    int ly = ty + 416;
    DrawText("Timber (2d) = spots embers", tx, ly, 12, Color{142, 160, 171, 255});
    DrawText("Grass (1d)  = safe backburn", tx, ly + 17, 12, Color{142, 160, 171, 255});
    DrawText("Ash/Dirt    = safety zone", tx, ly + 34, 12, Color{142, 160, 171, 255});
    DrawText("Water       = refill + break", tx, ly + 51, 12, Color{142, 160, 171, 255});

    DrawLine(tx, ly + 78, tx + 224, ly + 78, Color{42, 55, 63, 255});
    DrawText("Eval: Space pause, . step", tx, ly + 88, 12, Color{142, 160, 171, 255});
    DrawText("      [ / ] speed, R reset", tx, ly + 105, 12, Color{142, 160, 171, 255});
    DrawText("Play: WASD, J dig, K burn", tx, ly + 124, 12, Color{142, 160, 171, 255});
    DrawText("      L douse, Space wait", tx, ly + 141, 12, Color{142, 160, 171, 255});

    EndDrawing();
}
#endif
