// Ported from PufferLib (MIT, (c) PufferAI).
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define MZ_VISION 5
#define MZ_WINDOW (2 * MZ_VISION + 1)
#define MZ_MAX 47
#define ENV_OBS_SIZE (MZ_WINDOW * MZ_WINDOW)  // 121
#define ENV_NUM_ACTIONS 5

#define MZ_PASS 0
#define MZ_FORWARD 1
#define MZ_LEFT 2
#define MZ_RIGHT 3
#define MZ_BACK 4

#define MZ_EAST 0
#define MZ_NORTH 1
#define MZ_WEST 2
#define MZ_SOUTH 3
#define MZ_EMPTY 0
#define MZ_WALL 1
#define MZ_GOAL 3
#define MZ_AGENT 6

typedef struct MzState {
    int width, height;
    int spawn_x, spawn_y;
    int x, y;
    int direction;
    unsigned char maze[MZ_MAX * MZ_MAX];
} MzState;

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    MzState state;
    int tick;
    int randomize_initial_tick;
    float reward;
    unsigned int rng;
} Env;

static MzState* mz_levels = NULL;  // shared by every env, generated once
static int mz_num_levels = 0;

static inline int mz_offset(int y, int x) { return y * MZ_MAX + x; }

static inline bool mz_in_bounds(const MzState* s, int y, int x) {
    return y >= 0 && y <= s->height && x >= 0 && x <= s->width;
}

static void mz_observe(Env* e) {
    float* o = e->io.obs;
    const MzState* s = &e->state;
    for (int i = 0; i < ENV_OBS_SIZE; i++) o[i] = 0.0f;
    int r0 = s->y - MZ_VISION < 0 ? 0 : s->y - MZ_VISION;
    int c0 = s->x - MZ_VISION < 0 ? 0 : s->x - MZ_VISION;
    int r1 = s->y + MZ_VISION >= MZ_MAX ? MZ_MAX - 1 : s->y + MZ_VISION;
    int c1 = s->x + MZ_VISION >= MZ_MAX ? MZ_MAX - 1 : s->x + MZ_VISION;
    for (int r = r0; r <= r1; r++)
        for (int c = c0; c <= c1; c++)
            o[(r - s->y + MZ_VISION) * MZ_WINDOW + c - s->x + MZ_VISION] = s->maze[mz_offset(r, c)];
}

static void mz_generate(unsigned char* maze, int width, int height, float difficulty, int seed) {
    unsigned int rng = seed;
    const int dx[4] = {-1, 0, 1, 0}, dy[4] = {0, 1, 0, -1};
    int dirs[4] = {0, 1, 2, 3};
    static int cells[2 * MZ_MAX * MZ_MAX];
    static bool visited[MZ_MAX * MZ_MAX];
    int num_cells = 1;
    memset(visited, false, sizeof(bool) * width * height);
    // rows 0..height-1 are walls across the whole row stride (the rest stays 0)
    memset(maze, MZ_WALL, MZ_MAX * height);
    for (int r = 0; r < height; r++)
        for (int c = 0; c < width; c++)
            if (r % 2 == 1 && c % 2 == 1) maze[r * MZ_MAX + c] = MZ_EMPTY;
    int x_init = rand_r(&rng) % (width - 1);
    int y_init = rand_r(&rng) % (height - 1);
    if (x_init % 2 == 0) x_init++;
    if (y_init % 2 == 0) y_init++;
    visited[y_init * height + x_init] = true;
    cells[0] = x_init;
    cells[1] = y_init;
    while (num_cells > 0) {
        if (rand_r(&rng) % 1000 > 1000 * difficulty) {  // branch: move a random cell to the top
            int i = rand_r(&rng) % num_cells;
            int tx = cells[2 * num_cells - 2], ty = cells[2 * num_cells - 1];
            cells[2 * num_cells - 2] = cells[2 * i];
            cells[2 * num_cells - 1] = cells[2 * i + 1];
            cells[2 * i] = tx;
            cells[2 * i + 1] = ty;
        }
        int x = cells[2 * num_cells - 2], y = cells[2 * num_cells - 1];
        for (int i = 0; i < 4; i++) {  // in-place direction shuffle
            int ii = i + rand_r(&rng) % (4 - i);
            int t = dirs[i];
            dirs[i] = dirs[ii], dirs[ii] = t;
        }
        bool made_path = false;
        for (int k = 0; k < 4; k++) {
            int dir = dirs[k];
            int nx = x + 2 * dx[dir], ny = y + 2 * dy[dir];
            if (nx <= 0 || nx >= width - 1 || ny <= 0 || ny >= height - 1) continue;
            if (visited[ny * width + nx]) continue;
            visited[ny * width + nx] = true;
            cells[2 * num_cells] = nx;
            cells[2 * num_cells + 1] = ny;
            maze[(y + dy[dir]) * MZ_MAX + x + dx[dir]] = MZ_EMPTY;
            num_cells++;
            made_path = true;
            break;
        }
        if (!made_path) num_cells--;
    }
}

static void mz_create_level(MzState* s, float difficulty, int seed) {
    mz_generate(s->maze, s->width, s->height, difficulty, seed);
    for (int r = 0; r < s->height; r++) {
        s->maze[mz_offset(r, 0)] = MZ_WALL;
        s->maze[mz_offset(r, s->width - 1)] = MZ_WALL;
    }
    for (int c = 0; c < s->width; c++) {
        s->maze[mz_offset(0, c)] = MZ_WALL;
        s->maze[mz_offset(s->height - 1, c)] = MZ_WALL;
    }
    s->spawn_y = s->y = 1;
    s->spawn_x = s->x = 1;
    s->maze[mz_offset(1, 1)] = MZ_AGENT;
    s->direction = MZ_EAST;
    s->maze[mz_offset(s->height - 2, s->width - 2)] = MZ_GOAL;
}

static void mz_make_levels(const Config* cfg) {
    if (mz_levels) return;
    int num_maps = (int)cfg_num(cfg, "env.num_maps");
    int map_size = (int)cfg_num(cfg, "env.map_size");
    if (num_maps < 1 || map_size > MZ_MAX || (map_size != -1 && map_size < 5)) {
        fprintf(stderr, "maze: env.num_maps >= 1 and env.map_size in [5, %d] (or -1)\n", MZ_MAX);
        exit(1);
    }
    mz_levels = (MzState*)calloc(num_maps, sizeof(MzState));
    mz_num_levels = num_maps;
    unsigned int map_rng = 42;
    for (int i = 0; i < num_maps; i++) {
        int sz = map_size == -1 ? 5 + rand_r(&map_rng) % (MZ_MAX - 5) : map_size;
        if (sz % 2 == 0) sz -= 1;
        mz_levels[i].width = mz_levels[i].height = sz;
        float difficulty = (float)rand_r(&map_rng) / (float)RAND_MAX;
        mz_create_level(&mz_levels[i], difficulty, i);
    }
}



void env_init(Env* e, const Config* cfg, uint32_t seed) {
    mz_make_levels(cfg);
    e->rng = seed ? seed : 1;
    e->randomize_initial_tick = 1;
}

void env_reset(Env* e) {
    e->tick = 0;
    e->state = mz_levels[rand_r(&e->rng) % mz_num_levels];
    if (e->randomize_initial_tick) {
        int timeout = 2 * e->state.width * e->state.height;
        if (timeout > 0) {
            unsigned int tick_rng = e->rng;
            e->tick = rand_r(&tick_rng) % timeout;
        }
        e->randomize_initial_tick = 0;
    }
    mz_observe(e);
}

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->reward = 0.0f;
    MzState* s = &e->state;
    e->tick++;
    int a = *e->io.action, move = 1;
    if (a == MZ_PASS) move = 0;
    else if (a == MZ_LEFT) s->direction = (s->direction + 1) % 4;
    else if (a == MZ_RIGHT) s->direction = (s->direction + 3) % 4;
    else if (a == MZ_BACK) s->direction = (s->direction + 2) % 4;
    int dx = s->x, dy = s->y;
    if (s->direction == MZ_EAST) dx++;
    else if (s->direction == MZ_NORTH) dy--;
    else if (s->direction == MZ_WEST) dx--;
    else dy++;
    bool terminal = false;
    if (move && mz_in_bounds(s, dy, dx)) {
        int dest = s->maze[mz_offset(dy, dx)];
        if (dest != MZ_WALL) {
            if (dest == MZ_GOAL) e->reward = 1.0f, terminal = true;
            s->maze[mz_offset(s->y, s->x)] = MZ_EMPTY;
            s->maze[mz_offset(dy, dx)] = MZ_AGENT;
            s->y = dy, s->x = dx;
        }
    }
    *e->io.reward = e->reward;
    bool timeout = e->tick >= 2 * s->width * s->height;
    if (terminal || timeout) {
        if (terminal) env_episode_end(&e->log, e->reward, e->tick, e->reward);
        if (timeout) env_episode_end(&e->log, e->reward, e->tick, e->reward);
        *e->io.done = terminal;
        *e->io.trunc = !terminal;
        env_reset(e);
        e->state = mz_levels[rand_r(&e->rng) % mz_num_levels];
        mz_observe(e);
        return;
    }
    mz_observe(e);
}

#define ENV_STOCHASTIC 0
void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1; }
void env_free(Env* e) { (void)e; }
