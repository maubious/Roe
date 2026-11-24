// Ported from PufferLib (MIT, (c) PufferAI).
#pragma once

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "env.h"

#define BX_SIZE 10
#define BX_CELLS (BX_SIZE * BX_SIZE)
#define BX_PLANES 4
#define BX_OBS_BYTES (BX_PLANES * BX_CELLS)
#define BX_META_BYTES 5
#define BX_PUZZLE_BYTES (BX_OBS_BYTES + BX_META_BYTES)

#define ENV_OBS_SIZE (BX_OBS_BYTES + 1)  // 401: grid, remaining time
#define ENV_NUM_ACTIONS 5

#define BX_NOOP 0
#define BX_DOWN 1
#define BX_UP 2
#define BX_LEFT 3
#define BX_RIGHT 4

#define BX_AGENT 0
#define BX_WALLS 1
#define BX_BOXES 2
#define BX_TARGET 3

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    int max_steps;
    float int_r_coeff;
    int tick;
    int agent_x, agent_y;
    int n_boxes, n_targets, on_target;
    int win;        // puzzles solved this episode
    int seq_pos;    // env.map_sequence: index of the current puzzle
    int prev_ticks; // steps spent on the episode's earlier puzzles
    int initialized;
    float episode_return;
    uint8_t grid[BX_OBS_BYTES];
    unsigned int rng;
} Env;

// Puzzle file: mapped once per process, read-only, shared by all envs.
static const uint8_t* bx_maps = NULL;
static size_t bx_count = 0;
// env.map_sequence: the puzzles an episode plays in order (NULL: one random puzzle).
static size_t* bx_seq = NULL;
static size_t bx_seq_n = 0;

static const char* bx_difficulty_name(int id) {
    static const char* names[] = {"basic", "easy", "medium", "hard", "unfiltered"};
    return id >= 0 && id < 5 ? names[id] : NULL;
}

static void bx_load_maps(const Config* cfg) {
    if (bx_maps) return;
    char path[512];
    const char* p = cfg_str(cfg, "env.map_bin");
    if (strcmp(p, "auto") == 0) {
        const char* name = bx_difficulty_name(cfg_int(cfg, "env.difficulty"));
        if (!name) {
            fprintf(stderr, "boxoban: invalid env.difficulty %d\n", cfg_int(cfg, "env.difficulty"));
            exit(1);
        }
        snprintf(path, sizeof(path), "resources/boxoban/boxoban_maps_%s.bin", name);
    } else {
        snprintf(path, sizeof(path), "%s", p);
    }
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        fprintf(stderr, "boxoban: cannot open puzzle file %s\n", path);
        exit(1);
    }
    if (st.st_size == 0 || st.st_size % BX_PUZZLE_BYTES != 0) {
        fprintf(stderr, "boxoban: %s has %lld bytes, not a multiple of %d\n", path,
                (long long)st.st_size, BX_PUZZLE_BYTES);
        exit(1);
    }
    void* m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        fprintf(stderr, "boxoban: mmap of %s failed\n", path);
        exit(1);
    }
    bx_maps = (const uint8_t*)m;
    bx_count = (size_t)st.st_size / BX_PUZZLE_BYTES;
    const char* seq = cfg_str(cfg, "env.map_sequence");
    if (strcmp(seq, "none") == 0) return;
    for (const char* s = seq; *s;) {
        char* end;
        unsigned long long i = strtoull(s, &end, 10);
        if (end == s || i >= bx_count) {
            fprintf(stderr, "boxoban: bad env.map_sequence entry at '%s' (%zu puzzles in %s)\n", s, bx_count, path);
            exit(1);
        }
        bx_seq = (size_t*)realloc(bx_seq, sizeof(size_t) * (bx_seq_n + 1));
        bx_seq[bx_seq_n++] = (size_t)i;
        s = *end == ',' ? end + 1 : end;
    }
}

static inline uint8_t bx_get(const Env* env, int entity, int x, int y) {
    return env->grid[entity * BX_CELLS + y * BX_SIZE + x];
}

static inline void bx_set(Env* env, int entity, int x, int y, uint8_t v) {
    env->grid[entity * BX_CELLS + y * BX_SIZE + x] = v;
}

static void bx_observe(Env* env) {
    for (int i = 0; i < BX_OBS_BYTES; i++) env->io.obs[i] = (float)env->grid[i];
    int left = env->max_steps - env->tick;
    left = left < 0 ? 0 : left > env->max_steps ? env->max_steps : left;
    env->io.obs[BX_OBS_BYTES] = (float)left / (float)env->max_steps;
}

static inline int bx_clear(const Env* env, int x, int y) {
    if (x < 0 || y < 0 || x >= BX_SIZE || y >= BX_SIZE) return 0;
    return bx_get(env, BX_WALLS, x, y) == 0 && bx_get(env, BX_BOXES, x, y) == 0;
}

static inline void bx_move(Env* env, int entity, int x, int y, int dx, int dy) {
    bx_set(env, entity, x, y, 0);
    bx_set(env, entity, x + dx, y + dy, 1);
}

// Returns the change in boxes on targets: +1 pushed onto, -1 pushed off.
static int bx_take_action(Env* env, int action) {
    int dx = 0, dy = 0, target_delta = 0;
    if (action == BX_NOOP) return 0;
    if (action == BX_DOWN) dy = 1;
    else if (action == BX_UP) dy = -1;
    else if (action == BX_LEFT) dx = -1;
    else if (action == BX_RIGHT) dx = 1;
    if (bx_clear(env, env->agent_x + dx, env->agent_y + dy)) {
        bx_move(env, BX_AGENT, env->agent_x, env->agent_y, dx, dy);
        env->agent_y += dy;
        env->agent_x += dx;
        return 0;
    }
    int box_x = env->agent_x + dx, box_y = env->agent_y + dy;
    int dest_x = box_x + dx, dest_y = box_y + dy;
    if (bx_clear(env, dest_x, dest_y) && bx_get(env, BX_BOXES, box_x, box_y) == 1) {
        if (bx_get(env, BX_TARGET, box_x, box_y) == 1) {
            env->on_target -= 1;
            target_delta -= 1;
        }
        bx_move(env, BX_BOXES, box_x, box_y, dx, dy);
        bx_move(env, BX_AGENT, env->agent_x, env->agent_y, dx, dy);
        env->agent_y += dy;
        env->agent_x += dx;
        if (bx_get(env, BX_TARGET, dest_x, dest_y) == 1) {
            env->on_target += 1;
            target_delta += 1;
        }
    }
    return target_delta;
}

// Loads puzzle i into the grid with a fresh clock (does not write io.obs).
static void bx_load_puzzle(Env* env, size_t i) {
    const uint8_t* puzzle = bx_maps + i * BX_PUZZLE_BYTES;
    memcpy(env->grid, puzzle, BX_OBS_BYTES);
    const uint8_t* meta = puzzle + BX_OBS_BYTES;
    env->agent_x = meta[0];
    env->agent_y = meta[1];
    env->n_boxes = meta[2];
    env->n_targets = meta[3];
    env->on_target = meta[4];
    env->tick = 0;
}

// Episode start: a random puzzle, or the sequence's first.
static void bx_new_puzzle(Env* env) {
    env->seq_pos = 0;
    bx_load_puzzle(env, bx_seq_n ? bx_seq[0] : (size_t)(rand_r(&env->rng) % bx_count));
    env->win = 0;
    env->prev_ticks = 0;
    env->episode_return = 0.0f;
    if (!env->initialized) {  // desynchronize episode clocks
        env->tick = rand_r(&env->rng) % env->max_steps;
        env->initialized = 1;
    }
}

void env_init(Env* env, const Config* cfg, uint32_t seed) {
    bx_load_maps(cfg);
    env->max_steps = cfg_int(cfg, "env.max_steps");
    env->int_r_coeff = (float)cfg_num(cfg, "env.int_r_coeff");
    env->rng = seed ? seed : 1;
    env->initialized = 0;
}

void env_reset(Env* env) {
    bx_new_puzzle(env);
    bx_observe(env);
}

void env_step(Env* env) {
    *env->io.done = 0;
    *env->io.trunc = 0;
    env->tick += 1;
    float r = (float)bx_take_action(env, *env->io.action) * env->int_r_coeff;
    int solved = env->on_target == env->n_targets;
    int timeout = !solved && env->tick >= env->max_steps;
    if (solved) {
        r += 1.0f;
        env->win += 1;
    }
    *env->io.reward = r;
    env->episode_return += r;
    if (solved && env->seq_pos + 1 < (int)bx_seq_n) {  // next puzzle, same episode
        env->prev_ticks += env->tick;
        env->seq_pos += 1;
        bx_load_puzzle(env, bx_seq[env->seq_pos]);
        bx_observe(env);
    } else if (solved || timeout) {
        env_episode_end(&env->log, env->episode_return, env->prev_ticks + env->tick, env->win);
        *env->io.done = 1;
        env_reset(env);
    } else {
        bx_observe(env);
    }
}

#define ENV_STOCHASTIC 0
void env_reseed(Env* env, uint32_t seed) { env->rng = seed ? seed : 1; }
void env_free(Env* env) { (void)env; }


