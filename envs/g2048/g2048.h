// Ported from PufferLib (MIT, (c) PufferAI).
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define G2_SIZE 4
#define ENV_OBS_SIZE (G2_SIZE * G2_SIZE)  // 16
#define ENV_NUM_ACTIONS 4

#define G2_EMPTY 0
#define G2_UP 1
#define G2_DOWN 2
#define G2_LEFT 3
#define G2_RIGHT 4
#define G2_BASE_MAX_TICKS 1000

#define G2_MERGE_BASE_REWARD 0.05f
#define G2_MERGE_REWARD_SCALE 0.03f
#define G2_INVALID_MOVE_PENALTY -0.05f
#define G2_GAME_OVER_PENALTY -1.0f

// (rank - 6)^1.5 for merges into 128+ (index = rank - 6)
static const float g2_pow15[12] = {
    0.0f, 1.0f, 2.83f, 5.20f, 8.0f, 11.18f, 14.70f, 18.52f, 22.63f, 27.0f, 31.62f, 36.48f,
};

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    float scaffolding_ratio;
    bool is_scaffolding_episode;
    int score;
    int tick;
    unsigned char grid[G2_SIZE][G2_SIZE];
    unsigned char lifetime_max_tile;  // best logged episode of this env (curriculum, move cap)
    unsigned char max_tile;           // episode max tile
    float episode_reward;
    int moves_made;
    int max_episode_ticks;
    int empty_count;
    bool game_over_cached;
    bool grid_changed;
    unsigned int rng;
} Env;

static inline int g2_max(int a, int b) { return a > b ? a : b; }

static void g2_observe(Env* g) {
    const unsigned char* cells = &g->grid[0][0];
    for (int i = 0; i < G2_SIZE * G2_SIZE; i++) g->io.obs[i] = (float)cells[i];
}

static void g2_log(Env* g) {
    if (g->is_scaffolding_episode) return;  // curriculum episodes would distort the stats
    if (g->max_tile > g->lifetime_max_tile) g->lifetime_max_tile = g->max_tile;
    env_episode_end(&g->log, g->episode_reward, g->tick, (double)(1 << g->max_tile));
}

static inline unsigned char g2_new_tile(Env* g) {
    return (rand_r(&g->rng) % 10 == 0) ? 2 : 1;  // 10 % a 4, else a 2
}

static inline void g2_place(Env* g, unsigned char tile) {
    if (g->empty_count == 0) return;
    int target = rand_r(&g->rng) % g->empty_count;
    int pos = 0;
    for (int i = 0; i < G2_SIZE; i++)
        for (int j = 0; j < G2_SIZE; j++)
            if (g->grid[i][j] == G2_EMPTY) {
                if (pos == target) {
                    g->grid[i][j] = tile;
                    g->empty_count--;
                    return;
                }
                pos++;
            }
}

static void g2_scaffold(Env* g) {
    if (g->lifetime_max_tile < 14) {
        // one high tile from 4096 (rank 12) to 65536, at least the env's best
        int curriculum = rand_r(&g->rng) % 5;
        g2_place(g, (unsigned char)g2_max(12 + curriculum, g->lifetime_max_tile));
    } else {
        // base 16384 until 65536 is reached, then 32768; one or two tiles
        unsigned char base = (g->lifetime_max_tile >= 16) ? 15 : 14;
        int curriculum = rand_r(&g->rng) % 4;
        if (curriculum == 0) {
            g2_place(g, base);
        } else if (curriculum == 1) {
            g2_place(g, base + 1);
        } else if (curriculum == 2) {
            g2_place(g, base);
            g2_place(g, base - 1);
        } else {
            g2_place(g, base + 1);
            g2_place(g, base);
        }
    }
}

// Slides one row towards index 0 and merges equal neighbours once.
static inline bool g2_slide_merge(unsigned char* row, float* reward, float* score_increase) {
    bool moved = false;
    int write_pos = 0;
    for (int read_pos = 0; read_pos < G2_SIZE; read_pos++) {
        if (row[read_pos] != G2_EMPTY) {
            if (write_pos != read_pos) {
                row[write_pos] = row[read_pos];
                row[read_pos] = G2_EMPTY;
                moved = true;
            }
            write_pos++;
        }
    }
    for (int i = 0; i < G2_SIZE - 1; i++) {
        if (row[i] != G2_EMPTY && row[i] == row[i + 1]) {
            row[i]++;
            if (row[i] <= 6) *reward += G2_MERGE_BASE_REWARD;
            else *reward += G2_MERGE_BASE_REWARD + g2_pow15[row[i] - 6] * G2_MERGE_REWARD_SCALE;
            *score_increase += (float)(1 << (int)row[i]);
            for (int j = i + 1; j < G2_SIZE - 1; j++) row[j] = row[j + 1];
            row[G2_SIZE - 1] = G2_EMPTY;
            moved = true;
        }
    }
    return moved;
}

static bool g2_move(Env* g, int direction, float* reward, float* score_increase) {
    bool moved = false;
    unsigned char temp[G2_SIZE];
    if (direction == G2_UP || direction == G2_DOWN) {
        for (int col = 0; col < G2_SIZE; col++) {
            for (int i = 0; i < G2_SIZE; i++) temp[i] = g->grid[direction == G2_UP ? i : G2_SIZE - 1 - i][col];
            if (g2_slide_merge(temp, reward, score_increase)) {
                moved = true;
                for (int i = 0; i < G2_SIZE; i++) g->grid[direction == G2_UP ? i : G2_SIZE - 1 - i][col] = temp[i];
            }
        }
    } else {
        for (int row = 0; row < G2_SIZE; row++) {
            for (int i = 0; i < G2_SIZE; i++) temp[i] = g->grid[row][direction == G2_LEFT ? i : G2_SIZE - 1 - i];
            if (g2_slide_merge(temp, reward, score_increase)) {
                moved = true;
                for (int i = 0; i < G2_SIZE; i++) g->grid[row][direction == G2_LEFT ? i : G2_SIZE - 1 - i] = temp[i];
            }
        }
    }
    if (moved) {
        g->grid_changed = true;
        g->game_over_cached = false;
    }
    return moved;
}

static bool g2_game_over(Env* g) {
    if (!g->grid_changed) return g->game_over_cached;
    g->grid_changed = false;
    g->game_over_cached = false;
    if (g->empty_count > 0) return false;
    for (int i = 0; i < G2_SIZE; i++)
        for (int j = 0; j < G2_SIZE; j++) {
            unsigned char c = g->grid[i][j];
            if (i < G2_SIZE - 1 && c == g->grid[i + 1][j]) return false;
            if (j < G2_SIZE - 1 && c == g->grid[i][j + 1]) return false;
        }
    g->game_over_cached = true;
    return true;
}

static void g2_update_stats(Env* g) {
    int empty = 0;
    unsigned char mx = 0;
    for (int i = 0; i < G2_SIZE; i++)
        for (int j = 0; j < G2_SIZE; j++) {
            unsigned char v = g->grid[i][j];
            if (v == G2_EMPTY) empty++;
            if (v > mx) mx = v;
        }
    g->empty_count = empty;
    g->max_tile = mx;
}


void env_init(Env* g, const Config* cfg, uint32_t seed) {
    g->scaffolding_ratio = (float)cfg_num(cfg, "env.scaffolding_ratio");
    g->rng = seed ? seed : 1;
    g->lifetime_max_tile = 0;
    memset(g->grid, G2_EMPTY, sizeof(g->grid));
}

void env_reset(Env* g) {
    memset(g->grid, G2_EMPTY, sizeof(g->grid));
    g->score = 0;
    g->tick = 0;
    g->episode_reward = 0.0f;
    g->empty_count = G2_SIZE * G2_SIZE;
    g->game_over_cached = false;
    g->grid_changed = true;
    g->moves_made = 0;
    g->max_episode_ticks = G2_BASE_MAX_TICKS;
    g->max_tile = 0;
    g->is_scaffolding_episode = (rand_r(&g->rng) / (float)RAND_MAX) < g->scaffolding_ratio;
    if (g->is_scaffolding_episode) {
        g2_scaffold(g);
    } else {
        for (int i = 0; i < 2; i++) g2_place(g, g2_new_tile(g));
    }
    g2_observe(g);
}

void env_step(Env* g) {
    *g->io.done = 0;
    *g->io.trunc = 0;
    float reward = 0.0f, score_add = 0.0f;
    bool did_move = g2_move(g, *g->io.action + 1, &reward, &score_add);
    g->tick++;
    if (did_move) {
        g->moves_made++;
        g2_update_stats(g);  // empty count after merges, before spawn
        g2_place(g, g2_new_tile(g));
        g->score += score_add;
        int tick_multiplier = g2_max(1, g->lifetime_max_tile - 8);
        g->max_episode_ticks = g2_max(G2_BASE_MAX_TICKS * tick_multiplier, g->score / 4);
    } else {
        reward = G2_INVALID_MOVE_PENALTY;
    }
    bool game_over = g2_game_over(g);
    bool cap = !game_over && g->tick >= g->max_episode_ticks;
    if (game_over) reward += G2_GAME_OVER_PENALTY;
    *g->io.reward = reward;
    g->episode_reward += reward;
    if (game_over || cap) {
        g2_log(g);
        *g->io.done = game_over;
        *g->io.trunc = cap;
        env_reset(g);
    } else {
        g2_observe(g);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* g, uint32_t seed) { g->rng = seed ? seed : 1; }
void env_free(Env* g) { (void)g; }
