// Ported from PufferLib (MIT, (c) PufferAI).
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define TT_ROWS 20
#define TT_COLS 10
#define TT_PIECES 7
#define TT_ROTS 4
#define TT_SIZE 4
#define TT_DECK (2 * TT_PIECES)  // two 7-bags
#define TT_PREVIEW 2
#define TT_FLOAT_OBS 6
#define ENV_OBS_SIZE (TT_ROWS * TT_COLS + TT_FLOAT_OBS + TT_PIECES * (TT_PREVIEW + 2))  // 234
#define ENV_NUM_ACTIONS 7

#define TT_NO_OP 0
#define TT_LEFT 1
#define TT_RIGHT 2
#define TT_ROTATE 3
#define TT_SOFT_DROP 4
#define TT_HARD_DROP 5
#define TT_HOLD 6

#define TT_MAX_TICKS 10000
#define TT_INITIAL_TICKS_PER_FALL 6  // ticks before the piece falls one row by itself
#define TT_GARBAGE_KICKOFF_TICK 500
#define TT_INITIAL_TICKS_PER_GARBAGE 100
#define TT_LINES_PER_LEVEL 10

#define TT_SCORE_SOFT_DROP 1
#define TT_SCORE_HARD_DROP 2
#define TT_REWARD_HARD_DROP 0.02f
#define TT_REWARD_ROTATE 0.01f

static const int tt_score_combo[5] = {0, 100, 300, 500, 1000};
static const float tt_reward_combo[5] = {0.0f, 0.1f, 0.3f, 0.5f, 1.0f};

// [piece][rotation][row][col]: O, I, S, Z, T, L, J
static const unsigned char tt_shapes[TT_PIECES][TT_ROTS][TT_SIZE][TT_SIZE] = {
    {{{1,1,0,0}, {1,1,0,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,1,0,0}, {1,1,0,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,1,0,0}, {1,1,0,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,1,0,0}, {1,1,0,0}, {0,0,0,0}, {0,0,0,0}}},
    {{{1,0,0,0}, {1,0,0,0}, {1,0,0,0}, {1,0,0,0}},
     {{1,1,1,1}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,0,0,0}, {1,0,0,0}, {1,0,0,0}, {1,0,0,0}},
     {{1,1,1,1}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}}},
    {{{1,0,0,0}, {1,1,0,0}, {0,1,0,0}, {0,0,0,0}},
     {{0,1,1,0}, {1,1,0,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,0,0,0}, {1,1,0,0}, {0,1,0,0}, {0,0,0,0}},
     {{0,1,1,0}, {1,1,0,0}, {0,0,0,0}, {0,0,0,0}}},
    {{{0,1,0,0}, {1,1,0,0}, {1,0,0,0}, {0,0,0,0}},
     {{1,1,0,0}, {0,1,1,0}, {0,0,0,0}, {0,0,0,0}},
     {{0,1,0,0}, {1,1,0,0}, {1,0,0,0}, {0,0,0,0}},
     {{1,1,0,0}, {0,1,1,0}, {0,0,0,0}, {0,0,0,0}}},
    {{{0,1,0,0}, {1,1,0,0}, {0,1,0,0}, {0,0,0,0}},
     {{0,1,0,0}, {1,1,1,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,0,0,0}, {1,1,0,0}, {1,0,0,0}, {0,0,0,0}},
     {{1,1,1,0}, {0,1,0,0}, {0,0,0,0}, {0,0,0,0}}},
    {{{1,0,0,0}, {1,0,0,0}, {1,1,0,0}, {0,0,0,0}},
     {{1,1,1,0}, {1,0,0,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,1,0,0}, {0,1,0,0}, {0,1,0,0}, {0,0,0,0}},
     {{0,0,1,0}, {1,1,1,0}, {0,0,0,0}, {0,0,0,0}}},
    {{{0,1,0,0}, {0,1,0,0}, {1,1,0,0}, {0,0,0,0}},
     {{1,0,0,0}, {1,1,1,0}, {0,0,0,0}, {0,0,0,0}},
     {{1,1,0,0}, {1,0,0,0}, {1,0,0,0}, {0,0,0,0}},
     {{1,1,1,0}, {0,0,1,0}, {0,0,0,0}, {0,0,0,0}}},
};
// bounding box width / height of each piece and rotation
static const int tt_fill_col[TT_PIECES][TT_ROTS] = {
    {2, 2, 2, 2}, {1, 4, 1, 4}, {2, 3, 2, 3}, {2, 3, 2, 3}, {2, 3, 2, 3}, {2, 3, 2, 3}, {2, 3, 2, 3},
};
static const int tt_fill_row[TT_PIECES][TT_ROTS] = {
    {2, 2, 2, 2}, {4, 1, 4, 1}, {3, 2, 3, 2}, {3, 2, 3, 2}, {3, 2, 3, 2}, {3, 2, 3, 2}, {3, 2, 3, 2},
};

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    bool use_deck_obs;
    int n_init_garbage;

    int grid[TT_ROWS * TT_COLS];  // 0 empty, piece + 1 placed, < 0 garbage
    int tick, tick_fall, ticks_per_fall, tick_garbage, ticks_per_garbage;
    int score;
    int can_swap;
    int deck[TT_DECK];
    int hold;  // -1: empty
    int deck_pos;
    int cur, cur_row, cur_col, cur_rot;
    int lines_deleted;
    int game_level;
    float reward;          // this step's reward
    float episode_return;
    bool terminal;         // game over during this step
    unsigned int rng;
} Env;

static inline int tt_min(int a, int b) { return a < b ? a : b; }
static inline int tt_max(int a, int b) { return a > b ? a : b; }

static void tt_observe(Env* e) {
    float* o = e->io.obs;
    for (int i = 0; i < TT_ROWS * TT_COLS; i++) o[i] = e->grid[i] != 0;
    for (int r = 0; r < TT_SIZE; r++)
        for (int c = 0; c < TT_SIZE; c++)
            if (tt_shapes[e->cur][e->cur_rot][r][c]) o[(e->cur_row + r) * TT_COLS + c + e->cur_col] = 2;
    int off = TT_ROWS * TT_COLS;
    o[off] = e->tick / (float)TT_MAX_TICKS;
    o[off + 1] = e->tick_fall / (float)e->ticks_per_fall;
    o[off + 2] = e->cur_row / (float)TT_ROWS;
    o[off + 3] = e->cur_col / (float)TT_COLS;
    o[off + 4] = e->cur_rot;
    o[off + 5] = e->can_swap;
    off += TT_FLOAT_OBS;
    memset(o + off, 0, sizeof(float) * TT_PIECES * (TT_PREVIEW + 2));
    if (e->use_deck_obs) {
        for (int j = 0; j < TT_PREVIEW + 1; j++, off += TT_PIECES)
            o[off + e->deck[(e->deck_pos + j) % TT_DECK]] = 1;
        if (e->hold > -1) o[off + e->hold] = 1;
    }
}

static void tt_refill_bag(Env* e, int* bag) {  // hold can change the deck, so refill
    for (int i = 0; i < TT_PIECES; i++) bag[i] = i;
    for (int i = TT_PIECES - 1; i > 0; i--) {  // Fisher-Yates
        int j = rand_r(&e->rng) % (i + 1);
        int t = bag[i];
        bag[i] = bag[j], bag[j] = t;
    }
}

static void tt_init_deck(Env* e) {
    tt_refill_bag(e, e->deck);
    tt_refill_bag(e, e->deck + TT_PIECES);
    e->deck_pos = 0;
    e->cur = e->deck[0];
}

static void tt_spawn(Env* e) {
    e->deck_pos = (e->deck_pos + 1) % TT_DECK;
    e->cur = e->deck[e->deck_pos];
    e->cur_rot = 0;
    if (e->deck_pos == 0) tt_refill_bag(e, e->deck + TT_PIECES);  // now on bag 1: reshuffle bag 2
    else if (e->deck_pos == TT_PIECES) tt_refill_bag(e, e->deck);
    e->cur_col = TT_COLS / 2;
    e->cur_row = 0;
    e->tick_fall = 0;
}

// piece p at rotation rot overlaps a block when placed at (row, col)
static bool tt_blocked(const Env* e, int p, int rot, int row, int col) {
    for (int c = 0; c < tt_fill_col[p][rot]; c++)
        for (int r = 0; r < tt_fill_row[p][rot]; r++)
            if (e->grid[(r + row) * TT_COLS + c + col] != 0 && tt_shapes[p][rot][r][c]) return true;
    return false;
}

// game over check only: the next piece's rotation 0 at the spawn point
static bool tt_can_spawn(const Env* e) {
    return !tt_blocked(e, e->deck[(e->deck_pos + 1) % TT_DECK], 0, 0, TT_COLS / 2);
}

static bool tt_can_soft_drop(const Env* e) {
    if (e->cur_row == TT_ROWS - tt_fill_row[e->cur][e->cur_rot]) return false;
    return !tt_blocked(e, e->cur, e->cur_rot, e->cur_row + 1, e->cur_col);
}

static bool tt_can_left(const Env* e) {
    if (e->cur_col == 0) return false;
    return !tt_blocked(e, e->cur, e->cur_rot, e->cur_row, e->cur_col - 1);
}

static bool tt_can_right(const Env* e) {
    if (e->cur_col == TT_COLS - tt_fill_col[e->cur][e->cur_rot]) return false;
    return !tt_blocked(e, e->cur, e->cur_rot, e->cur_row, e->cur_col + 1);
}

static bool tt_can_hold(const Env* e) {
    if (e->can_swap == 0) return false;
    if (e->hold == -1) return true;
    return !tt_blocked(e, e->hold, e->cur_rot, e->cur_row, e->cur_col);
}

static bool tt_can_rotate(const Env* e) {
    int nr = (e->cur_rot + 1) % TT_ROTS;
    if (e->cur_col > TT_COLS - tt_fill_col[e->cur][nr]) return false;
    if (e->cur_row > TT_ROWS - tt_fill_row[e->cur][nr]) return false;
    return !tt_blocked(e, e->cur, nr, e->cur_row, e->cur_col);
}

static bool tt_full_row(const Env* e, int row) {
    for (int c = 0; c < TT_COLS; c++)
        if (e->grid[row * TT_COLS + c] == 0) return false;
    return true;
}

static void tt_clear_row(Env* e, int row) {
    for (int r = row; r > 0; r--)
        memcpy(&e->grid[r * TT_COLS], &e->grid[(r - 1) * TT_COLS], sizeof(int) * TT_COLS);
    memset(e->grid, 0, sizeof(int) * TT_COLS);
}

static void tt_add_garbage(Env* e, int lines, int holes) {
    for (int i = 0; i < lines * TT_COLS; i++)
        if (e->grid[i] != 0) {  // the stack would overflow the top: game over
            e->terminal = true;
            return;
        }
    memmove(e->grid, e->grid + lines * TT_COLS, sizeof(int) * (TT_ROWS - lines) * TT_COLS);
    for (int r = TT_ROWS - lines; r < TT_ROWS; r++) {
        for (int c = 0; c < TT_COLS; c++) e->grid[r * TT_COLS + c] = -(rand_r(&e->rng) % TT_PIECES + 1);
        int cols[TT_COLS];
        for (int i = 0; i < TT_COLS; i++) cols[i] = i;
        for (int i = TT_COLS - 1; i > 0; i--) {  // holes in distinct columns
            int j = rand_r(&e->rng) % (i + 1);
            int t = cols[i];
            cols[i] = cols[j], cols[j] = t;
        }
        for (int i = 0; i < holes; i++) e->grid[r * TT_COLS + cols[i]] = 0;
    }
    e->cur_row = tt_max(0, e->cur_row - lines);  // the falling piece moves up too
}

static void tt_place(Env* e) {
    int p = e->cur, rot = e->cur_rot;
    int row_to_check = e->cur_row + tt_fill_row[p][rot] - 1, lines = 0;
    e->can_swap = 1;
    for (int c = 0; c < tt_fill_col[p][rot]; c++)
        for (int r = 0; r < tt_fill_row[p][rot]; r++)
            if (tt_shapes[p][rot][r][c]) e->grid[(r + e->cur_row) * TT_COLS + c + e->cur_col] = p + 1;
    for (int r = 0; r < tt_fill_row[p][rot]; r++) {
        if (tt_full_row(e, row_to_check)) {
            tt_clear_row(e, row_to_check);
            lines++;
        } else {
            row_to_check--;
        }
    }
    if (lines > 0) {
        e->lines_deleted += lines;
        e->score += tt_score_combo[lines];
        e->reward += tt_reward_combo[lines];
        e->game_level = 1 + e->lines_deleted / TT_LINES_PER_LEVEL;
        e->ticks_per_fall = tt_max(3, TT_INITIAL_TICKS_PER_FALL - e->game_level / 4);
        e->ticks_per_garbage =
            tt_max(40, (int)(TT_INITIAL_TICKS_PER_GARBAGE - 7 * sqrt((double)e->game_level)));
    }
    if (tt_can_spawn(e)) tt_spawn(e);
    else e->terminal = true;
}



void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->use_deck_obs = cfg_num(cfg, "env.use_deck_obs") != 0;
    e->n_init_garbage = (int)cfg_num(cfg, "env.n_init_garbage");
    e->rng = seed ? seed : 1;
}

void env_reset(Env* e) {
    e->score = 0;
    e->hold = -1;
    e->tick = 0;
    e->game_level = 1;
    e->ticks_per_fall = TT_INITIAL_TICKS_PER_FALL;
    e->tick_fall = 0;
    e->ticks_per_garbage = TT_INITIAL_TICKS_PER_GARBAGE;
    e->tick_garbage = 0;
    e->can_swap = 1;
    e->episode_return = 0.0f;
    e->lines_deleted = 0;
    memset(e->grid, 0, sizeof(e->grid));
    e->terminal = false;
    tt_add_garbage(e, e->n_init_garbage, 9);  // a curriculum: garbage from the start
    e->terminal = false;
    tt_init_deck(e);
    tt_spawn(e);
    tt_observe(e);
}

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->reward = 0.0f;
    e->terminal = false;
    e->tick++;
    e->tick_fall++;
    e->tick_garbage++;
    int a = *e->io.action;
    if (a == TT_LEFT && tt_can_left(e)) e->cur_col--;
    if (a == TT_RIGHT && tt_can_right(e)) e->cur_col++;
    if (a == TT_ROTATE && tt_can_rotate(e)) {
        e->cur_rot = (e->cur_rot + 1) % TT_ROTS;
        e->reward += TT_REWARD_ROTATE;
    }
    if (a == TT_SOFT_DROP && tt_can_soft_drop(e)) {
        e->cur_row++;
        e->score += TT_SCORE_SOFT_DROP;
    }
    if (a == TT_HOLD && tt_can_hold(e)) {
        int t1 = e->cur, t2 = e->hold;
        if (t2 == -1) {
            tt_spawn(e);
        } else {
            e->cur = t2;
            e->deck[e->deck_pos] = t2;
            e->cur_rot = 0;
            e->cur_col = TT_COLS / 2;
            e->cur_row = 0;
            e->tick_fall = 0;
        }
        e->hold = t1;
        e->can_swap = 0;
    }
    if (a == TT_HARD_DROP) {
        while (tt_can_soft_drop(e)) {
            e->cur_row++;
            e->reward += TT_REWARD_HARD_DROP;
        }
        e->score += TT_SCORE_HARD_DROP;
        tt_place(e);
    }
    if (e->tick_fall >= e->ticks_per_fall) {  // gravity
        e->tick_fall = 0;
        if (tt_can_soft_drop(e)) e->cur_row++;
        else tt_place(e);
    }
    if (e->tick >= TT_GARBAGE_KICKOFF_TICK && e->tick_garbage >= e->ticks_per_garbage) {
        e->tick_garbage = 0;
        tt_add_garbage(e, 1, tt_min(5, tt_max(1, e->game_level / 8)));
    }
    *e->io.reward = e->reward;
    e->episode_return += e->reward;
    if (e->terminal || e->tick >= TT_MAX_TICKS) {
        *e->io.done = e->terminal;
        *e->io.trunc = !e->terminal;
        env_episode_end(&e->log, e->episode_return, e->tick, e->score);
        env_reset(e);
        return;
    }
    tt_observe(e);
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1; }
void env_free(Env* e) { (void)e; }
