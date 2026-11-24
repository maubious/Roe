// Ported from PufferLib (MIT, (c) PufferAI).
#pragma once

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#include "env.h"

#define ENV_OBS_SIZE 118
#define ENV_NUM_ACTIONS 3

#define BO_NOOP 0
#define BO_LEFT 1
#define BO_RIGHT 2
#define BO_HALF_PADDLE_WIDTH 31
#define BO_Y_OFFSET 50
#define BO_TICK_RATE (1.0f / 60.0f)
#define BO_MAX_BRICKS 256

#define BRICK_INDEX_NO_COLLISION -4
#define BRICK_INDEX_SIDEWALL_COLLISION -3
#define BRICK_INDEX_BACKWALL_COLLISION -2
#define BRICK_INDEX_PADDLE_COLLISION -1

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    int score;
    float paddle_x, paddle_y;
    float ball_x, ball_y, ball_vx, ball_vy;
    float brick_x[BO_MAX_BRICKS];
    float brick_y[BO_MAX_BRICKS];
    float brick_states[BO_MAX_BRICKS];
    int balls_fired;
    float initial_paddle_width, paddle_width, paddle_height, paddle_speed;
    float ball_speed, initial_ball_speed, max_ball_speed;
    int hits;
    int width, height;
    int num_bricks, brick_rows, brick_cols;
    int ball_width, ball_height, brick_width, brick_height;
    int num_balls;
    int max_score, half_max_score;
    int tick;
    int frameskip;
    unsigned char hit_brick;
    unsigned int rng;
} Env;

typedef struct BoCollision {
    float t, overlap, x, y, vx, vy;
    int brick_index;
} BoCollision;

static void bo_generate_bricks(Env* env) {
    env->half_max_score = 0;
    for (int row = 0; row < env->brick_rows; row++) {
        for (int col = 0; col < env->brick_cols; col++) {
            int idx = row * env->brick_cols + col;
            env->brick_x[idx] = col * env->brick_width;
            env->brick_y[idx] = row * env->brick_height + BO_Y_OFFSET;
            env->half_max_score += 7 - 3 * (idx / env->brick_cols / 2);
        }
    }
    env->max_score = 2 * env->half_max_score;
}

static void bo_observe(Env* env) {
    float* obs = env->io.obs;
    obs[0] = env->paddle_x / env->width;
    obs[1] = env->paddle_y / env->height;
    obs[2] = env->ball_x / env->width;
    obs[3] = env->ball_y / env->height;
    obs[4] = env->ball_vx / 512.0f;
    obs[5] = env->ball_vy / 512.0f;
    obs[6] = env->balls_fired / 5.0f;
    obs[7] = env->score / 864.0f;
    obs[8] = env->num_balls / 5.0f;
    obs[9] = env->paddle_width / (2.0f * BO_HALF_PADDLE_WIDTH);
    for (int i = 0; i < env->num_bricks; i++) obs[10 + i] = env->brick_states[i];
}

static inline bool bo_vline(float xw, float yw, float hw, float x, float y, float vx,
                            float vy, float h, BoCollision* col) {
    float t_new = (xw - x) / vx;
    float topmost = fminf(yw + hw, y + h + vy * t_new);
    float botmost = fmaxf(yw, y + vy * t_new);
    float overlap_new = topmost - botmost;
    if (overlap_new > 0.0f && t_new > 0.0f && t_new <= 1.0f &&
        (t_new < col->t || (t_new == col->t && overlap_new > col->overlap))) {
        col->t = t_new;
        col->overlap = overlap_new;
        col->x = xw;
        col->y = y + vy * t_new;
        col->vx = -vx;
        col->vy = vy;
        return true;
    }
    return false;
}

static inline bool bo_hline(float xw, float yw, float ww, float x, float y, float vx,
                            float vy, float w, BoCollision* col) {
    float t_new = (yw - y) / vy;
    float rightmost = fminf(xw + ww, x + w + vx * t_new);
    float leftmost = fmaxf(xw, x + vx * t_new);
    float overlap_new = rightmost - leftmost;
    if (overlap_new > 0.0f && t_new > 0.0f && t_new <= 1.0f &&
        (t_new < col->t || (t_new == col->t && overlap_new > col->overlap))) {
        col->t = t_new;
        col->overlap = overlap_new;
        col->x = x + vx * t_new;
        col->y = yw;
        col->vx = vx;
        col->vy = -vy;
        return true;
    }
    return false;
}

static inline void bo_brick_collision(Env* env, int idx, BoCollision* c) {
    bool hit = false;
    if (env->ball_vx > 0 &&
        bo_vline(env->brick_x[idx], env->brick_y[idx], env->brick_height,
                 env->ball_x + env->ball_width, env->ball_y, env->ball_vx, env->ball_vy,
                 env->ball_height, c)) {
        hit = true;
        c->x -= env->ball_width;
    }
    if (env->ball_vx < 0 &&
        bo_vline(env->brick_x[idx] + env->brick_width, env->brick_y[idx], env->brick_height,
                 env->ball_x, env->ball_y, env->ball_vx, env->ball_vy, env->ball_height, c)) {
        hit = true;
    }
    if (env->ball_vy > 0 &&
        bo_hline(env->brick_x[idx], env->brick_y[idx], env->brick_width, env->ball_x,
                 env->ball_y + env->ball_height, env->ball_vx, env->ball_vy,
                 env->ball_width, c)) {
        hit = true;
        c->y -= env->ball_height;
    }
    if (env->ball_vy < 0 &&
        bo_hline(env->brick_x[idx], env->brick_y[idx] + env->brick_height, env->brick_width,
                 env->ball_x, env->ball_y, env->ball_vx, env->ball_vy, env->ball_width, c)) {
        hit = true;
    }
    if (hit) c->brick_index = idx;
}

static inline int bo_col(Env* env, float x) { return (int)(x / env->brick_width); }
static inline int bo_row(Env* env, float y) { return (int)((y - BO_Y_OFFSET) / env->brick_height); }

static void bo_all_brick_collisions(Env* env, BoCollision* c) {
    float bx = env->ball_x, bx_dst = bx + env->ball_vx;
    float by = env->ball_y, by_dst = by + env->ball_vy;
    int row_from = bo_row(env, by < by_dst ? by : by_dst);
    if (row_from < 0) row_from = 0;
    if (row_from > env->brick_rows) return;
    int col_from = bo_col(env, bx < bx_dst ? bx : bx_dst);
    if (col_from < 0) col_from = 0;
    float bx_end = bx + env->ball_width, bx_dst_end = bx_dst + env->ball_width;
    int col_to = bo_col(env, bx_dst_end > bx_end ? bx_dst_end : bx_end);
    if (col_to >= env->brick_cols) col_to = env->brick_cols - 1;
    float by_end = by + env->ball_height, by_dst_end = by_dst + env->ball_height;
    int row_to = bo_row(env, by_dst_end > by_end ? by_dst_end : by_end);
    if (row_to >= env->brick_rows) row_to = env->brick_rows - 1;
    for (int row = row_from; row <= row_to; row++)
        for (int col = col_from; col <= col_to; col++) {
            int idx = row * env->brick_cols + col;
            if (env->brick_states[idx] == 0.0f) bo_brick_collision(env, idx, c);
        }
}

static bool bo_paddle_collision(Env* env, BoCollision* c) {
    float base_angle = (float)M_PI / 4.0f;
    if (env->ball_y + env->ball_height + env->ball_vy < env->paddle_y) return false;
    if (!bo_hline(env->paddle_x, env->paddle_y, env->paddle_width, env->ball_x,
                  env->ball_y + env->ball_height, env->ball_vx, env->ball_vy,
                  env->ball_width, c) ||
        c->t > 1.0f)
        return false;
    c->y -= env->ball_height;
    c->brick_index = BRICK_INDEX_PADDLE_COLLISION;
    env->hit_brick = false;
    float rel = ((env->ball_x + env->ball_width / 2) - env->paddle_x) / env->paddle_width;
    float angle = -base_angle + rel * 2 * base_angle;
    env->ball_vx = sinf(angle) * env->ball_speed * BO_TICK_RATE;
    env->ball_vy = -cosf(angle) * env->ball_speed * BO_TICK_RATE;
    env->hits += 1;
    if (env->hits % 4 == 0 && env->ball_speed < env->max_ball_speed) env->ball_speed += 64;
    if (env->score == env->half_max_score)
        for (int i = 0; i < env->num_bricks; i++) env->brick_states[i] = 0.0f;
    return true;
}

static void bo_wall_collisions(Env* env, BoCollision* c) {
    if (env->ball_vx < 0 && bo_vline(0, 0, env->height, env->ball_x, env->ball_y,
                                     env->ball_vx, env->ball_vy, env->ball_height, c))
        c->brick_index = BRICK_INDEX_SIDEWALL_COLLISION;
    if (env->ball_vx > 0 &&
        bo_vline(env->width, 0, env->height, env->ball_x + env->ball_width, env->ball_y,
                 env->ball_vx, env->ball_vy, env->ball_height, c)) {
        c->x -= env->ball_width;
        c->brick_index = BRICK_INDEX_SIDEWALL_COLLISION;
    }
    if (env->ball_vy < 0 && bo_hline(0, 0, env->width, env->ball_x, env->ball_y,
                                     env->ball_vx, env->ball_vy, env->ball_width, c))
        c->brick_index = BRICK_INDEX_BACKWALL_COLLISION;
}

static void bo_check_bounds(Env* env) {
    float offset = env->max_ball_speed * 1.1f * BO_TICK_RATE;
    if (env->ball_x < 0) env->ball_x += offset;
    if (env->ball_x > env->width) env->ball_x -= offset;
    if (env->ball_y < 0) env->ball_y += offset;
}

static void bo_destroy_brick(Env* env, int idx) {
    float points = 7 - 3 * ((idx / env->brick_cols) / 2);
    env->score += points;
    env->brick_states[idx] = 1.0f;
    *env->io.reward += points;
    if (idx / env->brick_cols < 3) env->ball_speed = env->max_ball_speed;
}

static bool bo_collisions(Env* env) {
    BoCollision c = {2.0f, -1.0f, 0, 0, 0, 0, BRICK_INDEX_NO_COLLISION};
    bo_check_bounds(env);
    bo_all_brick_collisions(env, &c);
    bo_wall_collisions(env, &c);
    bo_paddle_collision(env, &c);
    if (c.brick_index != BRICK_INDEX_PADDLE_COLLISION && c.t <= 1.0f) {
        env->ball_x = c.x;
        env->ball_y = c.y;
        env->ball_vx = c.vx;
        env->ball_vy = c.vy;
        if (c.brick_index >= 0) bo_destroy_brick(env, c.brick_index);
        if (c.brick_index == BRICK_INDEX_BACKWALL_COLLISION)
            env->paddle_width = BO_HALF_PADDLE_WIDTH;
    }
    return c.brick_index != BRICK_INDEX_NO_COLLISION;
}

static void bo_reset_round(Env* env) {
    env->balls_fired = 0;
    env->hit_brick = false;
    env->hits = 0;
    env->ball_speed = env->initial_ball_speed;
    env->paddle_width = env->initial_paddle_width;
    env->paddle_x = env->width / 2.0f - env->paddle_width / 2;
    env->paddle_y = env->height - env->paddle_height - 10;
    env->ball_x = env->paddle_x + (env->paddle_width / 2 - env->ball_width / 2);
    env->ball_y = env->height / 2 - 30;
    env->ball_vx = 0.0f;
    env->ball_vy = 0.0f;
}

static void bo_reset_state(Env* env) {
    env->score = 0;
    env->num_balls = 5;
    for (int i = 0; i < env->num_bricks; i++) env->brick_states[i] = 0.0f;
    bo_reset_round(env);
    env->tick = 0;
}

void env_init(Env* env, const Config* cfg, uint32_t seed) {
    env->frameskip = cfg_int(cfg, "env.frameskip");
    env->width = cfg_int(cfg, "env.width");
    env->height = cfg_int(cfg, "env.height");
    env->initial_paddle_width = cfg_float(cfg, "env.paddle_width");
    env->paddle_height = cfg_float(cfg, "env.paddle_height");
    env->ball_width = cfg_int(cfg, "env.ball_width");
    env->ball_height = cfg_int(cfg, "env.ball_height");
    env->brick_width = cfg_int(cfg, "env.brick_width");
    env->brick_height = cfg_int(cfg, "env.brick_height");
    env->brick_rows = cfg_int(cfg, "env.brick_rows");
    env->brick_cols = cfg_int(cfg, "env.brick_cols");
    env->initial_ball_speed = cfg_float(cfg, "env.initial_ball_speed");
    env->max_ball_speed = cfg_float(cfg, "env.max_ball_speed");
    env->paddle_speed = cfg_float(cfg, "env.paddle_speed");
    env->num_bricks = env->brick_rows * env->brick_cols;
    assert(env->num_bricks > 0 && env->num_bricks <= BO_MAX_BRICKS);
    assert(10 + env->num_bricks == ENV_OBS_SIZE);
    env->rng = seed ? seed : 1;
    bo_generate_bricks(env);
}

void env_reset(Env* env) {
    bo_reset_state(env);
    bo_observe(env);
}

static void bo_frame(Env* env, int action) {
    float act = 0.0f;
    if (env->balls_fired == 0) {
        env->balls_fired = 1;
        float direction = (float)M_PI / 3.25f;
        env->ball_vy = cosf(direction) * env->ball_speed * BO_TICK_RATE;
        env->ball_vx = sinf(direction) * env->ball_speed * BO_TICK_RATE;
        if (rand_r(&env->rng) % 2 == 0) env->ball_vx = -env->ball_vx;
    } else if (action == BO_LEFT) {
        act = -1.0f;
    } else if (action == BO_RIGHT) {
        act = 1.0f;
    }
    env->paddle_x += act * env->paddle_speed * BO_TICK_RATE;
    if (env->paddle_x <= 0) env->paddle_x = fmaxf(0, env->paddle_x);
    else env->paddle_x = fminf(env->width - env->paddle_width, env->paddle_x);
    if (!bo_collisions(env)) {
        env->ball_x += env->ball_vx;
        env->ball_y += env->ball_vy;
    }
    if (env->ball_y >= env->paddle_y + env->paddle_height) {
        env->num_balls -= 1;
        bo_reset_round(env);
    }
    if (env->num_balls < 0 || env->score == env->max_score) {
        *env->io.done = 1;
        env_episode_end(&env->log, env->score, env->tick, env->score);
        bo_reset_state(env);
    }
}

void env_step(Env* env) {
    *env->io.done = 0;
    *env->io.trunc = 0;
    *env->io.reward = 0.0f;
    int action = *env->io.action;
    for (int i = 0; i < env->frameskip; i++) {
        env->tick += 1;
        bo_frame(env, action);
    }
    bo_observe(env);
}

#define ENV_STOCHASTIC 0
void env_reseed(Env* env, uint32_t seed) { env->rng = seed ? seed : 1; }
void env_free(Env* env) { (void)env; }
