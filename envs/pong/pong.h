// Pong — pixel-based 2-frame Atari-style Pong environment for RoeLib.
#pragma once

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#ifndef PONG_GRID
#define PONG_GRID 30
#endif

#define PONG_CELLS (PONG_GRID * PONG_GRID)
#define ENV_GRID_PLANES 2
#define ENV_GRID_SIZE PONG_GRID
#define ENV_OBS_SIZE (ENV_GRID_PLANES * PONG_CELLS)
#define ENV_NUM_ACTIONS 3
#define ENV_STOCHASTIC 1

#define PONG_NOOP 0
#define PONG_UP 1
#define PONG_DOWN 2

#define ENV_STATS_N 3
static const char* const env_stat_names[ENV_STATS_N] = {"win", "pts_for", "pts_against"};

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    int frameskip, win_score, max_steps;
    float paddle_h, paddle_w, paddle_x_margin, paddle_speed, opp_speed;
    float ball_size, ball_speed, ball_speed_inc, max_ball_speed;
    // state
    float py, oy;
    float bx, by, bvx, bvy, cur_speed;
    float prev_py, prev_oy, prev_bx, prev_by;
    int player_score, opp_score, step, serve_dir;
    float ep_return;
    uint32_t rng;
} Env;

static inline float pong_randf(uint32_t* rng) {
    uint32_t x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *rng = x ? x : 1u;
    return (*rng >> 8) * (1.0f / 16777216.0f);
}

static inline float pong_clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int pong_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static void pong_serve(Env* e) {
    e->cur_speed = e->ball_speed;
    e->bx = 0.5f - 0.5f * e->ball_size;
    float y_max = fmaxf(0.2f, 0.8f - e->ball_size);
    e->by = 0.2f + pong_randf(&e->rng) * (y_max - 0.2f);
    float ang = 0.25f + pong_randf(&e->rng) * 0.45f;
    if (pong_randf(&e->rng) < 0.5f) ang = -ang;
    e->serve_dir = -e->serve_dir;
    e->bvx = (float)e->serve_dir * cosf(ang) * e->cur_speed;
    e->bvy = sinf(ang) * e->cur_speed;
}

static void pong_reset_state(Env* e) {
    e->py = 0.5f - 0.5f * e->paddle_h;
    e->oy = 0.5f - 0.5f * e->paddle_h;
    e->player_score = 0;
    e->opp_score = 0;
    e->step = 0;
    e->ep_return = 0.0f;
    e->serve_dir = (pong_randf(&e->rng) < 0.5f) ? 1 : -1;
    pong_serve(e);
    e->prev_py = e->py;
    e->prev_oy = e->oy;
    e->prev_bx = e->bx;
    e->prev_by = e->by;
}

static void pong_fill_rect(float* plane, int x0, int y0, int w, int h) {
    int x1 = pong_clampi(x0 + w, 0, PONG_GRID);
    int y1 = pong_clampi(y0 + h, 0, PONG_GRID);
    x0 = pong_clampi(x0, 0, PONG_GRID);
    y0 = pong_clampi(y0, 0, PONG_GRID);
    for (int y = y0; y < y1; y++) {
        float* row = plane + y * PONG_GRID;
        for (int x = x0; x < x1; x++) row[x] = 1.0f;
    }
}

static void pong_rasterize_frame(const Env* e, float* plane, float py, float oy, float bx, float by) {
    int pw_px = (int)lroundf(e->paddle_w * PONG_GRID);
    if (pw_px < 1) pw_px = 1;
    int ph_px = (int)lroundf(e->paddle_h * PONG_GRID);
    if (ph_px < 2) ph_px = 2;
    int bw_px = (int)lroundf(e->ball_size * PONG_GRID);
    if (bw_px < 2) bw_px = 2;

    int px_x0 = pong_clampi((int)floorf((1.0f - e->paddle_x_margin - e->paddle_w) * PONG_GRID), 0, PONG_GRID - pw_px);
    int ox_x0 = pong_clampi((int)floorf(e->paddle_x_margin * PONG_GRID), 0, PONG_GRID - pw_px);
    int py_y0 = pong_clampi((int)lroundf(py * PONG_GRID), 0, PONG_GRID - ph_px);
    int oy_y0 = pong_clampi((int)lroundf(oy * PONG_GRID), 0, PONG_GRID - ph_px);
    int bx_x0 = pong_clampi((int)lroundf(bx * PONG_GRID), 0, PONG_GRID - bw_px);
    int by_y0 = pong_clampi((int)lroundf(by * PONG_GRID), 0, PONG_GRID - bw_px);

    pong_fill_rect(plane, ox_x0, oy_y0, pw_px, ph_px);
    pong_fill_rect(plane, px_x0, py_y0, pw_px, ph_px);
    pong_fill_rect(plane, bx_x0, by_y0, bw_px, bw_px);
}

static void pong_observe(Env* e) {
    float* obs = e->io.obs;
    memset(obs, 0, sizeof(float) * ENV_OBS_SIZE);
    pong_rasterize_frame(e, obs, e->py, e->oy, e->bx, e->by);
    pong_rasterize_frame(e, obs + PONG_CELLS, e->prev_py, e->prev_oy, e->prev_bx, e->prev_by);
}

static void pong_tick(Env* e, int action) {
    // Player paddle (right side)
    if (action == PONG_UP) e->py -= e->paddle_speed;
    else if (action == PONG_DOWN) e->py += e->paddle_speed;
    e->py = pong_clampf(e->py, 0.0f, 1.0f - e->paddle_h);

    // Opponent AI paddle (left side)
    float ball_cy = e->by + 0.5f * e->ball_size;
    float opp_cy = e->oy + 0.5f * e->paddle_h;
    float diff = ball_cy - opp_cy;
    if (diff > 0.015f) e->oy += fminf(e->opp_speed, diff);
    else if (diff < -0.015f) e->oy -= fminf(e->opp_speed, -diff);
    e->oy = pong_clampf(e->oy, 0.0f, 1.0f - e->paddle_h);

    // Ball movement & top/bottom wall reflections
    float prev_x = e->bx, prev_y = e->by;
    float nx = prev_x + e->bvx;
    float ny = prev_y + e->bvy;
    if (ny < 0.0f) {
        ny = -ny;
        e->bvy = -e->bvy;
    } else if (ny > 1.0f - e->ball_size) {
        ny = 2.0f * (1.0f - e->ball_size) - ny;
        e->bvy = -e->bvy;
    }

    const float max_angle = 55.0f * ((float)M_PI / 180.0f);

    // Swept collision with player paddle (right)
    float p_face = 1.0f - e->paddle_x_margin - e->paddle_w;
    if (e->bvx > 0.0f && prev_x + e->ball_size <= p_face + 1e-4f && nx + e->ball_size >= p_face) {
        float t = pong_clampf((p_face - (prev_x + e->ball_size)) / e->bvx, 0.0f, 1.0f);
        float hy = pong_clampf(prev_y + e->bvy * t, 0.0f, 1.0f - e->ball_size);
        if (hy + e->ball_size >= e->py && hy <= e->py + e->paddle_h) {
            float rel = ((hy + 0.5f * e->ball_size) - (e->py + 0.5f * e->paddle_h)) / (0.5f * e->paddle_h);
            float ang = pong_clampf(rel, -1.0f, 1.0f) * max_angle;
            e->cur_speed = fminf(e->max_ball_speed, e->cur_speed + e->ball_speed_inc);
            e->bvx = -cosf(ang) * e->cur_speed;
            e->bvy = sinf(ang) * e->cur_speed;
            nx = p_face - e->ball_size - 1e-4f;
            ny = hy;
        }
    }

    // Swept collision with opponent paddle (left)
    float o_face = e->paddle_x_margin + e->paddle_w;
    if (e->bvx < 0.0f && prev_x >= o_face - 1e-4f && nx <= o_face) {
        float t = pong_clampf((o_face - prev_x) / e->bvx, 0.0f, 1.0f);
        float hy = pong_clampf(prev_y + e->bvy * t, 0.0f, 1.0f - e->ball_size);
        if (hy + e->ball_size >= e->oy && hy <= e->oy + e->paddle_h) {
            float rel = ((hy + 0.5f * e->ball_size) - (e->oy + 0.5f * e->paddle_h)) / (0.5f * e->paddle_h);
            float ang = pong_clampf(rel, -1.0f, 1.0f) * max_angle;
            e->cur_speed = fminf(e->max_ball_speed, e->cur_speed + e->ball_speed_inc);
            e->bvx = cosf(ang) * e->cur_speed;
            e->bvy = sinf(ang) * e->cur_speed;
            nx = o_face + 1e-4f;
            ny = hy;
        }
    }

    e->bx = nx;
    e->by = ny;

    // Scoring
    if (e->bx + e->ball_size < 0.0f) {
        e->player_score += 1;
        *e->io.reward += 1.0f;
        e->ep_return += 1.0f;
        if (e->player_score < e->win_score) pong_serve(e);
    } else if (e->bx > 1.0f) {
        e->opp_score += 1;
        *e->io.reward -= 1.0f;
        e->ep_return -= 1.0f;
        if (e->opp_score < e->win_score) pong_serve(e);
    }
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    EnvIO io = e->io;
    memset(e, 0, sizeof(*e));
    e->io = io;
    e->frameskip = cfg_int(cfg, "env.frameskip");
    e->win_score = cfg_int(cfg, "env.win_score");
    e->paddle_h = cfg_float(cfg, "env.paddle_h");
    e->paddle_w = cfg_float(cfg, "env.paddle_w");
    e->paddle_x_margin = cfg_float(cfg, "env.paddle_x_margin");
    e->paddle_speed = cfg_float(cfg, "env.paddle_speed");
    e->opp_speed = cfg_float(cfg, "env.opp_speed");
    e->ball_size = cfg_float(cfg, "env.ball_size");
    e->ball_speed = cfg_float(cfg, "env.ball_speed");
    e->ball_speed_inc = cfg_float(cfg, "env.ball_speed_inc");
    e->max_ball_speed = cfg_float(cfg, "env.max_ball_speed");
    e->max_steps = cfg_int(cfg, "env.max_steps");
    e->rng = seed ? seed : 1u;
}

void env_reset(Env* e) {
    pong_reset_state(e);
    pong_observe(e);
}

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    *e->io.reward = 0.0f;
    e->prev_py = e->py;
    e->prev_oy = e->oy;
    e->prev_bx = e->bx;
    e->prev_by = e->by;

    int action = *e->io.action;
    for (int f = 0; f < e->frameskip; f++) {
        pong_tick(e, action);
        if (e->player_score >= e->win_score || e->opp_score >= e->win_score) break;
    }
    e->step += 1;

    bool done = (e->player_score >= e->win_score || e->opp_score >= e->win_score);
    bool trunc = !done && (e->step >= e->max_steps);
    if (done || trunc) {
        *e->io.done = done ? 1 : 0;
        *e->io.trunc = trunc ? 1 : 0;
        double score = (double)(e->player_score - e->opp_score);
        env_episode_end(&e->log, (double)e->ep_return, (double)e->step, score);
        double stats[ENV_STATS_N] = {
            e->player_score > e->opp_score ? 1.0 : 0.0,
            (double)e->player_score,
            (double)e->opp_score,
        };
        env_episode_stats(&e->log, stats, ENV_STATS_N);
        pong_reset_state(e);
    }
    pong_observe(e);
}

void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1u; }
void env_free(Env* e) { (void)e; }

#ifdef ROE_RAYLIB
#define ENV_RENDER 1
#define ENV_RENDER_FPS 20

static void env_render_init(void) {
    rl::SetTraceLogLevel(rl::LOG_WARNING);
    rl::InitWindow(840, 560, "Pong — Pixel RL");
}

static void env_render_close(void) { rl::CloseWindow(); }

static int env_human_action(const Env* e) {
    (void)e;
    using namespace rl;
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP)) return PONG_UP;
    if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN)) return PONG_DOWN;
    return PONG_NOOP;
}

static void env_render(const Env* e, int last_action, float last_reward, int episode, const char* subtitle) {
    using namespace rl;
    static const char* ACT_NAMES[ENV_NUM_ACTIONS] = {"NOOP", "UP", "DOWN"};
    const int court_x = 24, court_y = 60, court_w = 520, court_h = 460;
    const int panel_x = court_x + court_w + 24;

    BeginDrawing();
    ClearBackground(Color{12, 16, 22, 255});

    DrawText("PONG (PIXELS)", court_x, 18, 22, Color{240, 246, 252, 255});
    DrawText(subtitle, court_x + 190, 24, 14, Color{139, 148, 158, 255});

    // Court
    DrawRectangle(court_x, court_y, court_w, court_h, Color{18, 24, 34, 255});
    DrawRectangleLines(court_x, court_y, court_w, court_h, Color{48, 60, 78, 255});
    for (int y = court_y + 10; y < court_y + court_h - 10; y += 22)
        DrawRectangle(court_x + court_w / 2 - 2, y, 4, 12, Color{48, 60, 78, 255});

    // Scores
    DrawText(TextFormat("%02d", e->opp_score), court_x + court_w / 2 - 72, court_y + 18, 36, Color{248, 113, 113, 255});
    DrawText(TextFormat("%02d", e->player_score), court_x + court_w / 2 + 32, court_y + 18, 36, Color{56, 189, 248, 255});

    // Opponent & Player paddles
    DrawRectangle(court_x + (int)(e->paddle_x_margin * court_w), court_y + (int)(e->oy * court_h),
                  (int)fmaxf(4.0f, e->paddle_w * court_w), (int)(e->paddle_h * court_h), Color{248, 113, 113, 255});
    DrawRectangle(court_x + (int)((1.0f - e->paddle_x_margin - e->paddle_w) * court_w),
                  court_y + (int)(e->py * court_h), (int)fmaxf(4.0f, e->paddle_w * court_w),
                  (int)(e->paddle_h * court_h), Color{56, 189, 248, 255});

    // Ball
    DrawRectangle(court_x + (int)(e->bx * court_w), court_y + (int)(e->by * court_h),
                  (int)fmaxf(6.0f, e->ball_size * court_w), (int)fmaxf(6.0f, e->ball_size * court_h), WHITE);

    // Side panel: Pixel Observation Preview (PONG_GRID x PONG_GRID)
    DrawText(TextFormat("PIXEL OBS (%dx%dx2)", PONG_GRID, PONG_GRID), panel_x, court_y, 16, Color{200, 210, 224, 255});
    int px_cell = 240 / PONG_GRID;
    int px_sz = px_cell * PONG_GRID;
    int px_y = court_y + 26;
    DrawRectangle(panel_x, px_y, px_sz, px_sz, Color{8, 10, 14, 255});
    const float* obs = e->io.obs;
    if (obs) {
        for (int r = 0; r < PONG_GRID; r++) {
            for (int c = 0; c < PONG_GRID; c++) {
                int idx = r * PONG_GRID + c;
                float cur = obs[idx];
                float prev = obs[PONG_CELLS + idx];
                if (cur > 0.5f) {
                    DrawRectangle(panel_x + c * px_cell, px_y + r * px_cell, px_cell, px_cell,
                                  Color{56, 235, 160, 255});
                } else if (prev > 0.5f) {
                    DrawRectangle(panel_x + c * px_cell, px_y + r * px_cell, px_cell, px_cell,
                                  Color{34, 96, 80, 255});
                }
            }
        }
    }
    DrawRectangleLines(panel_x, px_y, px_sz, px_sz, Color{48, 60, 78, 255});

    int ty = px_y + px_sz + 24;
    DrawText(TextFormat("Episode: %d", episode), panel_x, ty, 16, Color{230, 238, 242, 255});
    DrawText(TextFormat("Step: %d / %d", e->step, e->max_steps), panel_x, ty + 24, 16, Color{230, 238, 242, 255});
    DrawText(TextFormat("Return: %.1f", e->ep_return), panel_x, ty + 48, 16, Color{230, 238, 242, 255});
    DrawText(TextFormat("Action: %s (%+.1f)",
                        (last_action >= 0 && last_action < ENV_NUM_ACTIONS) ? ACT_NAMES[last_action] : "-",
                        last_reward),
             panel_x, ty + 72, 16, Color{56, 189, 248, 255});
    DrawText("Eval: Space pause, . step", panel_x, ty + 108, 12, Color{139, 148, 158, 255});
    DrawText("      [ / ] speed, R reset", panel_x, ty + 125, 12, Color{139, 148, 158, 255});
    DrawText("Play: W/S or Up/Down", panel_x, ty + 144, 12, Color{139, 148, 158, 255});

    EndDrawing();
}
#endif
