// Atari 2600 Pong (ROM-exact against ALE/Pong-v5) with frozen 8x8 2D DCT PatchEmbed.
// Ported from FlashRL (MIT, (c) 2026 codingfisch).
#pragma once

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define AP_FRAME_H 210
#define AP_FRAME_W 160
#define AP_PIXEL_SCALE 4
#define AP_IMG_C 1
#define AP_IMG_H (AP_FRAME_H / AP_PIXEL_SCALE)  // 52
#define AP_IMG_W (AP_FRAME_W / AP_PIXEL_SCALE)  // 40
#define AP_PATCH_SIZE 8
#define AP_N_PATCHES_H (AP_IMG_H / AP_PATCH_SIZE)  // 6
#define AP_N_PATCHES_W (AP_IMG_W / AP_PATCH_SIZE)  // 5
#define AP_N_PATCHES (AP_N_PATCHES_H * AP_N_PATCHES_W)  // 30
#define AP_EMBED_DIM 8
#ifndef AP_N_FRAMES
#define AP_N_FRAMES 1
#endif
#define AP_EMBED_DIFF_DIM ((AP_N_FRAMES > 1) ? 2 : 0)
#define AP_PATCH_OUT (AP_EMBED_DIM + AP_EMBED_DIFF_DIM)

#define ENV_OBS_SIZE (AP_N_PATCHES * AP_PATCH_OUT)  // 240 (1-frame) or 300 (2-frame)
#define ENV_NUM_ACTIONS 3
#define ENV_STOCHASTIC 1

#define PONG_NOOP 0
#define PONG_UP 1    // ALE RIGHT
#define PONG_DOWN 2  // ALE LEFT

#define ENV_STATS_N 3
static const char* const env_stat_names[ENV_STATS_N] = {"win", "pts_for", "pts_against"};

#define AP_TOP_WALL_ROW 24
#define AP_FIELD_ROW0 34
#define AP_FIELD_ROW1 194
#define AP_BOUNCE_ROW_TOP 31
#define AP_BOUNCE_ROW_BOTTOM 192
#define AP_RESIDUE_W 8

#define AP_BALL_H 4
#define AP_BALL_W 2
#define AP_BALL_ROM_DY 14.0f
#define AP_SERVE_ROW 114.0f
#define AP_SERVE_COL 79.0f
#define AP_SERVE_DELAY 62
#define AP_PARK_COL_LEFT 3.0f
#define AP_PARK_COL_RIGHT 156.0f

#define AP_PADDLE_W 4
#define AP_PADDLE_H 16
#define AP_PADDLE_COL_LEFT 16
#define AP_PADDLE_COL_RIGHT (AP_FRAME_W - AP_PADDLE_COL_LEFT - AP_PADDLE_W)
#define AP_PADDLE_COL(side) ((side) ? AP_PADDLE_COL_RIGHT : AP_PADDLE_COL_LEFT)
#define AP_PADDLE_ROW_MIN 31.5f
#define AP_PADDLE_ROW_MAX 197.5f
#define AP_PADDLE_ROM_DY 7.0f

#define AP_SCORE_ROW 1
#define AP_SCORE_COL(side) ((side) ? 100 : 20)
#define AP_SCORE_ONES_DX 16
#define AP_DIGIT_W 3
#define AP_DIGIT_H 5
#define AP_DIGIT_SCALE 4
#define AP_SCORE_H (AP_DIGIT_H * AP_DIGIT_SCALE)
#define AP_SCORE_W (AP_SCORE_ONES_DX + AP_DIGIT_W * AP_DIGIT_SCALE)

#define AP_BOT_STEP 2.0f
#define AP_BOT_DEADZONE 0.5f
#define AP_BOT_OFFSET 7.0f
#define AP_BOT_ROW_INIT 14.5f
#define AP_BOT_PARK_ROW -7.0f
#define AP_BOT_ROW_MIN 37.0f
#define AP_BOT_ROW_MAX 199.0f

#define AP_KNOB_INIT 50
#define AP_KNOB_MAX 100
#define AP_KERNEL_POT_OTHER 110

#define AP_SPAN_CELLS(len) (((len) + AP_PIXEL_SCALE - 1) / AP_PIXEL_SCALE + 1)
#define AP_BOX_CELLS(h, w) (AP_SPAN_CELLS(h) * AP_SPAN_CELLS(w))
#define AP_N_BOXES 3
#define AP_MAX_SPARSE_OBS (AP_BOX_CELLS(AP_BALL_H + 1, AP_BALL_W) + 2 * AP_BOX_CELLS(AP_PADDLE_H, AP_PADDLE_W))

typedef struct {
    float ball_row, ball_col, ball_vel_row, ball_vel_col, paddle_row_left;
    int paddle_rom_y_right, score[2];
    int ball_phase;
    int kernel_pot;
} ApObsRam;

typedef struct {
    ApObsRam obs;
    int frame_parity, last_applied_action, bot_tick, knob;
} ApRam;

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    int frameskip, win_score, max_steps;
    float repeat_action_probability;
    // state
    ApObsRam prev_obs;
    ApRam ram;
    int step;
    float ep_return;
    uint32_t rng;
} Env;

static inline int ap_mini(int a, int b) { return a < b ? a : b; }
static inline int ap_maxi(int a, int b) { return a > b ? a : b; }
static inline int ap_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline float ap_clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }

static inline float ap_randf(uint32_t* rng) {
    uint32_t x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *rng = x ? x : 1u;
    return (*rng >> 8) * (1.0f / 16777216.0f);
}

static inline int ap_digit_pixel(int digit, int row, int col) {
    static const char glyphs[AP_DIGIT_H][40] = {
        "### .#. ### ### #.# ### #.. ### ### ###",
        "#.# .#. ..# ..# #.# #.. #.. ..# #.# #.#",
        "#.# .#. ### .## ### ### ### ..# ### ###",
        "#.# .#. #.. ..# ..# ..# #.# ..# #.# ..#",
        "### .#. ### ### ..# ### ### ..# ### ..#",
    };
    return glyphs[row][4 * digit + col] == '#';
}

enum { AP_FIELD, AP_WHITE, AP_LEFT, AP_RIGHT, AP_BALL, AP_LEFT_DIGIT, AP_RIGHT_DIGIT };

static inline const float* ap_palette(int shape_id) {
    static const float rgb[4][3] = {
        {144.0f, 72.0f, 17.0f},
        {236.0f, 236.0f, 236.0f},
        {213.0f, 130.0f, 74.0f},
        {92.0f, 186.0f, 92.0f},
    };
    return rgb[shape_id < AP_BALL ? shape_id : shape_id - (AP_BALL - AP_WHITE)];
}

static inline int ap_paddle_read(int knob) {
    static const uint8_t rom_y[AP_KNOB_MAX + 1] = {
        37,  37,  37,  37,  37,  37,  37,  37,  37,  37,  37,  37,  37,  37,  39,  41,  43,  45,  47,  49,  51,
        53,  53,  57,  59,  59,  63,  65,  65,  67,  71,  71,  73,  77,  77,  79,  81,  83,  85,  87,  89,  91,
        93,  95,  97,  99,  101, 103, 105, 105, 109, 111, 111, 113, 117, 117, 119, 123, 123, 125, 127, 129, 131,
        133, 135, 137, 139, 141, 143, 145, 147, 149, 151, 151, 155, 157, 157, 161, 163, 163, 165, 169, 169, 171,
        173, 175, 177, 179, 181, 183, 185, 187, 189, 191, 193, 195, 197, 197, 201, 203, 203,
    };
    return rom_y[knob];
}

static inline int ap_rom_y(float row, float rom_dy) { return (int)(row + rom_dy + 0.5f); }

static inline float ap_paddle_row_right(int y) {
    return ap_clampf(y - 6.5f + (y & 1), AP_PADDLE_ROW_MIN, AP_PADDLE_ROW_MAX);
}

static inline void ap_reset_game(ApRam* ram) {
    ApObsRam* obs_ram = &ram->obs;
    obs_ram->score[0] = obs_ram->score[1] = 0;
    obs_ram->paddle_row_left = AP_BOT_ROW_INIT;
    ram->last_applied_action = 0;
    ram->knob = AP_KNOB_INIT;
    obs_ram->paddle_rom_y_right = ap_paddle_read(AP_KNOB_INIT);
    ram->frame_parity = 1;
    obs_ram->kernel_pot = AP_KERNEL_POT_OTHER;
    ram->bot_tick = 6;
    obs_ram->ball_row = AP_SERVE_ROW;
    obs_ram->ball_col = AP_SERVE_COL;
    obs_ram->ball_phase = AP_SERVE_DELAY - 3;
    obs_ram->ball_vel_col = -1.0f;
    obs_ram->ball_vel_row = 1.0f;
}

static inline float ap_tick(ApRam* ram, int act) {
    ApObsRam* obs_ram = &ram->obs;
    int rom_y_right = obs_ram->paddle_rom_y_right;
    int rom_y_left = ap_rom_y(obs_ram->paddle_row_left, AP_PADDLE_ROM_DY);
    int was_serving = obs_ram->ball_phase > 0;
    obs_ram->ball_phase -= was_serving;
    ram->bot_tick = (ram->bot_tick + 1) & 7;
    int bot_awake = ram->bot_tick != 0;
    if (was_serving && obs_ram->ball_phase == 0) {
        float lead = bot_awake ? 2.0f * obs_ram->ball_vel_row : 0.0f;
        obs_ram->paddle_row_left = obs_ram->ball_row + AP_BOT_OFFSET + lead;
    } else if (obs_ram->ball_phase > 0 && bot_awake) {
        obs_ram->paddle_row_left = fmaxf(obs_ram->paddle_row_left - AP_BOT_STEP, AP_BOT_PARK_ROW);
    }
    int prev_knob = ram->knob;
    ram->knob = ap_clampi(ram->knob + 3 * ((act == 2) - (act == 1)), 0, AP_KNOB_MAX);
    if (ram->frame_parity == 0)
        obs_ram->paddle_rom_y_right = (obs_ram->paddle_rom_y_right + ap_paddle_read(prev_knob) + 1) >> 1;
    ram->frame_parity ^= 1;
    obs_ram->kernel_pot = ram->frame_parity ? AP_KERNEL_POT_OTHER : ap_paddle_read(ram->knob) + 1;

    float prev_row = obs_ram->ball_row, prev_vel_row = obs_ram->ball_vel_row, prev_col = obs_ram->ball_col;
    int moving = obs_ram->ball_phase == 0;
    if (moving) {
        obs_ram->ball_row += obs_ram->ball_vel_row;
        obs_ram->ball_col += obs_ram->ball_vel_col;
    }
    int hit_top = moving && prev_row <= AP_BOUNCE_ROW_TOP;
    int hit_bottom = moving && prev_row >= AP_BOUNCE_ROW_BOTTOM;
    if (hit_top) {
        obs_ram->ball_row = prev_row + fabsf(prev_vel_row) + 1.0f;
        obs_ram->ball_vel_row = fabsf(obs_ram->ball_vel_row);
    }
    if (hit_bottom) {
        obs_ram->ball_row = prev_row - fabsf(prev_vel_row) - 1.0f;
        if (obs_ram->ball_vel_row > 0.0f) obs_ram->ball_vel_row *= -1.0f;
    }
    int ball_y = ap_rom_y(prev_row, AP_BALL_ROM_DY);
    if (moving && !hit_top && !hit_bottom) {
        int odd = rom_y_right & 1;
        int dy_right = ball_y - rom_y_right;
        int dy_left = ball_y - rom_y_left;
        int hit_right = prev_col >= AP_PADDLE_COL_RIGHT - 1 && prev_col <= AP_PADDLE_COL_RIGHT + 3 &&
                        dy_right >= odd - 2 && dy_right <= odd + 15;
        int hit_left = !hit_right && prev_col >= AP_PADDLE_COL_LEFT - 1 && prev_col <= AP_PADDLE_COL_LEFT + 3 &&
                       dy_left >= -4 && dy_left <= 14;
        if (hit_right || hit_left) {
            int dy = ((6 + (hit_right ? rom_y_right : rom_y_left) - ball_y) & 0x3F) >> 1;
            if (dy >= 0x10) dy |= ~0x1F;
            obs_ram->ball_vel_col = hit_right ? -fabsf(obs_ram->ball_vel_col) : fabsf(obs_ram->ball_vel_col);
            obs_ram->ball_vel_row = (float)(-dy >> 1);
            obs_ram->ball_col = prev_col + obs_ram->ball_vel_col;
            obs_ram->ball_row = prev_row + obs_ram->ball_vel_row;
        }
    }
    if (!was_serving && bot_awake) {
        float gap = obs_ram->ball_row + AP_BOT_OFFSET - obs_ram->paddle_row_left;
        float step = AP_BOT_STEP * ((gap > AP_BOT_DEADZONE) - (gap < -AP_BOT_DEADZONE));
        if (obs_ram->ball_phase == -2) step = -AP_BOT_STEP;
        float next = obs_ram->paddle_row_left + step;
        if ((step > 0.0f && next > AP_BOT_ROW_MAX) || (step < 0.0f && next < AP_BOT_ROW_MIN)) step = -step;
        obs_ram->paddle_row_left += step;
    }
    float reward = 0.0f;
    if (obs_ram->ball_phase == -1) {
        obs_ram->ball_phase = -2;
    } else if (obs_ram->ball_phase == -2) {
        int bot_scored = obs_ram->ball_col >= AP_PARK_COL_RIGHT;
        obs_ram->score[bot_scored ? 0 : 1]++;
        reward = bot_scored ? -1.0f : 1.0f;
        obs_ram->ball_row = AP_SERVE_ROW;
        obs_ram->ball_col = AP_SERVE_COL;
        obs_ram->ball_phase = AP_SERVE_DELAY;
        obs_ram->ball_vel_col = bot_scored ? 1.0f : -1.0f;
        obs_ram->ball_vel_row = obs_ram->ball_vel_row >= 0.0f ? 1.0f : -1.0f;
    } else if (obs_ram->ball_col >= AP_PARK_COL_RIGHT || obs_ram->ball_col <= AP_PARK_COL_LEFT) {
        obs_ram->ball_col = obs_ram->ball_col >= AP_PARK_COL_RIGHT ? AP_PARK_COL_RIGHT : AP_PARK_COL_LEFT;
        obs_ram->ball_vel_col = 0.0f;
        obs_ram->ball_phase = -1;
    }
    return reward;
}

static inline float ap_tick_rand(float seed, int tick_idx) {
    uint32_t h = (uint32_t)(seed * 16777216.0f) + 0x9E3779B9u * (uint32_t)(tick_idx + 1);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (h >> 8) * (1.0f / 16777216.0f);
}

typedef struct {
    float ball[3][4];
    int paddle_row0[2], paddle_row1[2], score[2];
} ApPixelCtx;

static inline int ap_kernel_cycles(const ApObsRam* obs_ram, int x0) {
    int bmi = x0 > obs_ram->kernel_pot ? 3 : 5;
    int beq = (uint32_t)(x0 - obs_ram->paddle_rom_y_right) <= 15u ? 3 : 4;
    return bmi + beq;
}

static inline int ap_enabl_pixel(const ApObsRam* obs_ram, int ball_y, int off) {
    if (ball_y & 1) {
        int x0 = ball_y + (off ? 3 : -1);
        int bot = (uint32_t)(x0 + 2 - ap_rom_y(obs_ram->paddle_row_left, AP_PADDLE_ROM_DY)) <= 15u ? 3 : 4;
        return 3 * (56 + ap_kernel_cycles(obs_ram, x0) + bot) - 68;
    }
    return 3 * (66 + ap_kernel_cycles(obs_ram, ball_y + (off ? 4 : 0))) - 67;
}

static inline ApPixelCtx ap_pixel_ctx(const ApObsRam* obs_ram) {
    ApPixelCtx c;
    float paddle_rows[2] = {obs_ram->paddle_row_left, ap_paddle_row_right(obs_ram->paddle_rom_y_right)};
    for (int side = 0; side < 2; side++) {
        int top = (int)(paddle_rows[side] + 0.5f) - AP_PADDLE_H / 2;
        c.paddle_row0[side] = ap_maxi(top, AP_FIELD_ROW0);
        c.paddle_row1[side] = ap_mini(top + AP_PADDLE_H, AP_FIELD_ROW1);
        c.score[side] = obs_ram->score[side];
    }
    float row = obs_ram->ball_row, col = obs_ram->ball_col;
    float row_max = obs_ram->ball_phase > 0 ? (float)AP_FIELD_ROW0 : (float)AP_FIELD_ROW1;
    int ball_y = ap_rom_y(row, AP_BALL_ROM_DY);
    float top_col0 = ap_clampf((float)ap_enabl_pixel(obs_ram, ball_y, 0), col, col + AP_BALL_W);
    float bottom_col1 = ap_clampf((float)ap_enabl_pixel(obs_ram, ball_y, 1), col, col + AP_BALL_W);
    float parts[3][4] = {
        {row - 1.0f, row, top_col0, col + AP_BALL_W},
        {row, row + AP_BALL_H - 1.0f, col, col + AP_BALL_W},
        {row + AP_BALL_H - 1.0f, row + AP_BALL_H, col, bottom_col1},
    };
    for (int p = 0; p < 3; p++) {
        c.ball[p][0] = ap_clampf(parts[p][0], (float)AP_FIELD_ROW0, row_max);
        c.ball[p][1] = ap_clampf(parts[p][1], (float)AP_FIELD_ROW0, row_max);
        c.ball[p][2] = parts[p][2];
        c.ball[p][3] = parts[p][3];
    }
    return c;
}

static inline ApPixelCtx ap_background_ctx(int score_left, int score_right) {
    ApPixelCtx c;
    memset(&c, 0, sizeof(c));
    c.score[0] = score_left;
    c.score[1] = score_right;
    return c;
}

static inline int ap_in_box(float row, float col, float row0, float row1, float col0, float col1) {
    return row >= row0 && row < row1 && col >= col0 && col < col1;
}

static inline int ap_in_digit(int digit, int row, int col, int col0) {
    int i = (row - AP_SCORE_ROW) / AP_DIGIT_SCALE, j = (col - col0) / AP_DIGIT_SCALE;
    if (row < AP_SCORE_ROW || col < col0 || i >= AP_DIGIT_H || j >= AP_DIGIT_W) return 0;
    return ap_digit_pixel(digit, i, j);
}

static inline int ap_in_score(int score, int row, int col, int col0) {
    return ap_in_digit(score % 10, row, col, col0 + AP_SCORE_ONES_DX) ||
           (score >= 10 && ap_in_digit(score / 10, row, col, col0));
}

static inline int ap_shape_at(ApPixelCtx c, int row, int col) {
    for (int side = 0; side < 2; side++)
        if (ap_in_score(c.score[side], row, col, AP_SCORE_COL(side))) return AP_LEFT_DIGIT + side;
    if (row >= AP_TOP_WALL_ROW && (row < AP_FIELD_ROW0 || row >= AP_FIELD_ROW1)) return AP_WHITE;
    for (int p = 0; p < 3; p++)
        if (ap_in_box((float)row, (float)col, c.ball[p][0], c.ball[p][1], c.ball[p][2], c.ball[p][3]))
            return AP_BALL;
    for (int side = 0; side < 2; side++) {
        int row0 = c.paddle_row0[side], row1 = c.paddle_row1[side], col0 = AP_PADDLE_COL(side);
        if (ap_in_box((float)row, (float)col, (float)row0, (float)row1, (float)col0, (float)(col0 + AP_PADDLE_W)))
            return AP_LEFT + side;
    }
    return AP_FIELD;
}

static inline float ap_coverage(float row0, float row1, float col0, float col1, int cell_row, int cell_col) {
    float s = (float)AP_PIXEL_SCALE;
    float rows = fminf(row1, (cell_row + 1) * s) - fmaxf(row0, cell_row * s);
    float cols = fminf(col1, (cell_col + 1) * s) - fmaxf(col0, cell_col * s);
    return rows > 0.0f && cols > 0.0f ? rows * cols / (s * s) : 0.0f;
}

static inline float ap_digit_coverage(int digit, int digit_col, int cell_row, int cell_col) {
    int row0 = cell_row * AP_PIXEL_SCALE - AP_SCORE_ROW, col0 = cell_col * AP_PIXEL_SCALE - digit_col;
    int i0 = ap_clampi(row0 / AP_DIGIT_SCALE, 0, AP_DIGIT_H);
    int i1 = ap_clampi((row0 + AP_PIXEL_SCALE + AP_DIGIT_SCALE - 1) / AP_DIGIT_SCALE, 0, AP_DIGIT_H);
    int j0 = ap_clampi(col0 / AP_DIGIT_SCALE, 0, AP_DIGIT_W);
    int j1 = ap_clampi((col0 + AP_PIXEL_SCALE + AP_DIGIT_SCALE - 1) / AP_DIGIT_SCALE, 0, AP_DIGIT_W);
    float cov = 0.0f;
    for (int i = i0; i < i1; i++) {
        for (int j = j0; j < j1; j++) {
            int row = AP_SCORE_ROW + i * AP_DIGIT_SCALE, col = digit_col + j * AP_DIGIT_SCALE;
            if (ap_digit_pixel(digit, i, j))
                cov += ap_coverage((float)row, (float)(row + AP_DIGIT_SCALE), (float)col,
                                   (float)(col + AP_DIGIT_SCALE), cell_row, cell_col);
        }
    }
    return cov;
}

static inline float ap_score_coverage(int score, int col0, int cell_row, int cell_col) {
    if (score < 0 || cell_row > (AP_SCORE_ROW + AP_SCORE_H) / AP_PIXEL_SCALE) return 0.0f;
    float cov = ap_digit_coverage(score % 10, col0 + AP_SCORE_ONES_DX, cell_row, cell_col);
    return score >= 10 ? cov + ap_digit_coverage(score / 10, col0, cell_row, cell_col) : cov;
}

static inline float ap_shade_gray(int shape_id) {
    const float* c = ap_palette(shape_id);
    return 0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2];
}

static inline float ap_pixel_at(ApPixelCtx c, int cell_row, int cell_col) {
    float field = ap_shade_gray(AP_FIELD), white = ap_shade_gray(AP_WHITE), v = field;
    for (int side = 0; side < 2; side++) {
        float row0 = (float)c.paddle_row0[side], row1 = (float)c.paddle_row1[side];
        float col0 = (float)AP_PADDLE_COL(side), col1 = col0 + AP_PADDLE_W;
        float cov = ap_coverage(row0, row1, col0, col1, cell_row, cell_col);
        for (int p = 0; p < 3 && cov > 0.0f; p++)
            cov -= ap_coverage(fmaxf(row0, c.ball[p][0]), fminf(row1, c.ball[p][1]),
                               fmaxf(col0, c.ball[p][2]), fminf(col1, c.ball[p][3]), cell_row, cell_col);
        cov += ap_score_coverage(c.score[side], AP_SCORE_COL(side), cell_row, cell_col);
        v += (ap_shade_gray(AP_LEFT + side) - field) * cov;
    }
    float white_cov = ap_coverage((float)AP_TOP_WALL_ROW, (float)AP_FIELD_ROW0, 0.0f, (float)AP_FRAME_W, cell_row, cell_col) +
                      ap_coverage((float)AP_FIELD_ROW1, (float)AP_FRAME_H, 0.0f, (float)AP_FRAME_W, cell_row, cell_col);
    for (int p = 0; p < 3; p++)
        white_cov += ap_coverage(c.ball[p][0], c.ball[p][1], c.ball[p][2], c.ball[p][3], cell_row, cell_col);
    v += (white - field) * white_cov;
    v -= field * ap_coverage(0.0f, 1.0f, 0.0f, (float)AP_RESIDUE_W, cell_row, cell_col);
    return v / 127.5f - 1.0f;
}

static inline void ap_cell_span(float pos0, float pos1, int max_cells, int* c0, int* c1) {
    *c0 = ap_clampi((int)floorf(pos0 / AP_PIXEL_SCALE), 0, max_cells);
    *c1 = pos1 > pos0 ? ap_clampi((int)ceilf(pos1 / AP_PIXEL_SCALE), *c0, max_cells) : *c0;
}

static inline void ap_sparse_boxes(ApPixelCtx c, int boxes[AP_N_BOXES][4], int off[AP_N_BOXES + 1]) {
    ap_cell_span(c.ball[0][0], c.ball[2][1], AP_IMG_H, &boxes[0][0], &boxes[0][1]);
    ap_cell_span(c.ball[1][2], c.ball[1][3], AP_IMG_W, &boxes[0][2], &boxes[0][3]);
    for (int side = 0; side < 2; side++) {
        int* paddle = boxes[1 + side];
        int col0 = AP_PADDLE_COL(side);
        ap_cell_span((float)c.paddle_row0[side], (float)c.paddle_row1[side], AP_IMG_H, &paddle[0], &paddle[1]);
        ap_cell_span((float)col0, (float)(col0 + AP_PADDLE_W), AP_IMG_W, &paddle[2], &paddle[3]);
    }
    off[0] = 0;
    for (int s = 0; s < AP_N_BOXES; s++)
        off[s + 1] = off[s] + (boxes[s][1] - boxes[s][0]) * (boxes[s][3] - boxes[s][2]);
}

static inline int ap_sparse_slot(int boxes[AP_N_BOXES][4], int off[AP_N_BOXES + 1], int m,
                                 int* cell_row, int* cell_col) {
    int s = 0, row0 = boxes[0][0], col0 = boxes[0][2], w = boxes[0][3] - boxes[0][2], m0 = 0;
    for (int b = 1; b < AP_N_BOXES; b++) {
        if (m >= off[b]) {
            s = b;
            row0 = boxes[b][0];
            col0 = boxes[b][2];
            w = boxes[b][3] - boxes[b][2];
            m0 = off[b];
        }
    }
    int cell = m - m0;
    *cell_row = row0 + cell / w;
    *cell_col = col0 + cell % w;
    for (int t = 0; t < AP_N_BOXES - 1; t++)
        if (t < s && *cell_row >= boxes[t][0] && *cell_row < boxes[t][1] &&
            *cell_col >= boxes[t][2] && *cell_col < boxes[t][3])
            return 0;
    return 1;
}

// Precomputed frozen 8x8 2D DCT basis & background tables (initialized once thread-safely)
static pthread_once_t g_ap_dct_once = PTHREAD_ONCE_INIT;
static float g_w_embed[AP_PATCH_SIZE * AP_PATCH_SIZE][AP_EMBED_DIM];
static float g_bg_base[AP_N_PATCHES * AP_EMBED_DIM];
static float g_overlay_delta[2][100][AP_N_PATCHES_W * AP_EMBED_DIM];

static void ap_init_dct_tables(void) {
    const double pi = 3.14159265358979323846;
    float D[AP_PATCH_SIZE][AP_PATCH_SIZE];
    for (int k = 0; k < AP_PATCH_SIZE; k++) {
        double norm = (k == 0) ? sqrt(1.0 / AP_PATCH_SIZE) : sqrt(2.0 / AP_PATCH_SIZE);
        for (int n = 0; n < AP_PATCH_SIZE; n++) {
            D[k][n] = (float)(norm * cos(pi * k * (2.0 * n + 1.0) / (2.0 * AP_PATCH_SIZE)));
        }
    }
    int mode_u[AP_EMBED_DIM], mode_v[AP_EMBED_DIM], m = 0;
    for (int s = 0; s < 2 * AP_PATCH_SIZE && m < AP_EMBED_DIM; s++) {
        for (int u = 0; u < AP_PATCH_SIZE && m < AP_EMBED_DIM; u++) {
            int v = s - u;
            if (v >= 0 && v < AP_PATCH_SIZE) {
                mode_u[m] = u;
                mode_v[m] = v;
                m++;
            }
        }
    }
    for (int r = 0; r < AP_PATCH_SIZE; r++) {
        for (int c = 0; c < AP_PATCH_SIZE; c++) {
            int p_pix = r * AP_PATCH_SIZE + c;
            for (int d = 0; d < AP_EMBED_DIM; d++) {
                g_w_embed[p_pix][d] = D[mode_u[d]][r] * D[mode_v[d]][c];
            }
        }
    }

    memset(g_bg_base, 0, sizeof(g_bg_base));
    ApPixelCtx base_ctx = ap_background_ctx(-1, -1);
    for (int pr = 0; pr < AP_N_PATCHES_H; pr++) {
        for (int pc = 0; pc < AP_N_PATCHES_W; pc++) {
            int patch = pr * AP_N_PATCHES_W + pc;
            for (int ir = 0; ir < AP_PATCH_SIZE; ir++) {
                for (int ic = 0; ic < AP_PATCH_SIZE; ic++) {
                    float val = ap_pixel_at(base_ctx, pr * AP_PATCH_SIZE + ir, pc * AP_PATCH_SIZE + ic);
                    const float* w = g_w_embed[ir * AP_PATCH_SIZE + ic];
                    for (int d = 0; d < AP_EMBED_DIM; d++) g_bg_base[patch * AP_EMBED_DIM + d] += val * w[d];
                }
            }
        }
    }

    // Score digits only occupy rows 1..20 -> pixel_scale=4 cells 0..5 -> patch row pr=0 exclusively.
    memset(g_overlay_delta, 0, sizeof(g_overlay_delta));
    for (int side = 0; side < 2; side++) {
        for (int score = 0; score < 100; score++) {
            ApPixelCtx ov_ctx = ap_background_ctx(side == 0 ? score : -1, side == 1 ? score : -1);
            for (int pc = 0; pc < AP_N_PATCHES_W; pc++) {
                for (int ir = 0; ir < AP_PATCH_SIZE; ir++) {
                    for (int ic = 0; ic < AP_PATCH_SIZE; ic++) {
                        int cell_col = pc * AP_PATCH_SIZE + ic;
                        float delta = ap_pixel_at(ov_ctx, ir, cell_col) - ap_pixel_at(base_ctx, ir, cell_col);
                        if (delta == 0.0f) continue;
                        const float* w = g_w_embed[ir * AP_PATCH_SIZE + ic];
                        for (int d = 0; d < AP_EMBED_DIM; d++)
                            g_overlay_delta[side][score][pc * AP_EMBED_DIM + d] += delta * w[d];
                    }
                }
            }
        }
    }
}

static inline float ap_sparse_delta(const ApPixelCtx* c, const int ball_box[4], int cell_row, int cell_col) {
    // Exact algebraic cancellation of ap_pixel_at(c) - ap_pixel_at(bg_ctx):
    // field, walls, residue, and score digits cancel identically.
    // Grayscale constants: FIELD=88.067, WHITE=236.0, LEFT=152.455, RIGHT=147.926
    static const float K_LEFT = ((0.299f * 213.0f + 0.587f * 130.0f + 0.114f * 74.0f) -
                                 (0.299f * 144.0f + 0.587f * 72.0f + 0.114f * 17.0f)) / 127.5f;
    static const float K_RIGHT = ((0.299f * 92.0f + 0.587f * 186.0f + 0.114f * 92.0f) -
                                  (0.299f * 144.0f + 0.587f * 72.0f + 0.114f * 17.0f)) / 127.5f;
    static const float K_WHITE = (236.0f - (0.299f * 144.0f + 0.587f * 72.0f + 0.114f * 17.0f)) / 127.5f;

    const bool in_ball = cell_row >= ball_box[0] && cell_row < ball_box[1] &&
                         cell_col >= ball_box[2] && cell_col < ball_box[3];
    float delta = 0.0f;
    if (cell_col == (AP_PADDLE_COL_LEFT / AP_PIXEL_SCALE)) {
        float row0 = (float)c->paddle_row0[0], row1 = (float)c->paddle_row1[0];
        float cov = ap_coverage(row0, row1, (float)AP_PADDLE_COL_LEFT, (float)(AP_PADDLE_COL_LEFT + AP_PADDLE_W),
                                cell_row, cell_col);
        if (in_ball && cov > 0.0f) {
            for (int p = 0; p < 3; p++)
                cov -= ap_coverage(fmaxf(row0, c->ball[p][0]), fminf(row1, c->ball[p][1]),
                                   fmaxf((float)AP_PADDLE_COL_LEFT, c->ball[p][2]),
                                   fminf((float)(AP_PADDLE_COL_LEFT + AP_PADDLE_W), c->ball[p][3]),
                                   cell_row, cell_col);
        }
        delta += K_LEFT * cov;
    } else if (cell_col == (AP_PADDLE_COL_RIGHT / AP_PIXEL_SCALE)) {
        float row0 = (float)c->paddle_row0[1], row1 = (float)c->paddle_row1[1];
        float cov = ap_coverage(row0, row1, (float)AP_PADDLE_COL_RIGHT, (float)(AP_PADDLE_COL_RIGHT + AP_PADDLE_W),
                                cell_row, cell_col);
        if (in_ball && cov > 0.0f) {
            for (int p = 0; p < 3; p++)
                cov -= ap_coverage(fmaxf(row0, c->ball[p][0]), fminf(row1, c->ball[p][1]),
                                   fmaxf((float)AP_PADDLE_COL_RIGHT, c->ball[p][2]),
                                   fminf((float)(AP_PADDLE_COL_RIGHT + AP_PADDLE_W), c->ball[p][3]),
                                   cell_row, cell_col);
        }
        delta += K_RIGHT * cov;
    }
    if (in_ball) {
        float white_cov = 0.0f;
        for (int p = 0; p < 3; p++)
            white_cov += ap_coverage(c->ball[p][0], c->ball[p][1], c->ball[p][2], c->ball[p][3], cell_row, cell_col);
        delta += K_WHITE * white_cov;
    }
    return delta;
}

static void ap_embed_frame(const ApObsRam* obs_ram, float out[AP_N_PATCHES][AP_EMBED_DIM]) {
    memcpy(out, g_bg_base, sizeof(g_bg_base));
    int s0 = ap_clampi(obs_ram->score[0], 0, 99);
    int s1 = ap_clampi(obs_ram->score[1], 0, 99);
    const float* ov0 = g_overlay_delta[0][s0];
    const float* ov1 = g_overlay_delta[1][s1];
    float* flat = &out[0][0];
    for (int k = 0; k < AP_N_PATCHES_W * AP_EMBED_DIM; k++) flat[k] += ov0[k] + ov1[k];

    ApPixelCtx c = ap_pixel_ctx(obs_ram);
    int boxes[AP_N_BOXES][4], off[AP_N_BOXES + 1];
    ap_sparse_boxes(c, boxes, off);
    for (int m = 0; m < off[AP_N_BOXES]; m++) {
        int cell_row, cell_col;
        if (!ap_sparse_slot(boxes, off, m, &cell_row, &cell_col)) continue;
        if (cell_row >= AP_N_PATCHES_H * AP_PATCH_SIZE || cell_col >= AP_N_PATCHES_W * AP_PATCH_SIZE) continue;
        float delta = ap_sparse_delta(&c, boxes[0], cell_row, cell_col);
        if (delta == 0.0f) continue;
        int pr = cell_row >> 3, ir = cell_row & 7;
        int pc = cell_col >> 3, ic = cell_col & 7;
        int patch = pr * AP_N_PATCHES_W + pc;
        const float* w = g_w_embed[ir * AP_PATCH_SIZE + ic];
        float* dst = out[patch];
        for (int d = 0; d < AP_EMBED_DIM; d++) dst[d] += delta * w[d];
    }
}

static void ap_embed_frame_diff2(const ApObsRam* obs_ram, float out[AP_N_PATCHES][AP_EMBED_DIFF_DIM]) {
    for (int p = 0; p < AP_N_PATCHES; p++)
        for (int d = 0; d < AP_EMBED_DIFF_DIM; d++) out[p][d] = g_bg_base[p * AP_EMBED_DIM + d];
    int s0 = ap_clampi(obs_ram->score[0], 0, 99);
    int s1 = ap_clampi(obs_ram->score[1], 0, 99);
    const float* ov0 = g_overlay_delta[0][s0];
    const float* ov1 = g_overlay_delta[1][s1];
    for (int pc = 0; pc < AP_N_PATCHES_W; pc++)
        for (int d = 0; d < AP_EMBED_DIFF_DIM; d++)
            out[pc][d] += ov0[pc * AP_EMBED_DIM + d] + ov1[pc * AP_EMBED_DIM + d];

    ApPixelCtx c = ap_pixel_ctx(obs_ram);
    int boxes[AP_N_BOXES][4], off[AP_N_BOXES + 1];
    ap_sparse_boxes(c, boxes, off);
    for (int m = 0; m < off[AP_N_BOXES]; m++) {
        int cell_row, cell_col;
        if (!ap_sparse_slot(boxes, off, m, &cell_row, &cell_col)) continue;
        if (cell_row >= AP_N_PATCHES_H * AP_PATCH_SIZE || cell_col >= AP_N_PATCHES_W * AP_PATCH_SIZE) continue;
        float delta = ap_sparse_delta(&c, boxes[0], cell_row, cell_col);
        if (delta == 0.0f) continue;
        int pr = cell_row >> 3, ir = cell_row & 7;
        int pc = cell_col >> 3, ic = cell_col & 7;
        int patch = pr * AP_N_PATCHES_W + pc;
        const float* w = g_w_embed[ir * AP_PATCH_SIZE + ic];
        for (int d = 0; d < AP_EMBED_DIFF_DIM; d++) out[patch][d] += delta * w[d];
    }
}

static void ap_observe(Env* e) {
    float cur[AP_N_PATCHES][AP_EMBED_DIM];
    ap_embed_frame(&e->ram.obs, cur);
    float* obs = e->io.obs;
#if AP_N_FRAMES > 1
    float prev[AP_N_PATCHES][AP_EMBED_DIFF_DIM];
    ap_embed_frame_diff2(&e->prev_obs, prev);
    for (int p = 0; p < AP_N_PATCHES; p++) {
        float* dst = obs + p * AP_PATCH_OUT;
        for (int d = 0; d < AP_EMBED_DIM; d++) dst[d] = cur[p][d];
        for (int d = 0; d < AP_EMBED_DIFF_DIM; d++) dst[AP_EMBED_DIM + d] = cur[p][d] - prev[p][d];
    }
#else
    memcpy(obs, cur, sizeof(cur));
#endif
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    pthread_once(&g_ap_dct_once, ap_init_dct_tables);
    EnvIO io = e->io;
    memset(e, 0, sizeof(*e));
    e->io = io;
    e->frameskip = cfg_int(cfg, "env.frameskip");
    e->repeat_action_probability = cfg_float(cfg, "env.repeat_action_probability");
    e->win_score = cfg_int(cfg, "env.win_score");
    e->max_steps = cfg_int(cfg, "env.max_steps");
    e->rng = seed ? seed : 1u;
}

void env_reset(Env* e) {
    ap_reset_game(&e->ram);
    e->prev_obs = e->ram.obs;
    e->step = 0;
    e->ep_return = 0.0f;
    ap_observe(e);
}

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->prev_obs = e->ram.obs;
    int act = *e->io.action;
    float r_seed = ap_randf(&e->rng);
    float rew = 0.0f;
    int game_over = 0;
    int* score = e->ram.obs.score;
    for (int i = 0; i < e->frameskip && !game_over; i++) {
        if (ap_tick_rand(r_seed, i + 1) >= e->repeat_action_probability)
            e->ram.last_applied_action = act;
        rew += ap_tick(&e->ram, e->ram.last_applied_action);
        game_over = ap_maxi(score[0], score[1]) >= e->win_score;
    }
    *e->io.reward = rew;
    e->ep_return += rew;
    e->step += 1;

    bool trunc = !game_over && (e->step >= e->max_steps);
    if (game_over || trunc) {
        *e->io.done = game_over ? 1 : 0;
        *e->io.trunc = trunc ? 1 : 0;
        double ep_score = (double)(score[1] - score[0]);
        env_episode_end(&e->log, (double)e->ep_return, (double)e->step, ep_score);
        double stats[ENV_STATS_N] = {
            score[1] > score[0] ? 1.0 : 0.0,
            (double)score[1],
            (double)score[0],
        };
        env_episode_stats(&e->log, stats, ENV_STATS_N);
        ap_reset_game(&e->ram);
        e->prev_obs = e->ram.obs;
        e->step = 0;
        e->ep_return = 0.0f;
    }
    ap_observe(e);
}

void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1u; }
void env_free(Env* e) { (void)e; }

#ifdef ROE_RAYLIB
#define ENV_RENDER 1
#define ENV_RENDER_FPS 20

static void env_render_init(void) {
    rl::SetTraceLogLevel(rl::LOG_WARNING);
    rl::InitWindow(840, 560, "Atari Pong (ALE/Pong-v5 ROM) — RoeLib");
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
    const int court_x = 24, court_y = 56, scale_x = 3, scale_y = 2;  // 480x420 + margin
    const int court_w = AP_FRAME_W * scale_x, court_h = AP_FRAME_H * scale_y;
    const int panel_x = court_x + court_w + 28;

    BeginDrawing();
    ClearBackground(Color{14, 16, 20, 255});
    DrawText("ATARI PONG (ALE ROM)", court_x, 18, 22, Color{240, 246, 252, 255});
    DrawText(subtitle, court_x + 280, 23, 14, Color{139, 148, 158, 255});

    // Atari 2600 field & walls
    ApPixelCtx ctx = ap_pixel_ctx(&e->ram.obs);
    DrawRectangle(court_x, court_y, court_w, court_h, Color{144, 72, 17, 255});
    DrawRectangle(court_x, court_y + AP_TOP_WALL_ROW * scale_y, court_w,
                  (AP_FIELD_ROW0 - AP_TOP_WALL_ROW) * scale_y, Color{236, 236, 236, 255});
    DrawRectangle(court_x, court_y + AP_FIELD_ROW1 * scale_y, court_w,
                  (AP_FRAME_H - AP_FIELD_ROW1) * scale_y, Color{236, 236, 236, 255});

    // Score digits (exact ROM glyphs)
    for (int side = 0; side < 2; side++) {
        Color col = side == 0 ? Color{213, 130, 74, 255} : Color{92, 186, 92, 255};
        int sc = e->ram.obs.score[side];
        for (int i = 0; i < AP_DIGIT_H; i++) {
            for (int j = 0; j < AP_DIGIT_W; j++) {
                if (sc >= 10 && ap_digit_pixel(sc / 10, i, j))
                    DrawRectangle(court_x + (AP_SCORE_COL(side) + j * AP_DIGIT_SCALE) * scale_x,
                                  court_y + (AP_SCORE_ROW + i * AP_DIGIT_SCALE) * scale_y,
                                  AP_DIGIT_SCALE * scale_x, AP_DIGIT_SCALE * scale_y, col);
                if (ap_digit_pixel(sc % 10, i, j))
                    DrawRectangle(court_x + (AP_SCORE_COL(side) + AP_SCORE_ONES_DX + j * AP_DIGIT_SCALE) * scale_x,
                                  court_y + (AP_SCORE_ROW + i * AP_DIGIT_SCALE) * scale_y,
                                  AP_DIGIT_SCALE * scale_x, AP_DIGIT_SCALE * scale_y, col);
            }
        }
    }

    // Paddles
    DrawRectangle(court_x + AP_PADDLE_COL_LEFT * scale_x, court_y + ctx.paddle_row0[0] * scale_y,
                  AP_PADDLE_W * scale_x, (ctx.paddle_row1[0] - ctx.paddle_row0[0]) * scale_y,
                  Color{213, 130, 74, 255});
    DrawRectangle(court_x + AP_PADDLE_COL_RIGHT * scale_x, court_y + ctx.paddle_row0[1] * scale_y,
                  AP_PADDLE_W * scale_x, (ctx.paddle_row1[1] - ctx.paddle_row0[1]) * scale_y,
                  Color{92, 186, 92, 255});

    // Ball
    for (int p = 0; p < 3; p++) {
        float h = ctx.ball[p][1] - ctx.ball[p][0], w = ctx.ball[p][3] - ctx.ball[p][2];
        if (h > 0.0f && w > 0.0f)
            DrawRectangle(court_x + (int)(ctx.ball[p][2] * scale_x), court_y + (int)(ctx.ball[p][0] * scale_y),
                          (int)ceilf(w * scale_x), (int)ceilf(h * scale_y), Color{236, 236, 236, 255});
    }

    // Side panel: 52x40 grayscale input before 8x8 DCT PatchEmbed
    DrawText("DOWN-SAMPLED 52x40 INPUT", panel_x, court_y, 15, Color{200, 210, 224, 255});
    const int ds = 5;
    const int pv_y = court_y + 24;
    for (int r = 0; r < AP_IMG_H; r++) {
        for (int c = 0; c < AP_IMG_W; c++) {
            float v = (ap_pixel_at(ctx, r, c) + 1.0f) * 127.5f;
            unsigned char g = (unsigned char)ap_clampi((int)lroundf(v), 0, 255);
            DrawRectangle(panel_x + c * ds, pv_y + r * ds, ds, ds, Color{g, g, g, 255});
        }
    }
    DrawRectangleLines(panel_x, pv_y, AP_IMG_W * ds, AP_IMG_H * ds, Color{64, 76, 94, 255});
    // Mark 6x5 DCT patch grid boundary (top 48x40)
    DrawRectangleLines(panel_x, pv_y, AP_N_PATCHES_W * AP_PATCH_SIZE * ds,
                       AP_N_PATCHES_H * AP_PATCH_SIZE * ds, Color{92, 186, 92, 160});

    int ty = pv_y + AP_IMG_H * ds + 16;
    DrawText(TextFormat("Score: %d - %d  (Ep %d)", e->ram.obs.score[0], e->ram.obs.score[1], episode),
             panel_x, ty, 16, Color{230, 238, 242, 255});
    DrawText(TextFormat("Step: %d   Return: %.1f", e->step, e->ep_return),
             panel_x, ty + 24, 15, Color{230, 238, 242, 255});
    DrawText(TextFormat("Action: %s (%+.1f)",
                        (last_action >= 0 && last_action < ENV_NUM_ACTIONS) ? ACT_NAMES[last_action] : "-",
                        last_reward),
             panel_x, ty + 48, 15, Color{92, 186, 92, 255});
    DrawText("Eval: Space pause, . step, [/] fps, R reset", panel_x, ty + 84, 12, Color{139, 148, 158, 255});
    DrawText("Play: W/S or Up/Down", panel_x, ty + 102, 12, Color{139, 148, 158, 255});

    EndDrawing();
}
#endif
