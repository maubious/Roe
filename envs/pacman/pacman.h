// Ported from PufferLib (MIT, (c) PufferAI).
#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define PM_NUM_GHOSTS 4
#define PM_NUM_DOTS 240
#define PM_NUM_POWERUPS 4
#define PM_NUM_PICKUPS (PM_NUM_DOTS + PM_NUM_POWERUPS)
#define PM_PLAYER_OBS 11
#define PM_GHOST_OBS 9
#define PM_MAX_STEPS 10000
#define PM_MAP_HEIGHT 31
#define PM_MAP_WIDTH 28

#define ENV_OBS_SIZE (PM_PLAYER_OBS + PM_GHOST_OBS * PM_NUM_GHOSTS + PM_NUM_PICKUPS)  // 291
#define ENV_NUM_ACTIONS 4

#define PM_DOWN 0
#define PM_UP 1
#define PM_RIGHT 2
#define PM_LEFT 3

#define PM_PINKY_TARGET_LEAD 4
#define PM_INKY_TARGET_LEAD 2
#define PM_CLYDE_TARGET_RADIUS 8

#define PM_WALL '#'
#define PM_DOT '.'
#define PM_POWER 'x'
#define PM_PLAYER 'p'
#define PM_EMPTY ' '

static const char pm_original_map[PM_MAP_HEIGHT][PM_MAP_WIDTH + 1] = {
    "############################",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#x####.#####.##.#####.####x#",
    "#.####.#####.##.#####.####.#",
    "#..........................#",
    "#.####.##.########.##.####.#",
    "#.####.##.########.##.####.#",
    "#......##....##....##......#",
    "######.##### ## #####.######",
    "######.##### ## #####.######",
    "######.##   1234   ##.######",
    "######.## ######## ##.######",
    "######.## ######## ##.######",
    "      .   ########   .      ",
    "######.## ######## ##.######",
    "######.## ######## ##.######",
    "######.##          ##.######",
    "######.## ######## ##.######",
    "######.## ######## ##.######",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#x..##.......p .......##..x#",
    "###.##.##.########.##.##.###",
    "###.##.##.########.##.##.###",
    "#......##....##....##......#",
    "#.##########.##.##########.#",
    "#.##########.##.##########.#",
    "#..........................#",
    "############################",
};

typedef struct PmPos {
    int x, y;
} PmPos;

#define PM_PINKY 0
#define PM_BLINKY 1
#define PM_INKY 2
#define PM_CLYDE 3
static const PmPos PM_GHOST_CORNERS[PM_NUM_GHOSTS] = {
    {3, -3}, {PM_MAP_WIDTH - 4, -3}, {PM_MAP_WIDTH - 1, PM_MAP_HEIGHT}, {0, PM_MAP_HEIGHT}};
static const char PM_GHOST_TILES[PM_NUM_GHOSTS] = {'3', '2', '1', '4'};

typedef struct PmGhost {
    PmPos spawn_pos, pos, target;
    int direction;
    int start_timeout;  // randomized delay before moving
    bool frightened;
    bool return_to_spawn;
    bool half_move;
} PmGhost;

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    bool randomize_starting_position;
    int min_start_timeout, max_start_timeout;
    int frightened_time;
    int max_mode_changes;
    int scatter_mode_length, chase_mode_length;

    int step_count;
    int score;
    float episode_return;

    char game_map[PM_MAP_HEIGHT * PM_MAP_WIDTH];
    float pickup_obs[PM_NUM_PICKUPS];
    short pickup_index[PM_MAP_HEIGHT * PM_MAP_WIDTH];  // tile -> pickup_obs slot, -1 none
    int remaining_pickups;
    PmPos possible_spawn_pos[PM_NUM_DOTS];

    PmPos player_spawn_pos, player_pos;
    int player_direction;
    bool reverse_directions;
    bool scatter_mode;
    int mode_time_left;
    int mode_changes;
    int frightened_time_left;
    bool player_caught;

    PmGhost ghosts[PM_NUM_GHOSTS];
    unsigned int rng;
} Env;

static inline int pm_reverse(int d) { return d ^ 1; }
static inline bool pm_pos_equal(PmPos a, PmPos b) { return a.x == b.x && a.y == b.y; }
static inline int pm_dist2(PmPos a, PmPos b) {
    int dx = a.x - b.x, dy = a.y - b.y;
    return dx * dx + dy * dy;
}
static inline PmPos pm_move(PmPos p, int d, int dist) {
    switch (d) {
    case PM_UP: p.y -= dist; break;
    case PM_DOWN: p.y += dist; break;
    case PM_LEFT: p.x -= dist; break;
    case PM_RIGHT: p.x += dist; break;
    }
    return p;
}
static inline PmPos pm_move_wrapped(PmPos p, int d, int dist) {
    p = pm_move(p, d, dist);
    if (p.x < 0) p.x = PM_MAP_WIDTH - 1;
    else if (p.x >= PM_MAP_WIDTH) p.x = 0;
    return p;
}
static inline char* pm_tile(Env* env, PmPos p) { return &env->game_map[p.y * PM_MAP_WIDTH + p.x]; }
static inline bool pm_can_move(Env* env, PmPos p, int d) {
    return *pm_tile(env, pm_move_wrapped(p, d, 1)) != PM_WALL;
}
static inline int pm_rand_range(Env* env, int lo, int hi) {
    return lo == hi ? lo : lo + (int)(rand_r(&env->rng) % (unsigned)(hi - lo));
}

static void pm_observe(Env* env) {
    float* obs = env->io.obs;
    obs[0] = env->player_pos.x * (1.0f / PM_MAP_WIDTH);
    obs[1] = env->player_pos.y * (1.0f / PM_MAP_HEIGHT);
    obs[2] = env->player_direction == PM_UP;
    obs[3] = env->player_direction == PM_DOWN;
    obs[4] = env->player_direction == PM_LEFT;
    obs[5] = env->player_direction == PM_RIGHT;
    obs[6] = pm_can_move(env, env->player_pos, PM_UP);
    obs[7] = pm_can_move(env, env->player_pos, PM_DOWN);
    obs[8] = pm_can_move(env, env->player_pos, PM_LEFT);
    obs[9] = pm_can_move(env, env->player_pos, PM_RIGHT);
    obs[10] = env->frightened_time_left / (float)env->frightened_time;
    for (int i = 0; i < PM_NUM_GHOSTS; i++) {
        PmGhost* g = &env->ghosts[i];
        float* o = obs + PM_PLAYER_OBS + i * PM_GHOST_OBS;
        o[0] = g->pos.x * (1.0f / PM_MAP_WIDTH);
        o[1] = g->pos.y * (1.0f / PM_MAP_HEIGHT);
        o[2] = g->direction == PM_UP;
        o[3] = g->direction == PM_DOWN;
        o[4] = g->direction == PM_LEFT;
        o[5] = g->direction == PM_RIGHT;
        o[6] = !g->frightened && !g->return_to_spawn;
        o[7] = g->frightened;
        o[8] = g->return_to_spawn;
    }
    memcpy(obs + PM_PLAYER_OBS + PM_NUM_GHOSTS * PM_GHOST_OBS, env->pickup_obs,
           sizeof(float) * PM_NUM_PICKUPS);
}

static void pm_reset_round(Env* env) {
    env->scatter_mode = false;
    env->mode_time_left = 0;
    env->mode_changes = 0;
    env->frightened_time_left = 0;
    env->step_count = 0;
    env->remaining_pickups = PM_NUM_PICKUPS;
    for (int i = 0; i < PM_NUM_PICKUPS; i++) env->pickup_obs[i] = 1.0f;
    for (int i = 0; i < PM_NUM_GHOSTS; i++) {
        PmGhost* g = &env->ghosts[i];
        g->pos = g->spawn_pos;
        g->direction = PM_UP;
        g->start_timeout = pm_rand_range(env, env->min_start_timeout, env->max_start_timeout);
        g->frightened = false;
        g->return_to_spawn = false;
        g->half_move = false;
    }
    for (int y = 0; y < PM_MAP_HEIGHT; y++)
        for (int x = 0; x < PM_MAP_WIDTH; x++)
            env->game_map[y * PM_MAP_WIDTH + x] = pm_original_map[y][x];
    if (env->randomize_starting_position)
        env->player_pos = env->possible_spawn_pos[rand_r(&env->rng) % PM_NUM_DOTS];
    else
        env->player_pos = env->player_spawn_pos;
    env->player_direction = PM_RIGHT;
}

static void pm_set_frightened(Env* env) {
    env->frightened_time_left = env->frightened_time;
    env->reverse_directions = true;
    for (int i = 0; i < PM_NUM_GHOSTS; i++) env->ghosts[i].frightened = !env->ghosts[i].return_to_spawn;
}

static void pm_player_move(Env* env, int action) {
    PmPos np = pm_move_wrapped(env->player_pos, action, 1);
    char* t = pm_tile(env, np);
    // an action into a wall keeps the current direction
    if (*t == PM_WALL) {
        np = pm_move_wrapped(env->player_pos, env->player_direction, 1);
        t = pm_tile(env, np);
    } else {
        env->player_direction = action;
    }
    if (*t != PM_WALL) {
        env->player_pos = np;
        if (*t == PM_POWER) pm_set_frightened(env);
        if (*t == PM_DOT || *t == PM_POWER) {
            env->score += 1;
            *env->io.reward += 1.0f;
            env->remaining_pickups--;
            *t = PM_EMPTY;
            int k = env->pickup_index[np.y * PM_MAP_WIDTH + np.x];
            if (k >= 0) env->pickup_obs[k] = 0.0f;
        }
    }
}

static int pm_ghost_direction(Env* env, PmGhost* g) {
    int dirs[4], dist[4], n = 0;
    if (env->reverse_directions && !g->return_to_spawn) return pm_reverse(g->direction);
    int rev = pm_reverse(g->direction);
    for (int i = 0; i < 4; i++)
        if (i != rev && pm_can_move(env, g->pos, i)) dirs[n++] = i;
    if (n == 1) return dirs[0];
    if (g->frightened) return dirs[rand_r(&env->rng) % n];
    for (int i = 0; i < n; i++) dist[i] = pm_dist2(pm_move(g->pos, dirs[i], 1), g->target);
    int best = 0;
    for (int i = 1; i < n; i++)
        if (dist[i] < dist[best]) best = i;
    return dirs[best];
}

static void pm_set_chase_targets(Env* env) {
    PmGhost* g = env->ghosts;
    g[PM_PINKY].target = pm_move(env->player_pos, env->player_direction, PM_PINKY_TARGET_LEAD);
    g[PM_BLINKY].target = env->player_pos;
    PmPos mid = pm_move(env->player_pos, env->player_direction, PM_INKY_TARGET_LEAD);
    g[PM_INKY].target.x = 2 * mid.x - g[PM_BLINKY].pos.x;
    g[PM_INKY].target.y = 2 * mid.y - g[PM_BLINKY].pos.y;
    if (pm_dist2(env->player_pos, g[PM_CLYDE].pos) > PM_CLYDE_TARGET_RADIUS * PM_CLYDE_TARGET_RADIUS)
        g[PM_CLYDE].target = env->player_pos;
    else
        g[PM_CLYDE].target = PM_GHOST_CORNERS[PM_CLYDE];
}

static inline bool pm_collision(PmPos a, PmPos b) {
    return (a.x >= b.x - 1 && a.x <= b.x + 1 && a.y == b.y) ||
           (a.y >= b.y - 1 && a.y <= b.y + 1 && a.x == b.x);
}

static void pm_ghost_move(Env* env, PmGhost* g) {
    --g->start_timeout;
    if (g->frightened && g->half_move) {
        g->half_move = false;
    } else {
        g->half_move = true;
        if (g->return_to_spawn) g->target = g->spawn_pos;
        g->direction = pm_ghost_direction(env, g);
        if (g->start_timeout < 0) {
            PmPos np = pm_move_wrapped(g->pos, g->direction, 1);
            if (*pm_tile(env, np) != PM_WALL) g->pos = np;
        }
    }
    if (g->return_to_spawn) {
        if (pm_pos_equal(g->pos, g->spawn_pos)) g->return_to_spawn = false;
    } else if (pm_collision(g->pos, env->player_pos)) {
        if (g->frightened) {
            g->frightened = false;
            g->half_move = false;
            g->return_to_spawn = true;
            *env->io.reward += 1.0f;
        } else {
            env->player_caught = true;
        }
    }
}

static void pm_check_mode_change(Env* env) {
    if (env->mode_changes > env->max_mode_changes && !env->scatter_mode) return;
    if (--env->mode_time_left <= 0) {
        env->scatter_mode = !env->scatter_mode;
        env->reverse_directions = true;
        env->mode_changes++;
        env->mode_time_left = env->scatter_mode ? env->scatter_mode_length : env->chase_mode_length;
    }
}

void env_init(Env* env, const Config* cfg, uint32_t seed) {
    env->randomize_starting_position = cfg_int(cfg, "env.randomize_starting_position");
    env->min_start_timeout = cfg_int(cfg, "env.min_start_timeout");
    env->max_start_timeout = cfg_int(cfg, "env.max_start_timeout");
    env->frightened_time = cfg_int(cfg, "env.frightened_time");
    env->max_mode_changes = cfg_int(cfg, "env.max_mode_changes");
    env->scatter_mode_length = cfg_int(cfg, "env.scatter_mode_length");
    env->chase_mode_length = cfg_int(cfg, "env.chase_mode_length");
    env->rng = seed ? seed : 1;
    int dots = 0, slot = 0;
    for (int y = 0; y < PM_MAP_HEIGHT; y++)
        for (int x = 0; x < PM_MAP_WIDTH; x++) {
            char t = pm_original_map[y][x];
            int i = y * PM_MAP_WIDTH + x;
            env->game_map[i] = t;
            env->pickup_index[i] = -1;
            if (t == PM_DOT) env->possible_spawn_pos[dots++] = (PmPos){x, y};
            if (t == PM_DOT || t == PM_POWER) env->pickup_index[i] = (short)slot++;
            if (t == PM_PLAYER) env->player_spawn_pos = (PmPos){x, y};
            for (int g = 0; g < PM_NUM_GHOSTS; g++)
                if (t == PM_GHOST_TILES[g]) env->ghosts[g].spawn_pos = (PmPos){x, y};
        }
    assert(dots == PM_NUM_DOTS && slot == PM_NUM_PICKUPS);
}

void env_reset(Env* env) {
    env->score = 0;
    env->episode_return = 0.0f;
    pm_reset_round(env);
    pm_observe(env);
}

void env_step(Env* env) {
    *env->io.done = 0;
    *env->io.trunc = 0;
    *env->io.reward = 0.0f;
    int action = *env->io.action;
    env->step_count += 1;
    env->reverse_directions = false;
    env->player_caught = false;
    if (env->frightened_time_left > 0) {
        env->frightened_time_left--;
    } else {
        for (int i = 0; i < PM_NUM_GHOSTS; i++) {
            env->ghosts[i].frightened = false;
            env->ghosts[i].half_move = false;
        }
    }
    pm_check_mode_change(env);
    if (env->scatter_mode)
        for (int i = 0; i < PM_NUM_GHOSTS; i++) env->ghosts[i].target = PM_GHOST_CORNERS[i];
    else
        pm_set_chase_targets(env);
    pm_player_move(env, action);
    for (int i = 0; i < PM_NUM_GHOSTS; i++) pm_ghost_move(env, &env->ghosts[i]);
    env->episode_return += *env->io.reward;
    bool terminal = env->player_caught || env->remaining_pickups <= 0;
    bool limit = !terminal && env->step_count >= PM_MAX_STEPS;
    if (terminal || limit) {
        env_episode_end(&env->log, env->episode_return, env->step_count, env->score);
        *env->io.done = terminal;
        *env->io.trunc = limit;
        env_reset(env);
    } else {
        pm_observe(env);
    }
}

#define ENV_STOCHASTIC 1
void env_reseed(Env* env, uint32_t seed) { env->rng = seed ? seed : 1; }
void env_free(Env* env) { (void)env; }

// Behaviour diagnostic (eval.dump): death = caught (clearing the board
// also ends the episode but is not a death); per-state features for the dump.
#define ENV_DIAG 1
#define ENV_DIAG_N 12
static const char* env_diag_names[ENV_DIAG_N] = {
    "t", "scatter", "mode_changes", "fright_left", "remaining", "px", "py",
    "near_ghost_d", "near_ghost_id", "active_within5", "start_wait", "ghosts_home"};
static int env_diag_death(const Env* e) { return e->player_caught; }
static void env_diag(const Env* e, float* f) {
    int best = 1 << 20, bid = -1, n5 = 0, wait = 0, home = 0;
    for (int i = 0; i < PM_NUM_GHOSTS; i++) {
        const PmGhost* g = &e->ghosts[i];
        if (g->start_timeout >= 0) wait++;
        if (pm_pos_equal(g->pos, g->spawn_pos)) home++;
        if (g->frightened || g->return_to_spawn) continue;
        int dx = abs(g->pos.x - e->player_pos.x), dy = abs(g->pos.y - e->player_pos.y);
        if (PM_MAP_WIDTH - dx < dx) dx = PM_MAP_WIDTH - dx;  // tunnel wrap
        int d = dx + dy;
        if (d <= 5) n5++;
        if (d < best) best = d, bid = i;
    }
    float v[ENV_DIAG_N] = {(float)e->step_count, (float)e->scatter_mode, (float)e->mode_changes,
                           (float)e->frightened_time_left, (float)e->remaining_pickups,
                           (float)e->player_pos.x, (float)e->player_pos.y, (float)(bid < 0 ? -1 : best),
                           (float)bid, (float)n5, (float)wait, (float)home};
    memcpy(f, v, sizeof(v));
}
