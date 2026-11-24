// Sling — continuous 2D orbital tether salvage.
#pragma once

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"

#define NUM_PYLONS 3
#define MAX_CARGO 8
#define SUBSTEPS 4

#define ENV_OBS_SIZE (12 + 4 + NUM_PYLONS * 5 + MAX_CARGO * 12)  // 127
#define ENV_NUM_ACTIONS 14

#define CARGO_BOULDER 0
#define CARGO_GEODE 1
#define CARGO_SHARD 2

#define TETHER_NONE 0
#define TETHER_CARGO 1
#define TETHER_PYLON 2

#define ACT_COAST 0
#define ACT_RELEASE 9
#define ACT_LATCH_CARGO 10
#define ACT_LATCH_PYLON 11
#define ACT_REEL_IN 12
#define ACT_REEL_OUT 13

#define PI_F 3.14159265358979323846f

typedef struct Cargo {
    int active;
    int type;
    float x, y, vx, vy;
    float mass, radius;
} Cargo;

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    // config
    int horizon, init_boulders, init_geodes;
    float arena_r, core_r, goal_r, goal_orbit_r, goal_omega_mag;
    float hook_r, tether_min_l, reel_speed;
    float ship_thrust, grav_mu, grav_eps2, crack_impulse, dt;
    float boulder_reward, shard_reward, crack_reward;
    float swallow_penalty, ship_loss_penalty, thrust_cost;
    // ship & tether
    float sx, sy, svx, svy;
    int tether_kind, tether_idx;
    float tether_len, tether_tension;
    // world objects
    float goal_angle, goal_omega;
    float px[NUM_PYLONS], py[NUM_PYLONS];
    Cargo cargo[MAX_CARGO];
    // episode accounting
    int t, collected_boulders, collected_shards, cracked_geodes, swallowed_cargo;
    float ep_return, ep_score;
    int ship_dead;  // survives auto-reset for env_diag_death
    unsigned int rng;
} Env;

static float collide_circles(float* ax, float* ay, float* avx, float* avy, float wa, float ra,
                             float* bx, float* by, float* bvx, float* bvy, float wb, float rb,
                             float restitution, float* out_tx, float* out_ty) {
    float dx = *bx - *ax, dy = *by - *ay;
    float min_d = ra + rb;
    float d2 = dx * dx + dy * dy;
    if (d2 >= min_d * min_d) return 0.0f;
    float d = sqrtf(d2);
    float nx = d > 1e-6f ? dx / d : 1.0f;
    float ny = d > 1e-6f ? dy / d : 0.0f;
    float wsum = wa + wb;
    assert(wsum > 0.0f);
    float pen = (min_d - d) / wsum;
    *ax -= wa * pen * nx;
    *ay -= wa * pen * ny;
    *bx += wb * pen * nx;
    *by += wb * pen * ny;

    float rvx = *bvx - *avx, rvy = *bvy - *avy;
    float vn = rvx * nx + rvy * ny;
    if (vn >= 0.0f) return 0.0f;
    float imp = -(1.0f + restitution) * vn / wsum;
    *avx -= wa * imp * nx;
    *avy -= wa * imp * ny;
    *bvx += wb * imp * nx;
    *bvy += wb * imp * ny;
    if (out_tx) *out_tx = -ny;
    if (out_ty) *out_ty = nx;
    return imp;
}

static void observe(Env* e) {
    float* o = e->io.obs;
    const float inv_r = 1.0f / e->arena_r;
    const float inv_v = 1.0f / 10.0f;
    const float inv_h = 1.0f / e->hook_r;

    int active_n = 0;
    for (int i = 0; i < MAX_CARGO; i++) active_n += e->cargo[i].active;

    float tdx = 0.0f, tdy = 0.0f;
    if (e->tether_kind == TETHER_CARGO) {
        tdx = e->cargo[e->tether_idx].x - e->sx;
        tdy = e->cargo[e->tether_idx].y - e->sy;
    } else if (e->tether_kind == TETHER_PYLON) {
        tdx = e->px[e->tether_idx] - e->sx;
        tdy = e->py[e->tether_idx] - e->sy;
    }

    int k = 0;
    o[k++] = e->sx * inv_r;
    o[k++] = e->sy * inv_r;
    o[k++] = e->svx * inv_v;
    o[k++] = e->svy * inv_v;
    o[k++] = e->tether_kind != TETHER_NONE ? 1.0f : 0.0f;
    o[k++] = e->tether_kind == TETHER_PYLON ? 1.0f : 0.0f;
    o[k++] = tdx * inv_h;
    o[k++] = tdy * inv_h;
    o[k++] = e->tether_kind != TETHER_NONE ? e->tether_len * inv_h : 0.0f;
    o[k++] = fminf(e->tether_tension / 20.0f, 2.0f);
    o[k++] = (e->horizon - e->t) / (float)e->horizon;
    o[k++] = active_n / (float)MAX_CARGO;

    float gx = e->goal_orbit_r * cosf(e->goal_angle);
    float gy = e->goal_orbit_r * sinf(e->goal_angle);
    float gvx = -e->goal_orbit_r * e->goal_omega * sinf(e->goal_angle);
    float gvy = e->goal_orbit_r * e->goal_omega * cosf(e->goal_angle);
    o[k++] = gx * inv_r;
    o[k++] = gy * inv_r;
    o[k++] = gvx * inv_v;
    o[k++] = gvy * inv_v;

    int pord[NUM_PYLONS];
    float pd2[NUM_PYLONS];
    for (int i = 0; i < NUM_PYLONS; i++) {
        pord[i] = i;
        float dx = e->px[i] - e->sx, dy = e->py[i] - e->sy;
        pd2[i] = dx * dx + dy * dy;
    }
    for (int i = 1; i < NUM_PYLONS; i++) {
        int id = pord[i];
        float d = pd2[id];
        int j = i - 1;
        while (j >= 0 && pd2[pord[j]] > d) { pord[j + 1] = pord[j]; j--; }
        pord[j + 1] = id;
    }
    float hr2 = e->hook_r * e->hook_r;
    for (int p = 0; p < NUM_PYLONS; p++) {
        int i = pord[p];
        o[k++] = e->px[i] * inv_r;
        o[k++] = e->py[i] * inv_r;
        o[k++] = (e->px[i] - e->sx) * inv_r;
        o[k++] = (e->py[i] - e->sy) * inv_r;
        o[k++] = pd2[i] <= hr2 ? 1.0f : 0.0f;
    }

    int cord[MAX_CARGO];
    float ckey[MAX_CARGO];
    for (int i = 0; i < MAX_CARGO; i++) {
        cord[i] = i;
        if (!e->cargo[i].active) {
            ckey[i] = 1e9f;
        } else if (e->tether_kind == TETHER_CARGO && e->tether_idx == i) {
            ckey[i] = -1.0f;
        } else {
            float dx = e->cargo[i].x - e->sx, dy = e->cargo[i].y - e->sy;
            ckey[i] = dx * dx + dy * dy;
        }
    }
    for (int i = 1; i < MAX_CARGO; i++) {
        int id = cord[i];
        float key = ckey[id];
        int j = i - 1;
        while (j >= 0 && ckey[cord[j]] > key) { cord[j + 1] = cord[j]; j--; }
        cord[j + 1] = id;
    }
    for (int slot = 0; slot < MAX_CARGO; slot++) {
        int i = cord[slot];
        if (!e->cargo[i].active) {
            for (int z = 0; z < 12; z++) o[k++] = 0.0f;
            continue;
        }
        const Cargo* c = &e->cargo[i];
        float dx = c->x - e->sx, dy = c->y - e->sy;
        o[k++] = 1.0f;
        o[k++] = c->x * inv_r;
        o[k++] = c->y * inv_r;
        o[k++] = c->vx * inv_v;
        o[k++] = c->vy * inv_v;
        o[k++] = dx * inv_r;
        o[k++] = dy * inv_r;
        o[k++] = (dx * dx + dy * dy <= hr2) ? 1.0f : 0.0f;
        o[k++] = c->mass / 5.5f;
        o[k++] = c->type == CARGO_BOULDER ? 1.0f : 0.0f;
        o[k++] = c->type == CARGO_GEODE ? 1.0f : 0.0f;
        o[k++] = c->type == CARGO_SHARD ? 1.0f : 0.0f;
    }
    assert(k == ENV_OBS_SIZE);
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->horizon = cfg_int(cfg, "env.horizon");
    e->init_boulders = cfg_int(cfg, "env.boulders");
    e->init_geodes = cfg_int(cfg, "env.geodes");
    e->arena_r = (float)cfg_num(cfg, "env.arena_r");
    e->core_r = (float)cfg_num(cfg, "env.core_r");
    e->goal_r = (float)cfg_num(cfg, "env.goal_r");
    e->goal_orbit_r = (float)cfg_num(cfg, "env.goal_orbit_r");
    e->goal_omega_mag = (float)cfg_num(cfg, "env.goal_omega");
    e->hook_r = (float)cfg_num(cfg, "env.hook_r");
    e->tether_min_l = (float)cfg_num(cfg, "env.tether_min_l");
    e->reel_speed = (float)cfg_num(cfg, "env.reel_speed");
    e->ship_thrust = (float)cfg_num(cfg, "env.ship_thrust");
    e->grav_mu = (float)cfg_num(cfg, "env.grav_mu");
    e->grav_eps2 = (float)cfg_num(cfg, "env.grav_eps2");
    e->crack_impulse = (float)cfg_num(cfg, "env.crack_impulse");
    e->dt = (float)cfg_num(cfg, "env.dt");
    e->boulder_reward = (float)cfg_num(cfg, "env.boulder_reward");
    e->shard_reward = (float)cfg_num(cfg, "env.shard_reward");
    e->crack_reward = (float)cfg_num(cfg, "env.crack_reward");
    e->swallow_penalty = (float)cfg_num(cfg, "env.swallow_penalty");
    e->ship_loss_penalty = (float)cfg_num(cfg, "env.ship_loss_penalty");
    e->thrust_cost = (float)cfg_num(cfg, "env.thrust_cost");
    assert(e->horizon >= 10);
    assert(e->init_boulders >= 0 && e->init_geodes >= 0);
    assert(e->init_boulders + 2 * e->init_geodes <= MAX_CARGO);
    assert(e->arena_r > e->core_r + 2.0f);
    assert(e->hook_r > e->tether_min_l && e->tether_min_l > 0.2f);
    e->rng = seed ? seed : 1;
    e->ship_dead = 0;
}

void env_reset(Env* e) {
    memset(e->cargo, 0, sizeof(e->cargo));
    e->tether_kind = TETHER_NONE;
    e->tether_idx = -1;
    e->tether_len = 0.0f;
    e->tether_tension = 0.0f;
    e->t = 0;
    e->collected_boulders = 0;
    e->collected_shards = 0;
    e->cracked_geodes = 0;
    e->swallowed_cargo = 0;
    e->ep_return = 0.0f;
    e->ep_score = 0.0f;

    float base_a = ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 2.0f * PI_F;
    e->goal_angle = ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 2.0f * PI_F;
    e->goal_omega = (rand_r(&e->rng) & 1) ? e->goal_omega_mag : -e->goal_omega_mag;
    float gx = e->goal_orbit_r * cosf(e->goal_angle);
    float gy = e->goal_orbit_r * sinf(e->goal_angle);

    // Place 3 anchor pylons roughly 120 deg apart with radial and angular jitter.
    for (int i = 0; i < NUM_PYLONS; i++) {
        float jitter = (((rand_r(&e->rng) & 0xFFFF) / 65536.0f) - 0.5f) * 0.6f;
        float ang = base_a + i * (2.0f * PI_F / NUM_PYLONS) + jitter;
        float rad = 3.4f + ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 3.2f;
        e->px[i] = rad * cosf(ang);
        e->py[i] = rad * sinf(ang);
    }

    // Place ship on a clean circular orbit away from pylons.
    for (int tries = 0; tries < 200; tries++) {
        float ang = ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 2.0f * PI_F;
        float rad = 5.2f + ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 2.8f;
        float x = rad * cosf(ang), y = rad * sinf(ang);
        bool ok = true;
        for (int p = 0; p < NUM_PYLONS; p++) {
            float dx = x - e->px[p], dy = y - e->py[p];
            if (dx * dx + dy * dy < 1.6f * 1.6f) ok = false;
        }
        if (ok || tries == 199) {
            float v_circ = sqrtf(e->grav_mu * rad / powf(rad * rad + e->grav_eps2, 1.5f) * rad);
            float dir = (rand_r(&e->rng) & 1) ? 1.0f : -1.0f;
            e->sx = x;
            e->sy = y;
            e->svx = -dir * v_circ * sinf(ang);
            e->svy = dir * v_circ * cosf(ang);
            break;
        }
    }

    // Spawn boulders and geodes on varied orbits (some stable, some slowly decaying).
    int total = e->init_boulders + e->init_geodes;
    for (int i = 0; i < total; i++) {
        int type = i < e->init_boulders ? CARGO_BOULDER : CARGO_GEODE;
        float u = (rand_r(&e->rng) & 0xFFFF) / 65536.0f;
        float mass = type == CARGO_BOULDER ? (2.2f + u * 1.4f) : (3.8f + u * 1.4f);
        float radius = 0.24f * sqrtf(mass);
        float x = 0.0f, y = 0.0f, ang = 0.0f, rad = 6.0f;
        for (int tries = 0; tries < 300; tries++) {
            ang = ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 2.0f * PI_F;
            rad = 3.8f + ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 2.0f;
            x = rad * cosf(ang);
            y = rad * sinf(ang);
            bool ok = (x - gx) * (x - gx) + (y - gy) * (y - gy) > (e->goal_r + radius + 1.0f) * (e->goal_r + radius + 1.0f);
            if ((x - e->sx) * (x - e->sx) + (y - e->sy) * (y - e->sy) < 1.8f * 1.8f) ok = false;
            for (int p = 0; p < NUM_PYLONS && ok; p++) {
                float dx = x - e->px[p], dy = y - e->py[p];
                if (dx * dx + dy * dy < 1.8f * 1.8f) ok = false;
            }
            for (int j = 0; j < i && ok; j++) {
                float dx = x - e->cargo[j].x, dy = y - e->cargo[j].y;
                if (dx * dx + dy * dy < 1.8f * 1.8f) ok = false;
            }
            if (ok) break;
        }
        float v_circ = sqrtf(e->grav_mu * rad * rad / powf(rad * rad + e->grav_eps2, 1.5f));
        float speed_scale = 0.80f + ((rand_r(&e->rng) & 0xFFFF) / 65536.0f) * 0.22f;
        float dir = (rand_r(&e->rng) & 1) ? 1.0f : -1.0f;
        e->cargo[i].active = 1;
        e->cargo[i].type = type;
        e->cargo[i].x = x;
        e->cargo[i].y = y;
        e->cargo[i].vx = -dir * v_circ * speed_scale * sinf(ang);
        e->cargo[i].vy = dir * v_circ * speed_scale * cosf(ang);
        e->cargo[i].mass = mass;
        e->cargo[i].radius = radius;
    }

    observe(e);
}

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    e->ship_dead = 0;
    int act = *e->io.action;
    assert(act >= 0 && act < ENV_NUM_ACTIONS);

    float rew = 0.0f;
    float thrust_x = 0.0f, thrust_y = 0.0f;
    if (act >= 1 && act <= 8) {
        float ang = (act - 1) * (PI_F / 4.0f);
        thrust_x = e->ship_thrust * cosf(ang);
        thrust_y = e->ship_thrust * sinf(ang);
        rew -= e->thrust_cost;
    } else if (act == ACT_RELEASE) {
        e->tether_kind = TETHER_NONE;
        e->tether_idx = -1;
    } else if (act == ACT_LATCH_CARGO) {
        int best = -1;
        float best_d2 = e->hook_r * e->hook_r;
        for (int i = 0; i < MAX_CARGO; i++) {
            if (!e->cargo[i].active) continue;
            float dx = e->cargo[i].x - e->sx, dy = e->cargo[i].y - e->sy;
            float d2 = dx * dx + dy * dy;
            if (d2 <= best_d2) { best_d2 = d2; best = i; }
        }
        if (best >= 0) {
            e->tether_kind = TETHER_CARGO;
            e->tether_idx = best;
            float d = sqrtf(best_d2);
            e->tether_len = d < e->tether_min_l ? e->tether_min_l : d;
        }
    } else if (act == ACT_LATCH_PYLON) {
        int best = -1;
        float best_d2 = e->hook_r * e->hook_r;
        for (int i = 0; i < NUM_PYLONS; i++) {
            float dx = e->px[i] - e->sx, dy = e->py[i] - e->sy;
            float d2 = dx * dx + dy * dy;
            if (d2 <= best_d2) { best_d2 = d2; best = i; }
        }
        if (best >= 0) {
            e->tether_kind = TETHER_PYLON;
            e->tether_idx = best;
            float d = sqrtf(best_d2);
            e->tether_len = d < e->tether_min_l ? e->tether_min_l : d;
        }
    }

    const float sub_dt = e->dt / SUBSTEPS;
    const float ship_r = 0.32f;
    const float pylon_r = 0.35f;
    const float wall_rest = 0.75f;
    const float body_rest = 0.75f;
    const float v_cap = 22.0f;

    e->tether_tension = 0.0f;

    for (int step = 0; step < SUBSTEPS; step++) {
        // 1. Gravity + thrust integration.
        float sr2 = e->sx * e->sx + e->sy * e->sy + e->grav_eps2;
        float sg = -e->grav_mu / (sr2 * sqrtf(sr2));
        e->svx += (sg * e->sx + thrust_x) * sub_dt;
        e->svy += (sg * e->sy + thrust_y) * sub_dt;
        e->sx += e->svx * sub_dt;
        e->sy += e->svy * sub_dt;

        for (int i = 0; i < MAX_CARGO; i++) {
            if (!e->cargo[i].active) continue;
            Cargo* c = &e->cargo[i];
            float r2 = c->x * c->x + c->y * c->y + e->grav_eps2;
            float g = -e->grav_mu / (r2 * sqrtf(r2));
            c->vx += g * c->x * sub_dt;
            c->vy += g * c->y * sub_dt;
            c->x += c->vx * sub_dt;
            c->y += c->vy * sub_dt;
        }

        // 2. Winch & unilateral rope constraint with exact angular momentum conservation.
        if (e->tether_kind != TETHER_NONE) {
            if (act == ACT_REEL_IN) {
                e->tether_len -= e->reel_speed * sub_dt;
                if (e->tether_len < e->tether_min_l) e->tether_len = e->tether_min_l;
            } else if (act == ACT_REEL_OUT) {
                e->tether_len += e->reel_speed * sub_dt;
                if (e->tether_len > e->hook_r) e->tether_len = e->hook_r;
            }

            float bx, by, bvx, bvy, wb;
            if (e->tether_kind == TETHER_PYLON) {
                bx = e->px[e->tether_idx];
                by = e->py[e->tether_idx];
                bvx = 0.0f;
                bvy = 0.0f;
                wb = 0.0f;
            } else {
                Cargo* c = &e->cargo[e->tether_idx];
                assert(c->active);
                bx = c->x;
                by = c->y;
                bvx = c->vx;
                bvy = c->vy;
                wb = 1.0f / c->mass;
            }
            float rx = bx - e->sx, ry = by - e->sy;
            float d = sqrtf(rx * rx + ry * ry);
            if (d > e->tether_len && d > 1e-6f) {
                float L = e->tether_len;
                float nx = rx / d, ny = ry / d;
                float tx = -ny, ty = nx;
                float wa = 1.0f;
                float wsum = wa + wb;
                float rvx = bvx - e->svx, rvy = bvy - e->svy;
                float lz = rx * rvy - ry * rvx;

                float corr = (d - L) / wsum;
                e->sx += wa * corr * nx;
                e->sy += wa * corr * ny;
                bx -= wb * corr * nx;
                by -= wb * corr * ny;

                // Scale tangential speed by d / L so r x v_rel is conserved under reeling.
                float dvt = lz * (1.0f / L - 1.0f / d);
                e->svx -= (wa / wsum) * dvt * tx;
                e->svy -= (wa / wsum) * dvt * ty;
                bvx += (wb / wsum) * dvt * tx;
                bvy += (wb / wsum) * dvt * ty;

                float rv_n = (bvx - e->svx) * nx + (bvy - e->svy) * ny;
                float v_target = (act == ACT_REEL_IN && L > e->tether_min_l) ? -e->reel_speed : 0.0f;
                if (rv_n > v_target) {
                    float imp = (rv_n - v_target) / wsum;
                    e->svx += wa * imp * nx;
                    e->svy += wa * imp * ny;
                    bvx -= wb * imp * nx;
                    bvy -= wb * imp * ny;
                    e->tether_tension += imp;
                }

                if (e->tether_kind == TETHER_CARGO) {
                    Cargo* c = &e->cargo[e->tether_idx];
                    c->x = bx;
                    c->y = by;
                    c->vx = bvx;
                    c->vy = bvy;
                }
            }
        }

        // 3. Elastic collisions & impulse-based geode cracking.
        int cracked[MAX_CARGO] = {0};
        float crack_tx[MAX_CARGO] = {0}, crack_ty[MAX_CARGO] = {0};

        for (int i = 0; i < MAX_CARGO; i++) {
            if (!e->cargo[i].active) continue;
            Cargo* a = &e->cargo[i];
            for (int j = i + 1; j < MAX_CARGO; j++) {
                if (!e->cargo[j].active) continue;
                Cargo* b = &e->cargo[j];
                float tx = 0.0f, ty = 0.0f;
                float imp = collide_circles(&a->x, &a->y, &a->vx, &a->vy, 1.0f / a->mass, a->radius,
                                            &b->x, &b->y, &b->vx, &b->vy, 1.0f / b->mass, b->radius,
                                            body_rest, &tx, &ty);
                if (imp >= e->crack_impulse) {
                    if (a->type == CARGO_GEODE) { cracked[i] = 1; crack_tx[i] = tx; crack_ty[i] = ty; }
                    if (b->type == CARGO_GEODE) { cracked[j] = 1; crack_tx[j] = tx; crack_ty[j] = ty; }
                }
            }
            for (int p = 0; p < NUM_PYLONS; p++) {
                float pvx = 0.0f, pvy = 0.0f, px = e->px[p], py = e->py[p];
                float tx = 0.0f, ty = 0.0f;
                float imp = collide_circles(&a->x, &a->y, &a->vx, &a->vy, 1.0f / a->mass, a->radius,
                                            &px, &py, &pvx, &pvy, 0.0f, pylon_r,
                                            body_rest, &tx, &ty);
                if (imp >= e->crack_impulse && a->type == CARGO_GEODE) {
                    cracked[i] = 1;
                    crack_tx[i] = tx;
                    crack_ty[i] = ty;
                }
            }
            float dist = sqrtf(a->x * a->x + a->y * a->y);
            if (dist + a->radius > e->arena_r && dist > 1e-6f) {
                float nx = a->x / dist, ny = a->y / dist;
                float max_r = e->arena_r - a->radius;
                a->x = nx * max_r;
                a->y = ny * max_r;
                float v_out = a->vx * nx + a->vy * ny;
                if (v_out > 0.0f) {
                    float imp = (1.0f + wall_rest) * v_out * a->mass;
                    a->vx -= (1.0f + wall_rest) * v_out * nx;
                    a->vy -= (1.0f + wall_rest) * v_out * ny;
                    if (imp >= e->crack_impulse && a->type == CARGO_GEODE) {
                        cracked[i] = 1;
                        crack_tx[i] = -ny;
                        crack_ty[i] = nx;
                    }
                }
            }
        }

        // Ship collisions (non-lethal elastic bounces against pylons, cargo, and outer wall).
        for (int p = 0; p < NUM_PYLONS; p++) {
            float pvx = 0.0f, pvy = 0.0f, px = e->px[p], py = e->py[p];
            collide_circles(&e->sx, &e->sy, &e->svx, &e->svy, 1.0f, ship_r,
                            &px, &py, &pvx, &pvy, 0.0f, pylon_r, 0.6f, NULL, NULL);
        }
        for (int i = 0; i < MAX_CARGO; i++) {
            if (!e->cargo[i].active) continue;
            Cargo* c = &e->cargo[i];
            float tx = 0.0f, ty = 0.0f;
            float imp = collide_circles(&e->sx, &e->sy, &e->svx, &e->svy, 1.0f, ship_r,
                                        &c->x, &c->y, &c->vx, &c->vy, 1.0f / c->mass, c->radius,
                                        0.6f, &tx, &ty);
            if (imp >= e->crack_impulse && c->type == CARGO_GEODE) {
                cracked[i] = 1;
                crack_tx[i] = tx;
                crack_ty[i] = ty;
            }
        }
        float sdist = sqrtf(e->sx * e->sx + e->sy * e->sy);
        if (sdist + ship_r > e->arena_r && sdist > 1e-6f) {
            float nx = e->sx / sdist, ny = e->sy / sdist;
            float max_r = e->arena_r - ship_r;
            e->sx = nx * max_r;
            e->sy = ny * max_r;
            float v_out = e->svx * nx + e->svy * ny;
            if (v_out > 0.0f) {
                e->svx -= (1.0f + wall_rest) * v_out * nx;
                e->svy -= (1.0f + wall_rest) * v_out * ny;
            }
        }

        // 4. Shatter cracked geodes into 2 crystal shards each.
        for (int i = 0; i < MAX_CARGO; i++) {
            if (!cracked[i] || !e->cargo[i].active || e->cargo[i].type != CARGO_GEODE) continue;
            int free_slot = -1;
            for (int s = 0; s < MAX_CARGO; s++) {
                if (!e->cargo[s].active) { free_slot = s; break; }
            }
            assert(free_slot >= 0);
            if (e->tether_kind == TETHER_CARGO && e->tether_idx == i) {
                e->tether_kind = TETHER_NONE;
                e->tether_idx = -1;
            }
            float cx = e->cargo[i].x, cy = e->cargo[i].y;
            float cvx = e->cargo[i].vx, cvy = e->cargo[i].vy;
            float tx = crack_tx[i], ty = crack_ty[i];
            float tnorm = sqrtf(tx * tx + ty * ty);
            if (tnorm < 1e-4f) { tx = 1.0f; ty = 0.0f; } else { tx /= tnorm; ty /= tnorm; }
            int slots[2] = {i, free_slot};
            float signs[2] = {1.0f, -1.0f};
            for (int k = 0; k < 2; k++) {
                Cargo* sh = &e->cargo[slots[k]];
                sh->active = 1;
                sh->type = CARGO_SHARD;
                sh->mass = 0.7f;
                sh->radius = 0.22f;
                sh->x = cx + signs[k] * 0.25f * tx;
                sh->y = cy + signs[k] * 0.25f * ty;
                sh->vx = cvx + signs[k] * 1.2f * tx;
                sh->vy = cvy + signs[k] * 1.2f * ty;
            }
            e->cracked_geodes++;
            rew += e->crack_reward;
            e->ep_score += e->crack_reward;
        }

        // 5. Soft velocity bound for numerical hygiene under extreme close-in reels.
        float sv = sqrtf(e->svx * e->svx + e->svy * e->svy);
        if (sv > v_cap) { e->svx *= v_cap / sv; e->svy *= v_cap / sv; }
        for (int i = 0; i < MAX_CARGO; i++) {
            if (!e->cargo[i].active) continue;
            float cv = sqrtf(e->cargo[i].vx * e->cargo[i].vx + e->cargo[i].vy * e->cargo[i].vy);
            if (cv > v_cap) { e->cargo[i].vx *= v_cap / cv; e->cargo[i].vy *= v_cap / cv; }
        }

        // 6. Advance orbiting collector and check captures / singularity swallows.
        e->goal_angle += e->goal_omega * sub_dt;
        if (e->goal_angle > 2.0f * PI_F) e->goal_angle -= 2.0f * PI_F;
        if (e->goal_angle < 0.0f) e->goal_angle += 2.0f * PI_F;
        float gx = e->goal_orbit_r * cosf(e->goal_angle);
        float gy = e->goal_orbit_r * sinf(e->goal_angle);

        for (int i = 0; i < MAX_CARGO; i++) {
            if (!e->cargo[i].active) continue;
            Cargo* c = &e->cargo[i];
            if (c->x * c->x + c->y * c->y < e->core_r * e->core_r) {
                c->active = 0;
                if (e->tether_kind == TETHER_CARGO && e->tether_idx == i) {
                    e->tether_kind = TETHER_NONE;
                    e->tether_idx = -1;
                }
                e->swallowed_cargo++;
                rew -= e->swallow_penalty;
                continue;
            }
            float dx = c->x - gx, dy = c->y - gy;
            if (c->type != CARGO_GEODE && dx * dx + dy * dy < e->goal_r * e->goal_r) {
                float val = c->type == CARGO_BOULDER ? e->boulder_reward : e->shard_reward;
                if (c->type == CARGO_BOULDER) e->collected_boulders++;
                else e->collected_shards++;
                c->active = 0;
                if (e->tether_kind == TETHER_CARGO && e->tether_idx == i) {
                    e->tether_kind = TETHER_NONE;
                    e->tether_idx = -1;
                }
                rew += val;
                e->ep_score += val;
            }
        }

        if (e->sx * e->sx + e->sy * e->sy < e->core_r * e->core_r) {
            e->ship_dead = 1;
            rew -= e->ship_loss_penalty;
            break;
        }
    }

    e->t++;
    e->ep_return += rew;
    *e->io.reward = rew;

    int active_n = 0;
    for (int i = 0; i < MAX_CARGO; i++) active_n += e->cargo[i].active;

    if (e->ship_dead || active_n == 0 || e->t >= e->horizon) {
        env_episode_end(&e->log, e->ep_return, e->t, e->ep_score);
        *e->io.done = 1;
        env_reset(e);
    } else {
        observe(e);
    }
}

#define ENV_STOCHASTIC 0
void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1; }
void env_free(Env* e) { (void)e; }

#define ENV_DIAG 1
#define ENV_DIAG_N 5
static const char* env_diag_names[ENV_DIAG_N] = {"t", "boulders", "shards", "cracked", "swallowed"};
static int env_diag_death(const Env* e) { return e->ship_dead; }
static void env_diag(const Env* e, float* f) {
    f[0] = (float)e->t;
    f[1] = (float)e->collected_boulders;
    f[2] = (float)e->collected_shards;
    f[3] = (float)e->cracked_geodes;
    f[4] = (float)e->swallowed_cargo;
}

#ifdef ROE_RAYLIB
#define ENV_RENDER 1
#define ENV_RENDER_FPS 20

static void env_render_init(void) {
    rl::SetTraceLogLevel(rl::LOG_WARNING);
    rl::InitWindow(940, 660, "Sling — Centripetal Tether Salvage");
}

static void env_render_close(void) { rl::CloseWindow(); }

static int env_human_action(const Env* e) {
    (void)e;
    using namespace rl;
    if (IsKeyPressed(KEY_J)) return ACT_LATCH_CARGO;
    if (IsKeyPressed(KEY_K)) return ACT_LATCH_PYLON;
    if (IsKeyPressed(KEY_SPACE) || IsKeyPressed(KEY_L)) return ACT_RELEASE;
    if (IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT) || IsKeyDown(KEY_U)) return ACT_REEL_IN;
    if (IsKeyDown(KEY_O)) return ACT_REEL_OUT;
    int dx = (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT) ? 1 : 0) -
             (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT) ? 1 : 0);
    int dy = (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN) ? 1 : 0) -
             (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP) ? 1 : 0);
    if (dx == 0 && dy == 0) return ACT_COAST;
    float ang = atan2f((float)dy, (float)dx);
    if (ang < 0.0f) ang += 2.0f * PI_F;
    return 1 + (((int)lroundf(ang / (PI_F / 4.0f))) & 7);
}

static void env_render(const Env* e, int last_action, float last_reward, int episode, const char* subtitle) {
    using namespace rl;
    static const char* ACT_NAMES[ENV_NUM_ACTIONS] = {
        "COAST", "THR E", "THR SE", "THR S", "THR SW", "THR W", "THR NW", "THR N", "THR NE",
        "RELEASE", "LATCH CARGO", "LATCH PYLON", "REEL IN", "REEL OUT"};
    const float cx = 330.0f, cy = 330.0f, sc = 29.5f;
    const int panel_x = 660, pad = 20;

    BeginDrawing();
    ClearBackground(Color{9, 13, 20, 255});

    // Arena ring & collector orbit track
    DrawCircle((int)cx, (int)cy, e->arena_r * sc, Color{13, 19, 31, 255});
    DrawCircleLines((int)cx, (int)cy, e->arena_r * sc, Color{42, 60, 88, 255});
    DrawCircleLines((int)cx, (int)cy, e->goal_orbit_r * sc, Color{34, 197, 94, 48});

    // Central singularity glow & event horizon
    DrawCircle((int)cx, (int)cy, e->core_r * sc * 2.1f, Color{239, 68, 68, 26});
    DrawCircle((int)cx, (int)cy, e->core_r * sc * 1.45f, Color{249, 115, 22, 50});
    DrawCircle((int)cx, (int)cy, e->core_r * sc, Color{4, 6, 9, 255});
    DrawCircleLines((int)cx, (int)cy, e->core_r * sc, Color{239, 68, 68, 255});

    // Orbiting collector + velocity indicator
    float gx = e->goal_orbit_r * cosf(e->goal_angle);
    float gy = e->goal_orbit_r * sinf(e->goal_angle);
    float gvx = -e->goal_orbit_r * e->goal_omega * sinf(e->goal_angle);
    float gvy = e->goal_orbit_r * e->goal_omega * cosf(e->goal_angle);
    float sgx = cx + gx * sc, sgy = cy + gy * sc;
    DrawCircle((int)sgx, (int)sgy, e->goal_r * sc, Color{34, 197, 94, 42});
    DrawCircleLines((int)sgx, (int)sgy, e->goal_r * sc, Color{34, 197, 94, 255});
    DrawLineEx(Vector2{sgx, sgy}, Vector2{sgx + gvx * sc * 0.45f, sgy + gvy * sc * 0.45f},
               2.0f, Color{74, 222, 128, 200});

    // Hook range indicator around ship
    float ssx = cx + e->sx * sc, ssy = cy + e->sy * sc;
    DrawCircleLines((int)ssx, (int)ssy, e->hook_r * sc, Color{56, 189, 248, 38});

    // Tether rope (brightens yellow-white with tension)
    if (e->tether_kind != TETHER_NONE) {
        float bx = e->tether_kind == TETHER_PYLON ? e->px[e->tether_idx] : e->cargo[e->tether_idx].x;
        float by = e->tether_kind == TETHER_PYLON ? e->py[e->tether_idx] : e->cargo[e->tether_idx].y;
        float sbx = cx + bx * sc, sby = cy + by * sc;
        float taut = fminf(1.0f, e->tether_tension / 4.0f);
        Color rope = taut > 0.2f ? Color{253, 224, 71, 255} : Color{56, 189, 248, 255};
        DrawLineEx(Vector2{ssx, ssy}, Vector2{sbx, sby}, 2.0f + taut * 3.0f, rope);
    }

    // Anchor pylons
    for (int i = 0; i < NUM_PYLONS; i++) {
        float spx = cx + e->px[i] * sc, spy = cy + e->py[i] * sc;
        float dx = e->px[i] - e->sx, dy = e->py[i] - e->sy;
        bool in_rng = dx * dx + dy * dy <= e->hook_r * e->hook_r;
        DrawCircle((int)spx, (int)spy, 0.35f * sc, Color{100, 116, 139, 255});
        DrawCircleLines((int)spx, (int)spy, 0.35f * sc, in_rng ? Color{125, 211, 252, 255} : Color{203, 213, 225, 255});
    }

    // Cargo bodies (radius proportional to sqrt(mass))
    for (int i = 0; i < MAX_CARGO; i++) {
        if (!e->cargo[i].active) continue;
        const Cargo* c = &e->cargo[i];
        float scx = cx + c->x * sc, scy = cy + c->y * sc;
        Color fill = c->type == CARGO_BOULDER ? Color{217, 119, 6, 255}
                   : c->type == CARGO_GEODE   ? Color{126, 34, 206, 255}
                                              : Color{232, 121, 249, 255};
        Color rim = c->type == CARGO_BOULDER ? Color{252, 211, 77, 255}
                  : c->type == CARGO_GEODE   ? Color{216, 180, 254, 255}
                                             : WHITE;
        DrawLineEx(Vector2{scx, scy}, Vector2{scx + c->vx * sc * 0.25f, scy + c->vy * sc * 0.25f},
                   1.5f, Color{255, 255, 255, 90});
        DrawCircle((int)scx, (int)scy, c->radius * sc, fill);
        DrawCircleLines((int)scx, (int)scy, c->radius * sc, rim);
        if (c->type == CARGO_GEODE) {
            DrawCircleLines((int)scx, (int)scy, c->radius * sc - 2.0f, rim);
        }
    }

    // Ship + thrust exhaust plume
    if (last_action >= 1 && last_action <= 8) {
        float ang = (last_action - 1) * (PI_F / 4.0f) + PI_F;
        DrawLineEx(Vector2{ssx, ssy},
                   Vector2{ssx + cosf(ang) * 20.0f, ssy + sinf(ang) * 20.0f},
                   5.0f, Color{251, 146, 60, 230});
    }
    DrawLineEx(Vector2{ssx, ssy}, Vector2{ssx + e->svx * sc * 0.22f, ssy + e->svy * sc * 0.22f},
               1.5f, Color{56, 189, 248, 160});
    DrawCircle((int)ssx, (int)ssy, 0.32f * sc, Color{56, 189, 248, 255});
    DrawCircleLines((int)ssx, (int)ssy, 0.32f * sc, WHITE);

    // Side HUD panel
    DrawRectangleRounded(Rectangle{(float)panel_x, (float)pad, 260.0f, 620.0f},
                         0.03f, 8, Color{17, 24, 36, 255});
    DrawRectangleRoundedLinesEx(Rectangle{(float)panel_x, (float)pad, 260.0f, 620.0f},
                                0.03f, 8, 1.0f, Color{35, 48, 68, 255});

    int tx = panel_x + 16, ty = pad + 16;
    DrawText("SLING", tx, ty, 24, Color{56, 189, 248, 255});
    DrawText(subtitle, tx, ty + 28, 13, Color{139, 156, 179, 255});

    float max_score = e->init_boulders * e->boulder_reward +
                      e->init_geodes * (e->crack_reward + 2.0f * e->shard_reward);
    DrawText(TextFormat("SCORE: %.0f / %.0f", e->ep_score, max_score), tx, ty + 62, 22, Color{34, 197, 94, 255});
    DrawText(TextFormat("Time: %.1fs / %.0fs", (e->horizon - e->t) * e->dt, e->horizon * e->dt),
             tx, ty + 94, 16, Color{230, 238, 248, 255});
    DrawText(TextFormat("Episode: %d", episode), tx, ty + 118, 15, Color{139, 156, 179, 255});
    DrawText(TextFormat("Return:  %.2f", e->ep_return), tx, ty + 140, 15, Color{230, 238, 248, 255});
    DrawText(TextFormat("Last: %s (%+.2f)",
                        (last_action >= 0 && last_action < ENV_NUM_ACTIONS) ? ACT_NAMES[last_action] : "-",
                        last_reward),
             tx, ty + 166, 14, Color{253, 224, 71, 255});

    DrawText(TextFormat("Boulders:  %d / %d", e->collected_boulders, e->init_boulders),
             tx, ty + 206, 15, Color{251, 191, 36, 255});
    DrawText(TextFormat("Geodes cracked: %d / %d", e->cracked_geodes, e->init_geodes),
             tx, ty + 228, 15, Color{216, 180, 254, 255});
    DrawText(TextFormat("Shards:    %d / %d", e->collected_shards, 2 * e->init_geodes),
             tx, ty + 250, 15, Color{232, 121, 249, 255});
    DrawText(TextFormat("Swallowed: %d", e->swallowed_cargo),
             tx, ty + 272, 15, Color{239, 68, 68, 255});

    // Tether telemetry
    DrawText("TETHER", tx, ty + 312, 13, Color{139, 156, 179, 255});
    const char* tstate = e->tether_kind == TETHER_NONE  ? "DETACHED"
                       : e->tether_kind == TETHER_PYLON ? "ANCHOR PYLON"
                                                        : "CARGO";
    DrawText(tstate, tx, ty + 330, 17, e->tether_kind == TETHER_NONE ? Color{139, 156, 179, 255} : WHITE);
    DrawText(TextFormat("Length:  %.2f / %.1f", e->tether_kind ? e->tether_len : 0.0f, e->hook_r),
             tx, ty + 354, 14, Color{230, 238, 248, 255});
    DrawText(TextFormat("Tension: %.2f", e->tether_tension), tx, ty + 374, 14, Color{253, 224, 71, 255});
    float tfrac = fminf(1.0f, e->tether_tension / 6.0f);
    DrawRectangle(tx, ty + 396, 224, 8, Color{30, 41, 59, 255});
    DrawRectangle(tx, ty + 396, (int)(224 * tfrac), 8, Color{253, 224, 71, 255});

    // Legend & controls
    int ly = ty + 428;
    DrawText("Amber  = boulder (+5)", tx, ly, 12, Color{251, 191, 36, 255});
    DrawText("Purple = geode (crack -> 2x+6)", tx, ly + 17, 12, Color{216, 180, 254, 255});
    DrawText("Grey   = fixed anchor pylon", tx, ly + 34, 12, Color{203, 213, 225, 255});
    DrawText("Green  = orbiting collector", tx, ly + 51, 12, Color{74, 222, 128, 255});

    DrawLine(tx, ly + 76, tx + 224, ly + 76, Color{35, 48, 68, 255});
    DrawText("Eval: Space pause, . step", tx, ly + 86, 12, Color{139, 156, 179, 255});
    DrawText("      [ / ] speed, R reset", tx, ly + 103, 12, Color{139, 156, 179, 255});
    DrawText("Play: WASD thrust, J cargo", tx, ly + 122, 12, Color{139, 156, 179, 255});
    DrawText("      K pylon, Space release", tx, ly + 139, 12, Color{139, 156, 179, 255});
    DrawText("      Shift reel in, O out", tx, ly + 156, 12, Color{139, 156, 179, 255});

    EndDrawing();
}
#endif
