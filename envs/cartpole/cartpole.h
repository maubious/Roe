// Ported from PufferLib (MIT, (c) PufferAI).
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#include "env.h"

#define ENV_OBS_SIZE 4
#define ENV_NUM_ACTIONS 2

#define CP_X_THRESHOLD 2.4f
#define CP_THETA_THRESHOLD (12 * 2 * (float)M_PI / 360)
#define CP_MAX_STEPS 200

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    float x, x_dot, theta, theta_dot;
    int tick;
    float cart_mass, pole_mass, pole_length, gravity, force_mag, tau;
    float episode_return;
    unsigned int rng;
} Env;

static float cp_uniform(Env* env) { return (float)rand_r(&env->rng) / (float)RAND_MAX; }

static void cp_observe(Env* env) {
    env->io.obs[0] = env->x;
    env->io.obs[1] = env->x_dot;
    env->io.obs[2] = env->theta;
    env->io.obs[3] = env->theta_dot;
}

void env_init(Env* env, const Config* cfg, uint32_t seed) {
    env->cart_mass = cfg_float(cfg, "env.cart_mass");
    env->pole_mass = cfg_float(cfg, "env.pole_mass");
    env->pole_length = cfg_float(cfg, "env.pole_length");
    env->gravity = cfg_float(cfg, "env.gravity");
    env->force_mag = cfg_float(cfg, "env.force_mag");
    env->tau = cfg_float(cfg, "env.dt");
    env->rng = seed ? seed : 1;
}

void env_reset(Env* env) {
    env->episode_return = 0.0f;
    env->x = cp_uniform(env) * 0.08f - 0.04f;
    env->x_dot = cp_uniform(env) * 0.08f - 0.04f;
    env->theta = cp_uniform(env) * 0.08f - 0.04f;
    env->theta_dot = cp_uniform(env) * 0.08f - 0.04f;
    env->tick = 0;
    cp_observe(env);
}

void env_step(Env* env) {
    float force = *env->io.action == 1 ? env->force_mag : -env->force_mag;
    float costheta = cosf(env->theta), sintheta = sinf(env->theta);
    float total_mass = env->cart_mass + env->pole_mass;
    float polemass_length = total_mass + env->pole_mass;
    float temp = (force + polemass_length * env->theta_dot * env->theta_dot * sintheta) / total_mass;
    float thetaacc = (env->gravity * sintheta - costheta * temp) /
                     (env->pole_length * (4.0f / 3.0f - total_mass * costheta * costheta / total_mass));
    float xacc = temp - polemass_length * thetaacc * costheta / total_mass;
    env->x += env->tau * env->x_dot;
    env->x_dot += env->tau * xacc;
    env->theta += env->tau * env->theta_dot;
    env->theta_dot += env->tau * thetaacc;
    env->tick += 1;

    bool terminated = env->x < -CP_X_THRESHOLD || env->x > CP_X_THRESHOLD ||
                      env->theta < -CP_THETA_THRESHOLD || env->theta > CP_THETA_THRESHOLD;
    bool truncated = !terminated && env->tick >= CP_MAX_STEPS;
    *env->io.reward = terminated || truncated ? 0.0f : 1.0f;
    env->episode_return += *env->io.reward;
    *env->io.done = terminated;
    *env->io.trunc = truncated;
    if (terminated || truncated) {
        env_episode_end(&env->log, env->episode_return, env->tick, env->tick);
        env_reset(env);
        return;
    }
    cp_observe(env);
}

#define ENV_STOCHASTIC 0
void env_reseed(Env* env, uint32_t seed) { env->rng = seed ? seed : 1; }
void env_free(Env* env) { (void)env; }
