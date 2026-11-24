// eval.cu — unbiased evaluation, lookahead, probe, panel scoring, and render eval via PolicyRunner.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <string>
#include <thread>
#include <vector>

#include "ckpt.h"
#include "eval.h"
#include "ui.h"

static double eval_now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

EvalResult evaluate(const EvalCtx& ctx, const Config* c) {
    const EnvPlugin* ep = ctx.env;
    const Model* m = ctx.model;
    int n = cfg_int(c, "eval.num_envs");
    const char* dump_path = cfg_str(c, "eval.dump");
    int dump_depth = cfg_int(c, "eval.dump_depth");
    FILE *dump = NULL, *dump_obs = NULL;
    std::vector<float> q_host, v_host, h_host, diag_buf;
    std::vector<int> surv_buf;
    if (ep->has_diag && strcmp(dump_path, "none") != 0) {
        assert(!m->obs_raw && m->action_dim == 1 && m->mask_bytes == 0);
        dump = fopen(dump_path, "w");
        if (dump) {
            dump_obs = fopen((std::string(dump_path) + ".obs").c_str(), "wb");
            fprintf(dump, "env,act,rew,done,death");
            for (int a = 0; a < m->A; a++) fprintf(dump, ",q%d", a);
            fprintf(dump, ",v");
            for (int a = 0; a < m->A; a++) fprintf(dump, ",h%d", a);
            for (int a = 0; a < m->A; a++) fprintf(dump, ",s%d", a);
            for (int j = 0; j < ep->diag_n; j++) fprintf(dump, ",%s", ep->diag_names[j]);
            fprintf(dump, "\n");
            q_host.resize((size_t)n * m->A);
            surv_buf.resize((size_t)n * m->A);
            diag_buf.resize((size_t)n * ep->diag_n);
            v_host.assign(n, NAN);
            h_host.assign((size_t)n * m->A, NAN);
        }
    }

    int max_steps = cfg_int(c, "eval.max_steps");
    int greedy = cfg_int(c, "eval.greedy");
    int la_H = cfg_int(c, "eval.lookahead");
    int la_P = cfg_int(c, "eval.lookahead_top") > 0 ? cfg_int(c, "eval.lookahead_top") : m->A;
    int la_C = cfg_int(c, "eval.lookahead_commit");
    if (la_H > 0 && (m->gru || m->obs_raw || m->action_dim > 1 || m->mask_bytes > 0 || la_P < 2 || la_P > m->A ||
                     la_C < 1)) {
        fprintf(stderr,
                "eval.lookahead > 0: needs feed-forward unmasked single-discrete model, 2 <= lookahead_top <= A (or 0), commit >= 1\n");
        exit(1);
    }

    gpuStream_t st = ctx.st_roll;
    GemmLane* roll_lane = gemm_lane(LANE_ROLL);
    PinnedVec pv;
    pinned_vec_create(&pv, ep, c, n, cfg_int(c, "vec.num_threads"), ctx.seed * 7777u + 99u);
    for (int i = 0; i < n; i++) ep->reset(pv.vec.envs, i);
    vec_pack_obs(&pv.vec);

    PolicyRunner runner;
    policy_runner_create(&runner, m, *m->pm, m->bn_run, ctx.norm, ctx.normalize_obs, ctx.obs_clip, n, roll_lane, st,
                         dump != NULL);

    PinnedVec lpv = {};
    PolicyRunner la_runner = {};
    std::vector<float> la_qroot, la_qleaf;
    std::vector<int> la_cand;
    std::vector<double> la_G, la_disc;
    std::vector<unsigned char> la_alive;
    long la_steps = 0, la_flips = 0;
    if (la_H > 0) {
        int B = n * la_P;
        pinned_vec_create(&lpv, ep, c, B, cfg_int(c, "vec.num_threads"), ctx.seed * 7777u + 199u);
        policy_runner_create(&la_runner, m, *m->pm, m->bn_run, ctx.norm, ctx.normalize_obs, ctx.obs_clip, B, roll_lane,
                             st, false);
        la_qroot.resize((size_t)n * m->A);
        la_qleaf.resize((size_t)B * m->A);
        la_cand.resize(B);
        la_G.resize(B);
        la_disc.resize(B);
        la_alive.resize(B);
    }

    std::vector<char> done_once(n, 0);
    std::vector<EpisodeLog> first(n);
    int finished = 0;
    assert(ctx.eps_max >= 0.0f && ctx.eps_max <= 1.0f);
    assert(ctx.eps_ratio > 0.0f && ctx.eps_ratio <= 1.0f);
    float eval_eps = greedy ? 0.0f : ctx.eps_max * ctx.eps_ratio;
    for (int step = 0; step < max_steps && finished < n; step++) {
        policy_runner_act(&runner, pv.obs_act, n, ctx.seed ^ 0xE7A1u, (uint32_t)step, eval_eps, pv.actions, false,
                          pv.mask);
        GPU_CHECK(gpuStreamSynchronize(st));

        if (la_H > 0) {
            int A = m->A, B = n * la_P, C = std::min(la_C, la_H);
            GPU_CHECK(gpuMemcpy(la_qroot.data(), runner.qp->q, sizeof(float) * (long)n * A, gpuMemcpyDeviceToHost));
            for (int i = 0; i < n; i++) {
                const float* qr = la_qroot.data() + (long)i * A;
                unsigned long long used = 0ull;
                for (int p = 0; p < la_P; p++) {
                    int a = -1;
                    for (int k = 0; k < A; k++)
                        if (!(used >> k & 1ull) && (a < 0 || qr[k] > qr[a])) a = k;
                    used |= 1ull << a;
                    int b = i * la_P + p;
                    ep->copy_env(lpv.vec.envs, b, pv.vec.envs, i);
                    la_cand[b] = a;
                    la_G[b] = 0.0;
                    la_disc[b] = 1.0;
                    la_alive[b] = !done_once[i];
                }
            }
            for (int k = 0; k < la_H; k++) {
                if (k < C) {
                    for (int b = 0; b < B; b++) lpv.actions[b] = la_cand[b];
                } else {
                    policy_runner_act(&la_runner, lpv.obs_act, B, 1u, (uint32_t)k, 0.0f, lpv.actions);
                    GPU_CHECK(gpuStreamSynchronize(st));
                }
                vec_step(&lpv.vec);
                vec_wait(&lpv.vec);
                for (int b = 0; b < B; b++) {
                    if (!la_alive[b]) continue;
                    float x = lpv.rewards[b];
                    if (ctx.reward_clip > 0.0f) x = fminf(fmaxf(x, -ctx.reward_clip), ctx.reward_clip);
                    la_G[b] += la_disc[b] * (double)(ctx.reward_scale * x);
                    la_disc[b] *= ctx.gamma;
                    if (lpv.dones[b] || lpv.truncs[b]) la_alive[b] = 0;
                }
            }
            const float* ql = policy_runner_q(&la_runner, lpv.obs_act, B);
            GPU_CHECK(gpuMemcpyAsync(la_qleaf.data(), ql, sizeof(float) * (long)B * A, gpuMemcpyDeviceToHost, st));
            GPU_CHECK(gpuStreamSynchronize(st));
            for (int i = 0; i < n; i++) {
                if (done_once[i]) continue;
                int best_p = 0;
                double best_G = -1e300;
                for (int p = 0; p < la_P; p++) {
                    int b = i * la_P + p;
                    double G = la_G[b];
                    if (la_alive[b]) {
                        const float* qr = la_qleaf.data() + (long)b * A;
                        float mx = qr[0];
                        for (int a = 1; a < A; a++) mx = fmaxf(mx, qr[a]);
                        G += la_disc[b] * (double)mx;
                    }
                    if (G > best_G) best_G = G, best_p = p;
                }
                pv.actions[i] = la_cand[i * la_P + best_p];
                la_steps++;
                la_flips += best_p != 0;
            }
        }

        if (dump) {
            GPU_CHECK(gpuMemcpy(q_host.data(), runner.qp->q, sizeof(float) * (long)n * m->A, gpuMemcpyDeviceToHost));
            if (runner.qp->v) GPU_CHECK(gpuMemcpy(v_host.data(), runner.qp->v, sizeof(float) * n, gpuMemcpyDeviceToHost));
            if (runner.qp->ht)
                GPU_CHECK(gpuMemcpy(h_host.data(), runner.qp->ht, sizeof(float) * (long)n * m->A, gpuMemcpyDeviceToHost));
            for (int i = 0; i < n; i++) {
                if (done_once[i]) continue;
                ep->diag_read(pv.vec.envs, i, diag_buf.data() + (long)i * ep->diag_n);
                fwrite(pv.obs + (long)i * m->D, sizeof(float), m->D, dump_obs);
                for (int a = 0; a < m->A; a++) surv_buf[i * m->A + a] = ep->diag_surv(pv.vec.envs, i, a, dump_depth);
            }
        }

        vec_step(&pv.vec);
        vec_wait(&pv.vec);
        policy_runner_reset_states(&runner, pv.dones, pv.truncs);

        if (dump) {
            for (int i = 0; i < n; i++) {
                if (done_once[i]) continue;
                fprintf(dump, "%d,%d,%g,%d,%d", i, pv.actions[i], pv.rewards[i], pv.dones[i],
                        pv.dones[i] && ep->diag_death(pv.vec.envs, i));
                for (int a = 0; a < m->A; a++) fprintf(dump, ",%.4g", q_host[i * m->A + a]);
                fprintf(dump, ",%.4g", v_host[i]);
                for (int a = 0; a < m->A; a++) fprintf(dump, ",%.4g", m->term ? h_host[(long)i * m->A + a] : NAN);
                for (int a = 0; a < m->A; a++) fprintf(dump, ",%d", surv_buf[i * m->A + a]);
                for (int j = 0; j < ep->diag_n; j++) fprintf(dump, ",%g", diag_buf[(long)i * ep->diag_n + j]);
                fprintf(dump, "\n");
            }
        }

        for (int i = 0; i < n; i++) {
            if (done_once[i]) continue;
            EpisodeLog lg = ep->read_log(pv.vec.envs, i);
            if (lg.n < 1) continue;
            done_once[i] = 1;
            first[i] = lg;
            finished++;
        }
        if (ctx.tui) ctx.tui->eval_progress(finished, n);
    }
    if (ctx.tui) ctx.tui->stop();

    if (finished > 0) {
        std::vector<double> sc, ln;
        sc.reserve(finished), ln.reserve(finished);
        for (int i = 0; i < n; i++)
            if (done_once[i]) sc.push_back(first[i].score), ln.push_back(first[i].episode_length);
        std::sort(sc.begin(), sc.end());
        std::sort(ln.begin(), ln.end());
        auto q = [&](const std::vector<double>& v, double p) { return v[(size_t)(p * (v.size() - 1))]; };
        printf("roe | eval score  min %.0f p10 %.0f p25 %.0f p50 %.0f p75 %.0f p90 %.0f max %.0f\n", sc.front(),
               q(sc, 0.1), q(sc, 0.25), q(sc, 0.5), q(sc, 0.75), q(sc, 0.9), sc.back());
        printf("roe | eval length min %.0f p10 %.0f p25 %.0f p50 %.0f p75 %.0f p90 %.0f max %.0f\n", ln.front(),
               q(ln, 0.1), q(ln, 0.25), q(ln, 0.5), q(ln, 0.75), q(ln, 0.9), ln.back());
    }
    EpisodeLog all = {};
    for (int i = 0; i < n; i++)
        if (done_once[i]) episode_log_add(&all, &first[i], 1);
    if (ep->stats_n > 0 && finished) {
        printf("roe | eval per episode:");
        for (int s = 0; s < ep->stats_n; s++) printf(" %s %.3g", ep->stat_names[s], all.stat[s] / finished);
        printf("\n");
    }
    EvalResult r = {0, 0, 0, finished, n - finished};
    if (finished)
        r.score = episode_log_score(&all), r.ret = all.episode_return / finished, r.len = all.episode_length / finished;

    if (la_H > 0) {
        printf("roe | lookahead H=%d top=%d commit=%d: flipped %.1f%% of steps (%ld / %ld)\n", la_H, la_P,
               std::min(la_C, la_H), la_steps ? 100.0 * la_flips / la_steps : 0.0, la_flips, la_steps);
        pinned_vec_destroy(&lpv);
        policy_runner_destroy(&la_runner);
    }
    pinned_vec_destroy(&pv);
    policy_runner_destroy(&runner);
    if (dump) fclose(dump), fclose(dump_obs);
    return r;
}

int run_eval(const EnvPlugin* ep, Config* c) {
    const char* load = cfg_str(c, "base.load");
    if (strcmp(load, "none") == 0) {
        fprintf(stderr, "eval needs --base.load=<checkpoint>\n");
        return 1;
    }
    int render = cfg_int(c, "base.render");
    if (render && !ep->has_render) {
        fprintf(stderr, "render: %s defines no raylib renderer (ENV_RENDER) or raylib was not linked\n", ep->name);
        return 1;
    }

    gpuStream_t st_roll;
    GPU_CHECK(gpuStreamCreate(&st_roll));
    gemm_init();
    Model model;
    uint32_t seed = (uint32_t)cfg_int(c, "base.seed");
    model_create(&model, ep, c, seed, gemm_lane(LANE_LEARN));
    ObsNorm norm = {};
    if (!model.obs_raw) obsnorm_create(&norm, model.D);
    int normalize_obs = cfg_int(c, "train.normalize_obs");
    ckpt_load(load, ep, &model, &norm, normalize_obs, st_roll);

    EvalCtx ctx{ep,
                &model,
                &norm,
                normalize_obs,
                cfg_float(c, "train.obs_clip"),
                cfg_float(c, "train.gamma"),
                cfg_float(c, "train.reward_clip"),
                cfg_float(c, "train.reward_scale"),
                cfg_float(c, "pqn.eps_max"),
                cfg_float(c, "pqn.eps_ratio"),
                seed,
                st_roll};

    EvalResult ev = {0, 0, 0, 0, 0};
    if (render) {
        int greedy = cfg_int(c, "eval.greedy");
        PinnedVec pv;
        pinned_vec_create(&pv, ep, c, 1, 1, seed * 7777u + 99u);
        ep->reset(pv.vec.envs, 0);
        vec_pack_obs(&pv.vec);
        PolicyRunner runner;
        policy_runner_create(&runner, &model, *model.pm, model.bn_run, &norm, normalize_obs, ctx.obs_clip, 1,
                             gemm_lane(LANE_ROLL), st_roll);
        ep->render_init();
        int fps = ep->render_fps;
        ep->set_target_fps(fps);
        bool paused = false;
        int last_act = -1, step = 0, ep_num = 0;
        float last_rew = 0.0f;
        EpisodeLog prev_log = ep->read_log(pv.vec.envs, 0);
        assert(ctx.eps_max >= 0.0f && ctx.eps_max <= 1.0f);
        assert(ctx.eps_ratio > 0.0f && ctx.eps_ratio <= 1.0f);
        float eval_eps = greedy ? 0.0f : ctx.eps_max * ctx.eps_ratio;
        auto step_render = [&](uint32_t act_step) {
            policy_runner_act(&runner, pv.obs_act, 1, seed ^ 0xE7A1u, act_step, eval_eps, pv.actions, false, pv.mask);
            GPU_CHECK(gpuStreamSynchronize(st_roll));
            vec_step(&pv.vec);
            vec_wait(&pv.vec);
            last_act = pv.actions[0];
            last_rew = pv.rewards[0];
            policy_runner_reset_states(&runner, pv.dones, pv.truncs);
            EpisodeLog cur_log = ep->read_log(pv.vec.envs, 0);
            if (cur_log.n > prev_log.n) {
                EpisodeLog delta = cur_log;
                episode_log_add(&delta, &prev_log, -1);
                prev_log = cur_log;
                ep_num++;
                printf("roe | render ep %d | score %.2f return %.2f length %.0f\n", ep_num,
                       episode_log_score(&delta), delta.episode_return, delta.episode_length);
                fflush(stdout);
            }
        };
        auto reset_render = [&]() {
            if (!ep->key_pressed(ROE_KEY_R)) return;
            ep->reset(pv.vec.envs, 0);
            vec_pack_obs(&pv.vec);
            if (model.gru)
                GPU_CHECK(gpuMemsetAsync(runner.h, 0, sizeof(float) * (long)model.gru * model.gru_width, st_roll));
            last_act = -1;
            last_rew = 0.0f;
        };
        while (!ep->window_should_close()) {
            if (ep->render_busy) {
                reset_render();
                if (step > 0 && !ep->render_busy(pv.vec.envs, 0)) {
                    step_render((uint32_t)(step - 1));
                    step++;
                } else if (step == 0) {
                    step = 1;
                }
                ep->render(pv.vec.envs, 0, last_act, last_rew, ep_num + 1, "EVAL POLICY");
            } else {
                if (ep->key_pressed(ROE_KEY_SPACE)) paused = !paused;
                if (ep->key_pressed(ROE_KEY_RIGHT_BRACKET) && fps < 120) {
                    fps = fps * 2 > 120 ? 120 : fps * 2;
                    ep->set_target_fps(fps);
                }
                if (ep->key_pressed(ROE_KEY_LEFT_BRACKET) && fps > 1) {
                    fps = fps / 2 < 1 ? 1 : fps / 2;
                    ep->set_target_fps(fps);
                }
                reset_render();
                if (!paused || ep->key_pressed(ROE_KEY_PERIOD)) step_render((uint32_t)step++);
                char sub[64];
                snprintf(sub, sizeof(sub), "EVAL POLICY | %d FPS%s", fps, paused ? " [PAUSED]" : "");
                ep->render(pv.vec.envs, 0, last_act, last_rew, ep_num + 1, sub);
            }
        }
        ep->render_close();
        EpisodeLog fin = ep->read_log(pv.vec.envs, 0);
        if (fin.n > 0) {
            ev.episodes = (int)fin.n;
            ev.score = episode_log_score(&fin);
            ev.ret = fin.episode_return / ev.episodes;
            ev.len = fin.episode_length / ev.episodes;
        }
        pinned_vec_destroy(&pv);
        policy_runner_destroy(&runner);
    } else {
        if (cfg_int(c, "eval.num_envs") > 0) {
            double te = eval_now_sec();
            ev = evaluate(ctx, c);
            printf("roe | eval %d episodes (%d unfinished) score %.2f return %.2f length %.0f (%.2fs)\n", ev.episodes,
                   ev.unfinished, ev.score, ev.ret, ev.len, eval_now_sec() - te);
        }
        if (cfg_int(c, "eval.probe") > 0) {
            assert(!model.obs_raw && model.action_dim == 1 && model.mask_bytes == 0);
            int P = cfg_int(c, "eval.probe"), Hs = cfg_int(c, "eval.probe_steps"), R = cfg_int(c, "eval.probe_futures");
            int nth = cfg_int(c, "vec.num_threads");
            assert(nth >= 1);
            if (R < 1) {
                fprintf(stderr, "eval.probe_futures >= 1 required\n");
                exit(1);
            }
            auto par = [nth](int n, const auto& fn) {
                std::vector<std::thread> ts;
                for (int k = 0; k < nth; k++)
                    ts.emplace_back([&, k] {
                        for (int b = (int)((long)n * k / nth); b < (int)((long)n * (k + 1) / nth); b++) fn(b);
                    });
                for (auto& t : ts) t.join();
            };

            const char* out_path = cfg_str(c, "eval.probe_out");
            int n = cfg_int(c, "eval.num_envs"), A = model.A, D = model.D, L = model.gru, HD = model.gru_width;
            float g = ctx.gamma;
            GemmLane* roll_lane = gemm_lane(LANE_ROLL);

            PinnedVec pv;
            pinned_vec_create(&pv, ep, c, n, nth, ctx.seed * 7777u + 12345u);
            for (int i = 0; i < n; i++) ep->reset(pv.vec.envs, i);
            vec_pack_obs(&pv.vec);

            PolicyRunner sampler;
            policy_runner_create(&sampler, &model, *model.pm, model.bn_run, &norm, normalize_obs, ctx.obs_clip, n,
                                 roll_lane, st_roll);
            void* snap_envs = ep->alloc_envs(P);
            long hrow = (long)L * HD;
            std::vector<float> snap_q((size_t)P * A), snap_h((size_t)P * (hrow ? hrow : 1));
            std::vector<float> q_host((size_t)std::max(n, std::min(P, 512) * A * R) * A);
            std::vector<float> h_host((size_t)L * n * HD + 1);

            int got = 0;
            for (int step = 0; got < P && step < 200000; step++) {
                policy_runner_act(&sampler, pv.obs, n, 1u, (uint32_t)step, 0.0f, pv.actions, true);
                GPU_CHECK(gpuStreamSynchronize(st_roll));
                GPU_CHECK(gpuMemcpy(q_host.data(), sampler.qp->q, sizeof(float) * (long)n * A, gpuMemcpyDeviceToHost));
                if (L)
                    GPU_CHECK(gpuMemcpy(h_host.data(), sampler.h, sizeof(float) * (long)L * n * HD, gpuMemcpyDeviceToHost));
                for (int i = 0; i < n && got < P; i++) {
                    uint32_t r = pcg_hash_host((uint32_t)step * 1000003u + (uint32_t)i);
                    if (step < 20 || r % 200u != 0) continue;
                    ep->copy_env(snap_envs, got, pv.vec.envs, i);
                    memcpy(snap_q.data() + (long)got * A, q_host.data() + (long)i * A, sizeof(float) * A);
                    for (int l = 0; l < L; l++)
                        memcpy(snap_h.data() + (long)got * hrow + (long)l * HD, h_host.data() + ((long)l * n + i) * HD,
                               sizeof(float) * HD);
                    got++;
                }
                vec_step(&pv.vec);
                vec_wait(&pv.vec);
                policy_runner_reset_states(&sampler, pv.dones, pv.truncs);
            }
            pinned_vec_destroy(&pv);
            policy_runner_destroy(&sampler);

            int Pc = std::min(got, 512), B = Pc * A * R;
            PolicyRunner brancher;
            policy_runner_create(&brancher, &model, *model.pm, model.bn_run, &norm, normalize_obs, ctx.obs_clip, B,
                                 roll_lane, st_roll);
            void* be = ep->alloc_envs(B);
            float* bobs;
            int* bact;
            GPU_CHECK(gpuHostAlloc((void**)&bobs, sizeof(float) * (long)B * D));
            GPU_CHECK(gpuHostAlloc((void**)&bact, sizeof(int) * B));
            std::vector<float> brew(B), r0(B), look(B), hb((size_t)L * B * HD + 1);
            std::vector<unsigned char> bdone(B), btrunc(B), d0(B);
            std::vector<double> G(B), disc(B);
            std::vector<char> alive(B);

            FILE* f = fopen(out_path, "w");
            fprintf(f, "state,act,rep,q,look,mc,mc_avg,r0,d0,trunc_left\n");
            for (int p0 = 0; p0 < got; p0 += Pc) {
                int Bc = std::min(Pc, got - p0) * A * R;
                for (int b = 0; b < Bc; b++) {
                    int p = p0 + b / (R * A), a = (b / R) % A, rep = b % R;
                    ep->copy_env(be, b, snap_envs, p);
                    if (rep) {
                        uint32_t key = pcg_hash_host(
                            ctx.seed ^ ((uint32_t)p * 0x9E3779B9u + (uint32_t)rep * 0x85EBCA6Bu + 0x7F4A7C15u));
                        ep->reseed_noise(be, b, key);
                    }
                    EnvIO io = {bobs + (long)b * D, bact + b, &brew[b], &bdone[b], &btrunc[b]};
                    ep->bind_io(be, b, io);
                    bact[b] = a;
                    for (int l = 0; l < L; l++)
                        memcpy(hb.data() + ((long)l * B + b) * HD, snap_h.data() + (long)p * hrow + (long)l * HD,
                               sizeof(float) * HD);
                }
                if (L)
                    GPU_CHECK(gpuMemcpy(brancher.h, hb.data(), sizeof(float) * (long)L * B * HD, gpuMemcpyHostToDevice));
                par(Bc, [&](int b) {
                    ep->step_range(be, b, b + 1, NULL, 0);
                    r0[b] = brew[b], d0[b] = bdone[b] || btrunc[b];
                    G[b] = brew[b], disc[b] = g, alive[b] = !d0[b], look[b] = brew[b];
                });
                for (int k = 1; k <= Hs; k++) {
                    policy_runner_act(&brancher, bobs, Bc, 1u, (uint32_t)k, 0.0f, bact, true);
                    GPU_CHECK(gpuStreamSynchronize(st_roll));
                    GPU_CHECK(gpuMemcpy(q_host.data(), brancher.qp->q, sizeof(float) * (long)Bc * A,
                                        gpuMemcpyDeviceToHost));
                    par(Bc, [&](int b) {
                        if (k == 1 && !d0[b]) {
                            float mx = q_host[(long)b * A];
                            for (int a = 1; a < A; a++) mx = fmaxf(mx, q_host[(long)b * A + a]);
                            look[b] = r0[b] + g * mx;
                        }
                        if (!alive[b]) return;
                        ep->step_range(be, b, b + 1, NULL, 0);
                        G[b] += disc[b] * brew[b];
                        disc[b] *= g;
                        if (bdone[b] || btrunc[b]) alive[b] = 0;
                    });
                    int nalive = 0;
                    for (int b = 0; b < Bc; b++) nalive += alive[b];
                    if (!nalive) break;
                }
                for (int b = 0; b < Bc; b++) {
                    int p = p0 + b / (R * A), a = (b / R) % A, rep = b % R;
                    double avg = 0;
                    for (int k = 0; k < R; k++) avg += G[b - rep + k] / R;
                    fprintf(f, "%d,%d,%d,%.5g,%.5g,%.5g,%.5g,%.4g,%d,%d\n", p, a, rep, snap_q[(long)p * A + a], look[b],
                            G[b], avg, r0[b], d0[b], (int)alive[b]);
                }
            }
            fclose(f);
            printf("roe | probe %d states x %d actions x %d futures -> %s\n", got, A, R, out_path);
            ep->free_envs(snap_envs, P);
            ep->free_envs(be, B);
            GPU_CHECK(gpuFreeHost(bobs));
            GPU_CHECK(gpuFreeHost(bact));
            policy_runner_destroy(&brancher);
        }
        const char* sobs = cfg_str(c, "eval.score_obs");
        const char* sout = cfg_str(c, "eval.score_out");
        if (strcmp(sobs, "none") != 0 && strcmp(sout, "none") != 0) {
            assert(!model.gru && !model.obs_raw && model.action_dim == 1 && model.mask_bytes == 0);
            FILE* fi = fopen(sobs, "rb");
            assert(fi != NULL);
            fseek(fi, 0, SEEK_END);
            long bytes = ftell(fi);
            fseek(fi, 0, SEEK_SET);
            long R = bytes / (long)(sizeof(float) * model.D);
            assert(R > 0 && bytes == R * (long)(sizeof(float) * model.D));
            std::vector<float> hraw((size_t)R * model.D), hq((size_t)R * model.A);
            assert((long)fread(hraw.data(), sizeof(float), (size_t)R * model.D, fi) == R * model.D);
            fclose(fi);
            int B = 4096;
            PolicyRunner scorer;
            policy_runner_create(&scorer, &model, *model.pm, model.bn_run, &norm, normalize_obs, ctx.obs_clip, B,
                                 gemm_lane(LANE_ROLL), st_roll);
            for (long off = 0; off < R; off += B) {
                int nr = (int)std::min((long)B, R - off);
                const float* dq = policy_runner_q(&scorer, hraw.data() + off * model.D, nr, true);
                GPU_CHECK(gpuMemcpyAsync(hq.data() + off * model.A, dq, sizeof(float) * (long)nr * model.A,
                                         gpuMemcpyDeviceToHost, st_roll));
                GPU_CHECK(gpuStreamSynchronize(st_roll));
            }
            policy_runner_destroy(&scorer);
            FILE* fo = fopen(sout, "wb");
            assert(fo != NULL);
            assert((long)fwrite(hq.data(), sizeof(float), (size_t)R * model.A, fo) == R * model.A);
            fclose(fo);
            printf("roe | scored %ld panel states -> %s\n", R, sout);
        }
    }

    printf("RESULT eval_score=%.3f eval_episodes=%d eval_unfinished=%d\n", ev.score, ev.episodes, ev.unfinished);
    fflush(stdout);
    obsnorm_free(&norm);
    model_destroy(&model);
    GPU_CHECK(gpuStreamDestroy(st_roll));
    return 0;
}
