// trainer.cu — PQN training pipeline: async rollout, value refresh, HIP graph learner, telemetry.
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ckpt.h"
#include "eval.h"
#include "runner.h"
#include "trainer.h"
#include "ui.h"

#define REFRESH_ROWS 32768

static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

struct Learner {
    ad::Graph g;
    ad::Program prog;
    ad::Feed feed;
    std::vector<ad::Tensor> h0;
    const float *bn_mean = NULL, *bn_var = NULL;
    std::vector<std::string> log_names;
};

struct Trainer {
    const EnvPlugin* env;
    Config* cfg;
    Model model;
    PinnedVec pv;
    Explorer explore;
    Rollout ro[2];
    Rollout ro_prev;
    int replay_epochs, prev_valid;
    Minibatch mb;
    ObsNorm norm;
    Learner* learner;
    QProgram *q_roll, *q_ref, *q_ref_last;
    float *h_roll, *h_carry, *h_next, *h_ref;
    float* zero_flags;
    int seq_bits;
    float* log_stats;
    act_t* raw_obs;
    gpuStream_t st_roll, st_learn;
    gpuEvent_t ev_roll, ev_learn, ev_snap;
    int N, T, M, epochs, fresh_mb, RC;
    float reward_clip, reward_scale;
    float gamma, lam, al_alpha, obs_clip, obs_var_eps;
    float beta1, beta2, adam_eps, max_grad_norm;
    uint32_t seed, step_counter;
    int normalize_obs, use_graph, async;
    uint32_t *d_keys, *h_keys;
    int graph_ready[2];
    gpuGraphExec_t graph[2];
    pthread_t learner_thread;
    volatile int req_seq, done_seq, req_buf, req_iter, quit;
    volatile int req_sleepers, done_sleepers;
    int anneal_lr;
    float base_lr, min_lr_ratio;
    int* ep_step;
    double t_train0, time_limit, deadline;
    int passes;
    long total_steps;
    volatile long steps_done;
    float* h_lr;
    double t_envwait, t_infer, issue_time;
};

static void trainer_destroy(Trainer* tr) {
    GPU_CHECK(gpuDeviceSynchronize());
    for (int i = 0; i < 2; i++)
        if (tr->graph_ready[i]) gpuGraphExecDestroy(tr->graph[i]);
    if (tr->q_ref_last && tr->q_ref_last != tr->q_ref) qprog_destroy(tr->q_ref_last);
    qprog_destroy(tr->q_ref);
    qprog_destroy(tr->q_roll);
    delete tr->learner;
    for (void* p : {(void*)tr->log_stats, (void*)tr->raw_obs, (void*)tr->d_keys,
                    (void*)tr->ep_step, (void*)tr->mb.obs, (void*)tr->mb.mask, (void*)tr->mb.expl, (void*)tr->mb.act,
                    (void*)tr->mb.ret, (void*)tr->mb.done, (void*)tr->mb.trunc,
                    (void*)tr->mb.env, (void*)tr->h_roll, (void*)tr->h_carry, (void*)tr->h_next, (void*)tr->h_ref,
                    (void*)tr->zero_flags})
        if (p) GPU_CHECK(gpuFree(p));
    if (tr->h_lr) gpuFreeHost(tr->h_lr);
    if (tr->h_keys) gpuFreeHost(tr->h_keys);
    rollout_free(&tr->ro[0]);
    rollout_free(&tr->ro[1]);
    if (tr->replay_epochs > 0) rollout_free(&tr->ro_prev);
    obsnorm_free(&tr->norm);
    explorer_destroy(&tr->explore);
    pinned_vec_destroy(&tr->pv);
    model_destroy(&tr->model);
    gpuEventDestroy(tr->ev_roll);
    gpuEventDestroy(tr->ev_learn);
    gpuEventDestroy(tr->ev_snap);
    gpuStreamDestroy(tr->st_roll);
    gpuStreamDestroy(tr->st_learn);
}

static void rollout_step(Trainer* tr, Rollout* r, int t, int store_prev) {
    Model* m = &tr->model;
    int D = m->D, N = tr->N;
    PinnedVec* pv = &tr->pv;
    gpuStream_t st = tr->st_roll;
    double t0 = now_sec();
    vec_wait(&pv->vec);
    double t1 = now_sec();
    if (store_prev) {
        long o = (long)(t - 1) * N;
        k_store_step<<<nn_grid(N), NN_BLOCK, 0, st>>>(pv->rewards, pv->dones, pv->truncs, r->rew + o, r->done + o,
                                                      r->trunc + o, tr->ep_step, r->ep_step + o, N, tr->reward_clip,
                                                      tr->reward_scale);
    }
    const float *rd = NULL, *rt = NULL;
    if (m->gru && store_prev) {
        long o = (long)(t - 1) * N;
        if (t == tr->T) {
            k_gru_reset<<<nn_grid((long)m->gru * N * m->gru_width), NN_BLOCK, 0, st>>>(tr->h_roll, r->done + o,
                                                                                       r->trunc + o, m->gru, N,
                                                                                       m->gru_width);
            GPU_CHECK(gpuMemcpyAsync(tr->h_carry, tr->h_roll, sizeof(float) * (long)m->gru * N * m->gru_width,
                                     gpuMemcpyDeviceToDevice, st));
        } else {
            rd = r->done + o, rt = r->trunc + o;
        }
    }
    long slot = (long)t * N;
    unsigned char* obs = r->obs + slot * m->obs_row_bytes;
    if (tr->normalize_obs) {
        GPU_CHECK(gpuMemcpyAsync(tr->raw_obs, pv->obs_act, sizeof(act_t) * (long)N * D, gpuMemcpyHostToDevice, st));
        obsnorm_apply(&tr->norm, 1, tr->obs_clip, tr->raw_obs, (act_t*)obs, N, 1, st);
    } else {
        GPU_CHECK(gpuMemcpyAsync(obs, pv->obs_act, (size_t)N * m->obs_row_bytes, gpuMemcpyHostToDevice, st));
    }
    unsigned char* mask = m->mask_bytes > 0 ? r->mask + slot * m->mask_bytes : NULL;
    if (mask) GPU_CHECK(gpuMemcpyAsync(mask, pv->mask, (size_t)N * m->mask_bytes, gpuMemcpyHostToDevice, st));
    qprog_run(tr->q_roll, obs, st, rd ? rd : tr->zero_flags, rt ? rt : tr->zero_flags, tr->h_roll, tr->h_next, mask);
    ExploreParams ep = explorer_params(&tr->explore, tr->seed, tr->step_counter, pv->dones, pv->truncs, tr->ep_step);
    m->snap_pm->decoder->act(&tr->q_roll->prog, mask, N, &ep, r->act + slot * m->action_dim, pv->actions,
                             r->expl + slot, st);
    if (m->gru) std::swap(tr->h_roll, tr->h_next);
    GPU_CHECK(gpuEventRecord(tr->ev_roll, st));
    GPU_CHECK(gpuEventSynchronize(tr->ev_roll));
    vec_step(&pv->vec);
    tr->t_envwait += t1 - t0;
    tr->t_infer += now_sec() - t1;
}

static void prepare_targets(Trainer* tr, Rollout* r) {
    Model* m = &tr->model;
    gpuStream_t st = tr->st_learn;
    int N = tr->N;
    long total = (long)tr->T * N;
    if (!m->gru) {
        for (long off = 0; off <= total; off += tr->RC) {
            int B = off < total ? tr->RC : N;
            const QProgram* qp = B == tr->RC ? tr->q_ref : tr->q_ref_last;
            const unsigned char* mask = m->mask_bytes > 0 ? r->mask + off * m->mask_bytes : NULL;
            qprog_run(qp, r->obs + off * m->obs_row_bytes, st, NULL, NULL, NULL, NULL, mask);
            m->pm->decoder->value(&qp->prog, mask, B, r->act + off * m->action_dim, r->V + off, r->gap + off, st);
        }
    } else {
        int G = tr->RC / N;
        GPU_CHECK(gpuMemcpyAsync(tr->h_ref, r->h0, sizeof(float) * (long)m->gru * N * m->gru_width,
                                 gpuMemcpyDeviceToDevice, st));
        for (int t0 = 0; t0 <= tr->T; t0 += G) {
            int g = std::min(G, tr->T + 1 - t0);
            long off = (long)t0 * N;
            const float *d = t0 < tr->T ? r->done + off : tr->zero_flags,
                        *tc = t0 < tr->T ? r->trunc + off : tr->zero_flags;
            const QProgram* qp = g == G ? tr->q_ref : tr->q_ref_last;
            const unsigned char* mask = m->mask_bytes > 0 ? r->mask + off * m->mask_bytes : NULL;
            qprog_run(qp, r->obs + off * m->obs_row_bytes, st, d, tc, tr->h_ref, NULL, mask);
            m->pm->decoder->value(&qp->prog, mask, g * N, r->act + off * m->action_dim, r->V + off, r->gap + off, st);
        }
    }
    k_watkins_returns<<<nn_grid(N), NN_BLOCK, 0, st>>>(r->rew, r->done, r->trunc, r->V, r->gap, r->expl, r->ret,
                                                       tr->T, N, tr->gamma, tr->lam, tr->al_alpha);
}

static void learn_body(Trainer* tr, Rollout* r, int replay, int eager) {
    prepare_targets(tr, r);
    if (replay) prepare_targets(tr, &tr->ro_prev);
    uint32_t total = (uint32_t)((long)tr->T * tr->N);
    int bits = 0;
    while ((1u << bits) < total) bits++;
    int half_bits = (bits + 1) / 2;
    int nmb = total / tr->M;
    int nfresh = tr->fresh_mb, ntot = nfresh + (replay ? tr->replay_epochs * nmb : 0);
    Model* m = &tr->model;
    Minibatch* b = &tr->mb;
    Learner* hd = tr->learner;
    gpuStream_t st = tr->st_learn;
    GemmLane* learn_lane = gemm_lane(LANE_LEARN);
    for (int idx = 0; idx < ntot; idx++) {
        if (eager && tr->deadline > 0 && idx % 16 == 15) {
            GPU_CHECK(gpuStreamSynchronize(st));
            if (now_sec() > tr->deadline) break;
        }
        int fresh = idx < nfresh, j = fresh ? idx : idx - nfresh;
        int e = fresh ? j / nmb : tr->epochs + j / nmb, bi = j % nmb;
        Rollout* src = fresh ? r : &tr->ro_prev;
        int offset = bi * tr->M;
        if (m->gru)
            k_gather_seq<<<(tr->M + 7) / 8, 256, 0, st>>>(*src, *b, offset / tr->T, tr->M / tr->T, tr->seq_bits,
                                                          tr->d_keys + e);
        else
            k_gather<<<(tr->M + 7) / 8, 256, 0, st>>>(*src, *b, offset, total, half_bits, tr->d_keys + e);
        ad::Feed feed = hd->feed;
        for (size_t l = 0; l < hd->h0.size(); l++) feed.set(hd->h0[l], src->h0 + (long)l * tr->N * m->gru_width);
        bool log_stats = idx == nfresh - 1;
        hd->prog.run(st, feed, log_stats);
        if (hd->bn_mean)
            k_bn_move<<<(m->D + 127) / 128, 128, 0, st>>>(hd->bn_mean, hd->bn_var, m->bn_run, m->bn_run + m->D,
                                                          m->bn_mom, m->D);
        if (log_stats) k_add<<<1, 64, 0, st>>>(tr->log_stats, hd->prog.logs(), (int)hd->log_names.size());
        net_adam_step(&m->net, tr->beta1, tr->beta2, tr->adam_eps, tr->max_grad_norm, st);
        nm_step(&m->nm, tr->max_grad_norm, st, learn_lane);
    }
    if (tr->replay_epochs > 0) {
        Rollout* d = &tr->ro_prev;
        long S = (long)(r->T + 1) * r->N, TN = (long)r->T * r->N;
        GPU_CHECK(gpuMemcpyAsync(d->obs, r->obs, (size_t)S * r->obs_row_bytes, gpuMemcpyDeviceToDevice, st));
        if (r->mask)
            GPU_CHECK(gpuMemcpyAsync(d->mask, r->mask, (size_t)S * r->mask_bytes, gpuMemcpyDeviceToDevice, st));
        GPU_CHECK(gpuMemcpyAsync(d->act, r->act, sizeof(int) * S * r->action_dim, gpuMemcpyDeviceToDevice, st));
        GPU_CHECK(gpuMemcpyAsync(d->expl, r->expl, S, gpuMemcpyDeviceToDevice, st));
        GPU_CHECK(gpuMemcpyAsync(d->rew, r->rew, sizeof(float) * TN, gpuMemcpyDeviceToDevice, st));
        GPU_CHECK(gpuMemcpyAsync(d->done, r->done, sizeof(float) * TN, gpuMemcpyDeviceToDevice, st));
        GPU_CHECK(gpuMemcpyAsync(d->trunc, r->trunc, sizeof(float) * TN, gpuMemcpyDeviceToDevice, st));
        GPU_CHECK(gpuMemcpyAsync(d->ep_step, r->ep_step, sizeof(int) * TN, gpuMemcpyDeviceToDevice, st));
        if (r->h0)
            GPU_CHECK(gpuMemcpyAsync(d->h0, r->h0, sizeof(float) * (long)r->GL * r->N * r->H, gpuMemcpyDeviceToDevice, st));
    }
}

static void* learner_main(void* arg) {
    Trainer* tr = (Trainer*)arg;
    int seen = 0;
    for (;;) {
        seen = park_wait(&tr->req_seq, seen, &tr->req_sleepers);
        if (__atomic_load_n(&tr->quit, __ATOMIC_ACQUIRE)) break;
        int buf = tr->req_buf;
        uint32_t iter = (uint32_t)tr->req_iter;
        double t_issue = now_sec();
        if (tr->anneal_lr) {
            double p = (double)tr->steps_done / (double)tr->total_steps;
            if (tr->time_limit > 0) p = fmax(p, (now_sec() - tr->t_train0) / tr->time_limit);
            p = fmin(fmax(p, 0.0), 1.0);
            float f = tr->min_lr_ratio + (1.0f - tr->min_lr_ratio) * 0.5f * (1.0f + cosf((float)M_PI * (float)p));
            *tr->h_lr = tr->base_lr * f;
            GPU_CHECK(gpuMemcpyAsync(tr->model.net.lr, tr->h_lr, sizeof(float), gpuMemcpyHostToDevice, tr->st_learn));
        }
        GPU_CHECK(gpuStreamWaitEvent(tr->st_learn, tr->ev_snap));
        int nk = tr->epochs + tr->replay_epochs;
        for (int e = 0; e < nk; e++) tr->h_keys[e] = pcg_hash_host(tr->seed * 7919u + iter * 104729u + e);
        GPU_CHECK(gpuMemcpyAsync(tr->d_keys, tr->h_keys, sizeof(uint32_t) * nk, gpuMemcpyHostToDevice, tr->st_learn));
        int replay = tr->replay_epochs > 0 && tr->prev_valid;
        if (!tr->use_graph || tr->passes == 0 || (tr->replay_epochs > 0 && !replay)) {
            learn_body(tr, &tr->ro[buf], replay, 1);
        } else {
            if (!tr->graph_ready[buf]) {
                GPU_CHECK(gpuStreamSynchronize(tr->st_learn));
                gpuGraph_t g;
                GPU_CHECK(gpuStreamBeginCapture(tr->st_learn));
                learn_body(tr, &tr->ro[buf], replay, 0);
                GPU_CHECK(gpuStreamEndCapture(tr->st_learn, &g));
                GPU_CHECK(gpuGraphInstantiate(&tr->graph[buf], g));
                GPU_CHECK(gpuGraphDestroy(g));
                tr->graph_ready[buf] = 1;
            }
            GPU_CHECK(gpuGraphLaunch(tr->graph[buf], tr->st_learn));
        }
        tr->prev_valid = 1;
        tr->passes++;
        GPU_CHECK(gpuEventRecord(tr->ev_learn, tr->st_learn));
        tr->issue_time += now_sec() - t_issue;
        __atomic_store_n(&tr->done_seq, seen, __ATOMIC_SEQ_CST);
        park_wake(&tr->done_seq, &tr->done_sleepers, 1);
    }
    return NULL;
}

static void learner_post(Trainer* tr, int buf, int iter) {
    tr->req_buf = buf;
    tr->req_iter = iter;
    __atomic_fetch_add(&tr->req_seq, 1, __ATOMIC_SEQ_CST);
    park_wake(&tr->req_seq, &tr->req_sleepers, 1);
}

static void learner_wait(Trainer* tr) {
    int req = __atomic_load_n(&tr->req_seq, __ATOMIC_ACQUIRE), d;
    while ((d = __atomic_load_n(&tr->done_seq, __ATOMIC_ACQUIRE)) != req)
        park_wait(&tr->done_seq, d, &tr->done_sleepers);
    GPU_CHECK(gpuEventSynchronize(tr->ev_learn));
}

int run_train(const EnvPlugin* ep, Config* c) {
    int render = cfg_int(c, "base.render");
    if (render && !ep->has_render) {
        fprintf(stderr, "render: %s defines no raylib renderer (ENV_RENDER) or raylib was not linked\n", ep->name);
        return 1;
    }
    double t_start = now_sec();
    Trainer tr;
    memset(&tr, 0, sizeof(tr));
    tr.env = ep;
    tr.cfg = c;
    tr.seed = (uint32_t)cfg_int(c, "base.seed");
    tr.N = cfg_int(c, "vec.num_envs");
    tr.T = cfg_int(c, "train.horizon");
    tr.M = cfg_int(c, "train.minibatch_size");
    tr.replay_epochs = cfg_int(c, "train.replay_epochs");
    tr.gamma = cfg_float(c, "train.gamma");
    tr.reward_clip = cfg_float(c, "train.reward_clip");
    tr.reward_scale = cfg_float(c, "train.reward_scale");
    tr.lam = cfg_float(c, "train.lambda");
    tr.al_alpha = cfg_float(c, "pqn.al_alpha");
    tr.beta1 = cfg_float(c, "train.adam_beta1");
    tr.beta2 = cfg_float(c, "train.adam_beta2");
    tr.adam_eps = cfg_float(c, "train.adam_eps");
    tr.max_grad_norm = cfg_float(c, "train.max_grad_norm");
    tr.normalize_obs = cfg_int(c, "train.normalize_obs");
    tr.use_graph = cfg_int(c, "base.graphs");
    tr.async = cfg_int(c, "base.async");
    tr.anneal_lr = cfg_int(c, "train.anneal_lr");
    tr.base_lr = cfg_float(c, "train.learning_rate");
    tr.min_lr_ratio = cfg_float(c, "train.min_lr_ratio");
    tr.time_limit = cfg_num(c, "train.time_limit");
    tr.total_steps = (long)cfg_num(c, "train.total_steps");
    tr.obs_clip = cfg_float(c, "train.obs_clip");
    tr.obs_var_eps = cfg_float(c, "train.obs_var_eps");
    if ((long)tr.T * tr.N % tr.M) {
        fprintf(stderr, "minibatch_size must divide horizon * num_envs\n");
        exit(1);
    }
    int nmb = (int)((long)tr.T * tr.N / tr.M);
    float ep_cfg = cfg_float(c, "train.epochs");
    tr.fresh_mb = (int)floor((double)ep_cfg * nmb + 1e-6);
    if (tr.fresh_mb < 1) {
        fprintf(stderr, "train.epochs (%g) gives no minibatch (%d per epoch)\n", ep_cfg, nmb);
        exit(1);
    }
    tr.epochs = (tr.fresh_mb + nmb - 1) / nmb;

    int lo, hi;
    GPU_CHECK(gpuStreamPriorityRange(&lo, &hi));
    GPU_CHECK(gpuStreamCreatePrio(&tr.st_roll, hi));
    GPU_CHECK(gpuStreamCreatePrio(&tr.st_learn, lo));
    gemm_init();
    GPU_CHECK(gpuEventCreate(&tr.ev_roll));
    GPU_CHECK(gpuEventCreate(&tr.ev_learn));
    GPU_CHECK(gpuEventCreate(&tr.ev_snap));
    GPU_CHECK(gpuEventRecord(tr.ev_snap, tr.st_roll));

    model_create(&tr.model, ep, c, tr.seed, gemm_lane(LANE_LEARN));
    Model* m = &tr.model;
    int D = m->D, H = m->hidden, N = tr.N, T = tr.T, M = tr.M;

    pinned_vec_create(&tr.pv, ep, c, N, cfg_int(c, "vec.num_threads"), tr.seed);
    explorer_create(&tr.explore, c, N);
    if (tr.explore.ez_depth != 0.0f && (m->action_dim > 1 || m->mask_bytes > 0)) {
        fprintf(stderr, "pqn.ez_depth > 0 is only supported for unmasked single-discrete actions\n");
        exit(1);
    }
    if (!m->obs_raw) obsnorm_create(&tr.norm, D);
    if (m->gru && (M % T || N % (M / T))) {
        fprintf(stderr, "model.trunk = mingru: horizon must divide minibatch_size, and minibatch_size / horizon "
                        "must divide num_envs (minibatches are whole env sequences)\n");
        exit(1);
    }
    int rh = m->gru ? m->gru_width : H;
    rollout_alloc(&tr.ro[0], T, N, m->obs_row_bytes, m->action_dim, m->mask_bytes, rh, m->gru);
    rollout_alloc(&tr.ro[1], T, N, m->obs_row_bytes, m->action_dim, m->mask_bytes, rh, m->gru);
    if (tr.replay_epochs > 0)
        rollout_alloc(&tr.ro_prev, T, N, m->obs_row_bytes, m->action_dim, m->mask_bytes, rh, m->gru);

    Minibatch* b = &tr.mb;
    b->M = M;
    GPU_CHECK(gpuMalloc(&b->obs, (size_t)M * m->obs_row_bytes));
    if (m->mask_bytes > 0) GPU_CHECK(gpuMalloc(&b->mask, (size_t)M * m->mask_bytes));
    if (m->pm->decoder->needs_expl_in_loss()) GPU_CHECK(gpuMalloc(&b->expl, (size_t)M));
    GPU_CHECK(gpuMalloc(&b->act, sizeof(int) * (long)M * m->action_dim));
    GPU_CHECK(gpuMalloc(&b->ret, sizeof(float) * M));
    GPU_CHECK(gpuMalloc(&b->done, sizeof(float) * M));
    GPU_CHECK(gpuMalloc(&b->trunc, sizeof(float) * M));
    GPU_CHECK(gpuMalloc(&tr.ep_step, sizeof(int) * N));
    GPU_CHECK(gpuMemset(tr.ep_step, 0, sizeof(int) * N));
    if (m->gru) {
        GPU_CHECK(gpuMalloc(&b->env, sizeof(int) * (M / T)));
        long hs = (long)m->gru * N * m->gru_width;
        for (float** p : {&tr.h_roll, &tr.h_carry, &tr.h_next, &tr.h_ref}) {
            GPU_CHECK(gpuMalloc(p, sizeof(float) * hs));
            GPU_CHECK(gpuMemset(*p, 0, sizeof(float) * hs));
        }
        GPU_CHECK(gpuMalloc(&tr.zero_flags, sizeof(float) * N));
        GPU_CHECK(gpuMemset(tr.zero_flags, 0, sizeof(float) * N));
        while ((1 << (2 * tr.seq_bits)) < N) tr.seq_bits++;
    }

    tr.RC = M;
    while ((long)tr.RC * 2 <= REFRESH_ROWS && ((long)T * N) % ((long)tr.RC * 2) == 0) tr.RC *= 2;
    if (m->gru) {
        tr.RC = N * (REFRESH_ROWS >= N ? REFRESH_ROWS / N : 1);
        while (((long)T * N) % tr.RC) tr.RC -= N;
    }
    if (!m->obs_raw) GPU_CHECK(gpuMalloc(&tr.raw_obs, sizeof(act_t) * (long)N * m->D));
    GPU_CHECK(gpuHostAlloc((void**)&tr.h_lr, sizeof(float)));
    int nkeys = tr.epochs + tr.replay_epochs;
    GPU_CHECK(gpuMalloc(&tr.d_keys, sizeof(uint32_t) * nkeys));
    GPU_CHECK(gpuHostAlloc((void**)&tr.h_keys, sizeof(uint32_t) * nkeys));

    Learner* hd = tr.learner = new Learner;
    TrainGraph tg = pqn_loss(hd->g, *m->pm, tr.M, m->gru ? tr.T : 1, tr.N);
    hd->feed.set(tg.obs, b->obs)
        .set(tg.batch.act, b->act)
        .set(tg.batch.ret, b->ret)
        .set(tg.batch.trunc, b->trunc)
        .set(tg.batch.enc_tab, m->enc_tab);
    if (tg.batch.mask.g_) hd->feed.set(tg.batch.mask, b->mask);
    if (tg.batch.expl.g_) hd->feed.set(tg.batch.expl, b->expl);
    if (tg.batch.done.g_) hd->feed.set(tg.batch.done, b->done);
    if (tg.env.g_) hd->feed.set(tg.env, b->env);
    hd->h0 = std::move(tg.h0);
    hd->prog = ad::Program::compile(hd->g, tg.loss, {&m->reg->group("net")}, {}, tr.st_learn, gemm_lane(LANE_LEARN));
    hd->log_names = hd->prog.log_names();
    if (const char* path = getenv("AD_DUMP")) {
        FILE* f = fopen(path, "w");
        if (f) fputs(hd->prog.dump().c_str(), f), fclose(f);
    }
    if (m->pm->bn) {
        hd->bn_mean = (const float*)hd->prog.output("bn_mean");
        hd->bn_var = (const float*)hd->prog.output("bn_var");
    }

    using Seq = ad::Graph::SeqLayout;
    tr.q_roll = qprog_create(m, *m->snap_pm, m->snap_bn_run, N, N, gemm_lane(LANE_ROLL), tr.st_roll, Seq::Step);
    tr.q_ref = qprog_create(m, *m->pm, m->bn_run, tr.RC, N, gemm_lane(LANE_LEARN), tr.st_learn, Seq::Slots);
    tr.q_ref_last = tr.RC == N
                        ? tr.q_ref
                        : qprog_create(m, *m->pm, m->bn_run, N, N, gemm_lane(LANE_LEARN), tr.st_learn, Seq::Slots);
    GPU_CHECK(gpuMalloc(&tr.log_stats, sizeof(float) * tr.learner->log_names.size()));
    GPU_CHECK(gpuMemset(tr.log_stats, 0, sizeof(float) * tr.learner->log_names.size()));
    model_snapshot(m, 0);
    GPU_CHECK(gpuDeviceSynchronize());

    const char* load = cfg_str(c, "base.load");
    const char* save = cfg_str(c, "base.save");
    int save_every = cfg_int(c, "base.save_every");
    int saving = strcmp(save, "none") != 0;
    CkptMeta ck = {};
    int loaded = strcmp(load, "none") != 0;
    if (loaded) {
        ck = ckpt_load(load, ep, m, &tr.norm, tr.normalize_obs, tr.st_roll);
        tr.step_counter = ck.step_counter;
    }

    long total_steps = (long)cfg_num(c, "train.total_steps");
    long per_iter = (long)tr.T * tr.N;
    int iters = (int)((total_steps + per_iter - 1) / per_iter);
    int log_every = cfg_int(c, "base.log_every");
    double target_score = cfg_num(c, "base.target_score");

    printf("roe | env %s | obs %d act %d | envs %d T %d M %d epochs %.3g | iters %d | async %d\n", ep->name, m->D,
           m->A, tr.N, tr.T, tr.M, (double)tr.fresh_mb / nmb, iters, tr.async);
    printf("roe | params %ld | learner %zu launches, arena %.2f MB\n", m->net.ps.n, tr.learner->prog.num_launches(),
           (double)tr.learner->prog.arena_bytes() / (1024.0 * 1024.0));

    if (getenv("AD_PROFILE")) {
        // Seed minibatch with valid reset states + legal greedy actions so custom codecs profile realistic data.
        GPU_CHECK(gpuMemcpyAsync(tr.ro[0].obs, tr.pv.obs_act, (size_t)tr.N * m->obs_row_bytes, gpuMemcpyHostToDevice,
                                 tr.st_learn));
        if (tr.ro[0].mask)
            GPU_CHECK(gpuMemcpyAsync(tr.ro[0].mask, tr.pv.mask, (size_t)tr.N * m->mask_bytes, gpuMemcpyHostToDevice,
                                     tr.st_learn));
        qprog_run(tr.q_roll, tr.ro[0].obs, tr.st_learn, tr.zero_flags, tr.zero_flags, tr.h_roll, tr.h_next,
                  tr.ro[0].mask);
        ExploreParams ep{};
        m->snap_pm->decoder->act(&tr.q_roll->prog, tr.ro[0].mask, tr.N, &ep, tr.ro[0].act, NULL, NULL, tr.st_learn);
        for (int off = 0; off < tr.M; off += tr.N) {
            int k = std::min(tr.N, tr.M - off);
            GPU_CHECK(gpuMemcpyAsync(b->obs + (size_t)off * m->obs_row_bytes, tr.ro[0].obs,
                                     (size_t)k * m->obs_row_bytes, gpuMemcpyDeviceToDevice, tr.st_learn));
            if (b->mask)
                GPU_CHECK(gpuMemcpyAsync(b->mask + (size_t)off * m->mask_bytes, tr.ro[0].mask,
                                         (size_t)k * m->mask_bytes, gpuMemcpyDeviceToDevice, tr.st_learn));
            GPU_CHECK(gpuMemcpyAsync(b->act + (long)off * m->action_dim, tr.ro[0].act,
                                     sizeof(int) * (long)k * m->action_dim, gpuMemcpyDeviceToDevice, tr.st_learn));
        }
        GPU_CHECK(gpuMemsetAsync(b->ret, 0, sizeof(float) * tr.M, tr.st_learn));
        if (b->expl) GPU_CHECK(gpuMemsetAsync(b->expl, 0, (size_t)tr.M, tr.st_learn));
        GPU_CHECK(gpuMemsetAsync(b->done, 0, sizeof(float) * tr.M, tr.st_learn));
        GPU_CHECK(gpuMemsetAsync(b->trunc, 0, sizeof(float) * tr.M, tr.st_learn));
        if (b->env) GPU_CHECK(gpuMemsetAsync(b->env, 0, sizeof(int) * (tr.M / tr.T), tr.st_learn));
        ad::Feed pfeed = hd->feed;
        for (size_t l = 0; l < hd->h0.size(); l++) pfeed.set(hd->h0[l], tr.ro[0].h0 + (long)l * tr.N * m->gru_width);
        int passes = std::max(atoi(getenv("AD_PROFILE")), 1);
        auto prof = hd->prog.profile(tr.st_learn, pfeed, true, passes);
        double tot = 0.0;
        for (const auto& lp : prof) tot += lp.ms;
        printf("roe | AD_PROFILE learner minibatch: %zu launches, arena %.2f MB, total %.3f ms (%s)\n", prof.size(),
               (double)hd->prog.arena_bytes() / (1024.0 * 1024.0), tot,
               passes > 1 ? "median of warm passes" : "one cold pass");
        std::map<std::string, std::array<double, 3>> kinds;  // launches, ms, bytes
        for (const auto& lp : prof) {
            std::string a = lp.about.rfind("log ", 0) == 0 ? lp.about.substr(4) : lp.about;
            std::string kind = a.substr(0, a.find(' '));
            if (kind == "gemm" || kind == "bmm") kind = a.substr(0, a.find(' ', kind.size() + 1));
            auto& v = kinds[kind];
            v[0] += 1, v[1] += lp.ms, v[2] += lp.bytes;
        }
        for (const auto& [kind, v] : kinds)
            printf("  %-10s %3.0f launches %7.3f ms (%5.1f%%) %6.0f GB/s\n", kind.c_str(), v[0], v[1],
                   tot > 0 ? 100.0 * v[1] / tot : 0.0, v[1] > 0 ? v[2] / v[1] * 1e-6 : 0.0);
        std::sort(prof.begin(), prof.end(),
                  [](const ad::LaunchProfile& a, const ad::LaunchProfile& b) { return a.ms > b.ms; });
        for (const auto& lp : prof)
            printf("  %6.3f ms (%5.1f%%) %5.0f GB/s  %-8s grid=%-5d  %s\n", lp.ms, tot > 0 ? 100.0 * lp.ms / tot : 0.0,
                   lp.ms > 0 ? lp.bytes / lp.ms * 1e-6 : 0.0, lp.name.c_str(), lp.grid, lp.about.c_str());
        fflush(stdout);
    }
    if (cfg_int(c, "base.dry_run")) {
        const auto& specs = m->reg->specs(m->reg->group("net"));
        for (const ad::ParamSpec& s : specs)
            printf("  param %-28s [%d, %d] off=%ld\n", s.path.c_str(), s.rows, s.cols, s.offset);
        printf("roe | dry_run complete (%.2fs)\n", now_sec() - t_start);
        trainer_destroy(&tr);
        return 0;
    }

    JsonlLogger jlog;
    jlog.open(cfg_str(c, "base.jsonl"), ep->name, c, m->net.ps.n, tr.learner->prog.num_launches(),
              tr.learner->prog.arena_bytes());

    if (tr.normalize_obs && !loaded) {
        GPU_CHECK(gpuMemcpyAsync(tr.raw_obs, tr.pv.obs_act, sizeof(act_t) * (long)tr.N * m->D, gpuMemcpyHostToDevice,
                                 tr.st_roll));
        obsnorm_apply(&tr.norm, 1, tr.obs_clip, tr.raw_obs, (act_t*)tr.ro[0].obs, tr.N, 1, tr.st_roll);
        obsnorm_merge(&tr.norm, tr.obs_var_eps, tr.st_roll);
    }
    rollout_step(&tr, &tr.ro[0], 0, 0);
    tr.step_counter++;

    pthread_create(&tr.learner_thread, NULL, learner_main, &tr);
    double t_train0 = now_sec() - ck.train_seconds;
    tr.t_train0 = t_train0;
    if (tr.time_limit > 0) tr.deadline = t_train0 + tr.time_limit;
    double score_ema = NAN, rollout_time = 0, wait_time = 0, solved_at = -1, last_score = NAN;
    EpisodeLog window = {};
    EpisodeLog rung[4] = {};
    Tui tui_ui;
    bool tui = isatty(fileno(stdout));
    if (tui) {
        TuiMeta tm;
        tm.env_name = ep->name;
        tm.trunk = cfg_str(c, "model.trunk");
        tm.default_metric = cfg_str(c, "sweep.metric");
        tm.params = m->net.ps.n;
        tm.total_steps = total_steps;
        tm.N = tr.N;
        tm.T = tr.T;
        tm.M = tr.M;
        tm.iters = iters;
        tm.time_limit = tr.time_limit;
        tm.eps_max = tr.explore.eps_max;
        tm.eps_ratio = tr.explore.eps_ratio;
        tm.t_start = t_start;
        tm.t_train0 = t_train0;
        for (int i = 0; i < ep->stats_n; i++) tm.stat_names.push_back(ep->stat_names[i]);
        tm.log_names = tr.learner->log_names;
        tui_ui.start(tm);
    }
    int nl = (int)tr.learner->log_names.size();
    std::vector<double> jlog_stats(nl, 0.0);
    int drained_passes = 0, jlog_passes = 0;
    double last_stats_t = t_train0;
    long steps = ck.steps;
    tr.steps_done = steps;
    int cur = 0, pending = -1, last_trained = -1;
    double time_limit = tr.time_limit, last_iter = 0;
    int stop_iter = cfg_int(c, "analysis.stop_iter");
    bool win_open = false;
    if (render) {
        ep->render_init();
        ep->set_target_fps(0);
        win_open = true;
    }

    int it;
    for (it = ck.iter; it < iters; it++) {
        if (tui && tui_ui.stop_requested()) break;
        if (stop_iter > 0 && it >= stop_iter) break;
        if (time_limit > 0 && now_sec() - t_train0 + last_iter > time_limit) break;
        double t0 = now_sec();
        if (tr.async && pending >= 0) {
            int capturing = tr.use_graph && tr.passes > 0 && (tr.replay_epochs == 0 || tr.prev_valid) &&
                            !tr.graph_ready[pending];
            if (capturing) GPU_CHECK(gpuStreamSynchronize(tr.st_roll));
            learner_post(&tr, pending, it - 1);
            last_trained = pending;
            if (capturing) {
                int req = __atomic_load_n(&tr.req_seq, __ATOMIC_ACQUIRE), d;
                while ((d = __atomic_load_n(&tr.done_seq, __ATOMIC_ACQUIRE)) != req)
                    park_wait(&tr.done_seq, d, &tr.done_sleepers);
            }
        }
        Rollout* r = &tr.ro[cur];
        for (int t = 1; t <= tr.T; t++) {
            rollout_step(&tr, r, t, 1);
            tr.step_counter++;
        }
        if (tr.normalize_obs) obsnorm_merge(&tr.norm, tr.obs_var_eps, tr.st_roll);
        explorer_update_depth(&tr.explore, r->ep_step, (long)tr.T * tr.N, tr.st_roll);
        GPU_CHECK(gpuStreamSynchronize(tr.st_roll));
        double t1 = now_sec();
        rollout_time += t1 - t0;
        if (tr.async) {
            if (pending >= 0 && it > 0) learner_wait(&tr);
            pending = cur;
        } else {
            learner_post(&tr, cur, it);
            last_trained = cur;
            learner_wait(&tr);
        }
        model_snapshot(m, tr.st_roll);
        Rollout* dst = &tr.ro[cur ^ 1];
        if (dst->h0)
            GPU_CHECK(gpuMemcpyAsync(dst->h0, tr.h_carry, sizeof(float) * r->GL * tr.N * r->H, gpuMemcpyDeviceToDevice,
                                     tr.st_roll));
        GPU_CHECK(gpuMemcpyAsync(dst->obs, r->obs + (long)tr.T * tr.N * r->obs_row_bytes,
                                 (size_t)tr.N * r->obs_row_bytes, gpuMemcpyDeviceToDevice, tr.st_roll));
        if (r->mask)
            GPU_CHECK(gpuMemcpyAsync(dst->mask, r->mask + (long)tr.T * tr.N * r->mask_bytes,
                                     (size_t)tr.N * r->mask_bytes, gpuMemcpyDeviceToDevice, tr.st_roll));
        GPU_CHECK(gpuMemcpyAsync(dst->act, r->act + (long)tr.T * tr.N * r->action_dim,
                                 sizeof(int) * (long)tr.N * r->action_dim, gpuMemcpyDeviceToDevice, tr.st_roll));
        GPU_CHECK(gpuMemcpyAsync(dst->expl, r->expl + (long)tr.T * tr.N, tr.N, gpuMemcpyDeviceToDevice, tr.st_roll));
        GPU_CHECK(gpuEventRecord(tr.ev_snap, tr.st_roll));
        double t2 = now_sec();
        wait_time += t2 - t1;
        last_iter = t2 - t0;
        steps += per_iter;
        tr.steps_done = steps;
        cur ^= 1;

        vec_wait(&tr.pv.vec);
        if (win_open) {
            if (ep->window_should_close()) {
                ep->render_close();
                win_open = false;
            } else {
                int idx = tr.N - 1;
                ep->render(tr.pv.vec.envs, idx, tr.pv.actions[(long)idx * m->action_dim], tr.pv.rewards[idx], it + 1,
                           "TRAIN LIVE (greedy env)");
            }
        }
        EpisodeLog iter_rung[4] = {};
        for (int i = 0; i < tr.N; i++) {
            EpisodeLog lg = ep->read_log(tr.pv.vec.envs, i);
            int q = (int)((long)i * 4 / tr.N);
            episode_log_add(&iter_rung[q], &lg, 1);
            episode_log_add(&rung[q], &lg, 1);
        }
        EpisodeLog el = vec_drain_log(&tr.pv.vec);
        episode_log_add(&window, &el, 1);
        if (el.n > 0) {
            last_score = episode_log_score(&el);
            score_ema = isnan(score_ema) ? last_score : 0.8 * score_ema + 0.2 * last_score;
        }
        double now = now_sec(), train = now - t_train0;
        if (solved_at < 0 && !isnan(last_score) && last_score >= target_score && el.n >= 32) {
            solved_at = train;
            if (tui) tui_ui.note("solved at %.1fs (it %d)", solved_at, it + 1);
        }
        double progress = fmin(fmax((double)(it + 1) / iters, time_limit > 0 ? train / time_limit : 0), 1.0);
        double cur_lr = tr.anneal_lr ? *tr.h_lr : (double)tr.base_lr;
        bool log_due = (it + 1) % log_every == 0 || it == iters - 1;
        bool drain_gpu = log_due || (tui && now - last_stats_t >= 0.4);
        if (drain_gpu && tr.passes > drained_passes) {
            std::vector<float> lv(nl);
            GPU_CHECK(gpuMemcpy(lv.data(), tr.log_stats, sizeof(float) * nl, gpuMemcpyDeviceToHost));
            GPU_CHECK(gpuMemsetAsync(tr.log_stats, 0, sizeof(float) * nl, tr.st_learn));
            int dp = tr.passes - drained_passes;
            drained_passes = tr.passes;
            last_stats_t = now;
            std::vector<double> avg(nl);
            for (int i = 0; i < nl; i++) {
                jlog_stats[i] += (double)lv[i];
                avg[i] = (double)lv[i] / ((double)dp * tr.M);
            }
            jlog_passes += dp;
            if (tui) tui_ui.push_losses(avg);
        }
        if (tui) {
            tui_ui.push_iter(it + 1, steps, train, now - t_start, progress, cur_lr, tr.t_envwait,
                             tr.t_infer, wait_time, solved_at, el, iter_rung);
        }
        if (log_due) {
            double denom = jlog_passes > 0 ? (double)jlog_passes * tr.M : 1.0;
            LogTick k = {it + 1,
                         iters,
                         steps,
                         total_steps,
                         now - t_start,
                         train,
                         progress,
                         steps / fmax(train, 1e-9),
                         episode_log_score(&window),
                         window.n,
                         window.episode_return / window.n,
                         window.episode_length / window.n,
                         solved_at,
                         tr.anneal_lr ? *tr.h_lr : NAN,
                         rollout_time,
                         tr.t_envwait,
                         tr.t_infer,
                         wait_time,
                         {},
                         {}};
            for (int i = 0; i < nl; i++)
                k.stats.push_back({tr.learner->log_names[i], jlog_passes > 0 ? jlog_stats[i] / denom : NAN});
            for (int i = 0; i < ep->stats_n; i++)
                k.env_stats.push_back({ep->stat_names[i], window.n > 0 ? window.stat[i] / window.n : NAN});
            if (!tui) log_line(k);
            jlog.tick(k);
            window = EpisodeLog{};
            std::fill(jlog_stats.begin(), jlog_stats.end(), 0.0);
            jlog_passes = 0;
        }
        if (saving && save_every > 0 && (it + 1) % save_every == 0 && it + 1 < iters) {
            ckpt_save(save, ep, c, m, &tr.norm, tr.normalize_obs, {steps, it + 1, tr.step_counter, now_sec() - t_train0},
                      tui);
            if (tui) tui_ui.note("saved %s (it %d)", save, it + 1);
        }
    }

    if (tr.async && pending >= 0 && !(tr.deadline > 0 && now_sec() > tr.deadline)) {
        double t0 = now_sec();
        learner_post(&tr, pending, it);
        last_trained = pending;
        learner_wait(&tr);
        wait_time += now_sec() - t0;
    }
    __atomic_store_n(&tr.quit, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&tr.req_seq, 1, __ATOMIC_SEQ_CST);
    park_wake(&tr.req_seq, &tr.req_sleepers, 1);
    pthread_join(tr.learner_thread, NULL);
    double t_end = now_sec();

    double expl_rate = 0, cut_rate = 0, expl_t_p50 = 0, expl_t_p90 = 0, expl_suffix = 0, expl_surv4 = 0;
    if (last_trained >= 0) {
        Rollout* lr = &tr.ro[last_trained];
        long TN = (long)tr.T * tr.N;
        std::vector<unsigned char> hexpl(TN);
        std::vector<float> hdone(TN), htrunc(TN);
        std::vector<int> heps(TN);
        GPU_CHECK(gpuMemcpy(hexpl.data(), lr->expl, TN, gpuMemcpyDeviceToHost));
        GPU_CHECK(gpuMemcpy(hdone.data(), lr->done, sizeof(float) * TN, gpuMemcpyDeviceToHost));
        GPU_CHECK(gpuMemcpy(htrunc.data(), lr->trunc, sizeof(float) * TN, gpuMemcpyDeviceToHost));
        GPU_CHECK(gpuMemcpy(heps.data(), lr->ep_step, sizeof(int) * TN, gpuMemcpyDeviceToHost));
        std::vector<int> et;
        et.reserve(TN / 8);
        long n_expl = 0, n_surv4 = 0, n_surv4_den = 0, suf_sum = 0;
        for (int n = 0; n < tr.N; n++) {
            for (int t = 0; t < tr.T; t++) {
                long i = (long)t * tr.N + n;
                if (!hexpl[i]) continue;
                n_expl++;
                et.push_back(heps[i]);
                int suf = 0;
                if (hdone[i] == 0.0f && htrunc[i] == 0.0f) {
                    for (int t2 = t + 1; t2 < tr.T; t2++) {
                        long j = (long)t2 * tr.N + n;
                        if (hexpl[j] || htrunc[j] > 0.0f) break;
                        suf++;
                        if (hdone[j] > 0.0f) break;
                    }
                }
                suf_sum += suf;
                if (t + 4 < tr.T) {
                    n_surv4_den++;
                    bool died = false;
                    for (int k = 0; k < 4; k++) {
                        long j = (long)(t + k) * tr.N + n;
                        if (hdone[j] > 0.0f) { died = true; break; }
                        if (htrunc[j] > 0.0f) break;
                    }
                    if (!died) n_surv4++;
                }
            }
        }
        expl_rate = (double)n_expl / TN;
        cut_rate = expl_rate;
        if (!et.empty()) {
            std::sort(et.begin(), et.end());
            expl_t_p50 = et[et.size() / 2];
            expl_t_p90 = et[(size_t)(et.size() * 0.9)];
            expl_suffix = (double)suf_sum / n_expl;
        }
        if (n_surv4_den > 0) expl_surv4 = (double)n_surv4 / n_surv4_den;
    }

    if (saving) {
        ckpt_save(save, ep, c, m, &tr.norm, tr.normalize_obs, {steps, it, tr.step_counter, t_end - t_train0}, tui);
        if (tui) tui_ui.note("saved %s (it %d)", save, it);
    }
    vec_wait(&tr.pv.vec);
    EvalResult ev = {0, 0, 0, 0, 0};
    double eval_s = 0;
    int eval_n = cfg_int(c, "eval.num_envs");
    if (eval_n > 0) {
        if (tui) tui_ui.set_eval(eval_n);
        double te = now_sec();
        EvalCtx ectx{ep,          m,           &tr.norm,       tr.normalize_obs, tr.obs_clip,          tr.gamma,
                     tr.reward_clip, tr.reward_scale, tr.explore.eps_max, tr.explore.eps_ratio, tr.seed, tr.st_roll,
                     tui ? &tui_ui : nullptr};
        ev = evaluate(ectx, c);
        eval_s = now_sec() - te;
    } else if (tui) {
        tui_ui.stop();
    }
    if (saving && tui) printf("roe | saved %s (it %d, steps %ld)\n", save, it, steps);
    printf("roe | train %.2fs (rollout %.2fs [env wait %.2fs, inference %.2fs], learner wait %.2fs, "
           "learner issue %.2fs) total %.2fs | steps %ld | sps %.0f\n",
           t_end - t_train0, rollout_time, tr.t_envwait, tr.t_infer, wait_time, tr.issue_time, t_end - t_start, steps,
           steps / fmax(t_end - t_train0, 1e-9));
    if (ep->stats_n > 0) {
        for (int qr = 0; qr < 4; qr++) {
            EpisodeLog& l = rung[qr];
            if (l.n < 1) continue;
            auto e_at = [&](long row) {
                return tr.explore.eps_ratio < 1.0f && tr.N > 1
                           ? tr.explore.eps_max * powf(tr.explore.eps_ratio, (float)row / (tr.N - 1))
                           : tr.explore.eps_max;
            };
            printf("roe | train eps %.3g..%.3g (%.0f episodes) score %.2f:", e_at((long)qr * tr.N / 4),
                   e_at((long)(qr + 1) * tr.N / 4 - 1), l.n, l.score / l.n);
            for (int k = 0; k < ep->stats_n; k++) printf(" %s %.3g", ep->stat_names[k], l.stat[k] / l.n);
            printf("\n");
        }
    }
    if (eval_n > 0) {
        printf("roe | eval %d episodes (%d unfinished) score %.2f return %.2f length %.0f (%.2fs)\n", ev.episodes,
               ev.unfinished, ev.score, ev.ret, ev.len, eval_s);
    }

    double train_s = t_end - t_train0, total_s = t_end - t_start, sps = steps / fmax(train_s, 1e-9);
    printf("RESULT train_seconds=%.3f total_seconds=%.3f steps=%ld sps=%.1f solved_seconds=%.3f "
           "train_score_ema=%.2f eval_score=%.3f eval_episodes=%d eval_unfinished=%d "
           "expl_rate=%.4f cut_rate=%.4f expl_t_p50=%.1f expl_t_p90=%.1f expl_suffix_len=%.2f expl_surv4=%.4f\n",
           train_s, total_s, steps, sps, solved_at, score_ema, ev.score, ev.episodes, ev.unfinished, expl_rate,
           cut_rate, expl_t_p50, expl_t_p90, expl_suffix, expl_surv4);
    fflush(stdout);
    jlog.result({{"train_seconds", train_s},
                 {"total_seconds", total_s},
                 {"steps", (double)steps},
                 {"sps", sps},
                 {"solved_seconds", solved_at},
                 {"train_score_ema", score_ema},
                 {"eval_score", ev.score},
                 {"eval_episodes", (double)ev.episodes},
                 {"eval_unfinished", (double)ev.unfinished},
                 {"expl_rate", expl_rate},
                 {"cut_rate", cut_rate},
                 {"expl_t_p50", expl_t_p50},
                 {"expl_t_p90", expl_t_p90},
                 {"expl_suffix_len", expl_suffix},
                 {"expl_surv4", expl_surv4}});
    if (win_open) ep->render_close();
    trainer_destroy(&tr);
    return 0;
}
