// runner.cu — Model, QProgram, PinnedVec, and PolicyRunner implementations.
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "codecs/registry.h"
#include "runner.h"

static void require_cfg(bool cond, const char* fmt, ...) {
    if (cond) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static void gpu_alloc_h2d(void** dst, const void* src, size_t bytes) {
    GPU_CHECK(gpuMalloc(dst, bytes));
    GPU_CHECK(gpuMemcpy(*dst, src, bytes, gpuMemcpyHostToDevice));
}

static void gpu_alloc_zero(void** dst, size_t bytes) {
    GPU_CHECK(gpuMalloc(dst, bytes));
    GPU_CHECK(gpuMemset(*dst, 0, bytes));
}

static void model_validate_config(Model* m, const EnvPlugin* ep, const Config* c, PqnDims* d,
                                  const char** encoder_out, const char** decoder_out) {
    m->D = ep->obs_size, m->A = ep->num_actions, m->obs_raw = ep->obs_raw;
    m->obs_row_bytes = ep->obs_raw ? ep->obs_size : (int)(sizeof(act_t) * ep->obs_size);
    m->action_dim = ep->action_dim, m->mask_bytes = ep->mask_bytes;
    m->bins = {cfg_int(c, "model.num_bins"), cfg_float(c, "model.symlog_range")};
    m->sigma_ratio = cfg_float(c, "model.hl_sigma_ratio");
    require_cfg(m->bins.K >= 2 && m->bins.R > 0.0f && m->sigma_ratio > 0.0f,
                "model.num_bins >= 2, model.symlog_range > 0 and model.hl_sigma_ratio > 0 required");

    int H = m->hidden = cfg_int(c, "model.hidden_size");
    const char* trunk = cfg_str(c, "model.trunk");
    int nl = cfg_int(c, "model.num_layers");
    bool mingru = strcmp(trunk, "mingru") == 0, tglu = strcmp(trunk, "tglu") == 0;
    require_cfg(mingru || tglu || strcmp(trunk, "mlp") == 0, "model.trunk must be mlp, tglu or mingru (got %s)", trunk);
    int knots = tglu ? cfg_int(c, "model.gate_knots") : 0;
    require_cfg(!tglu || knots >= 2, "model.gate_knots must be >= 2 (got %d)", knots);
    require_cfg(nl >= 1, "model.num_layers must be >= 1");
    m->gru = mingru ? nl : 0, m->res = mingru ? 0 : nl;

    int bn = cfg_int(c, "model.input_batchnorm");
    m->bn_mom = cfg_float(c, "model.batchnorm_momentum");
    require_cfg(!bn || (m->bn_mom >= 0.0f && m->bn_mom < 1.0f), "model.batchnorm_momentum must be in [0, 1)");
    require_cfg(!(m->obs_raw && bn), "model.input_batchnorm requires float observations (obs_raw = 0)");
    require_cfg(!(m->obs_raw && cfg_int(c, "train.normalize_obs")),
                "train.normalize_obs requires float observations (obs_raw = 0)");

    m->dueling = cfg_int(c, "model.dueling") != 0, m->term = cfg_int(c, "model.term_head") != 0;
    int S = m->dueling ? cfg_int(c, "model.dueling_width") : 0;
    require_cfg(!m->dueling || S >= 1, "model.dueling_width must be >= 1");
    float sp_beta = cfg_float(c, "train.shrink_perturb");
    require_cfg(sp_beta >= 0.0f && sp_beta <= 1.0f, "train.shrink_perturb must be in [0, 1]");

    const char *decoder = cfg_str(c, "model.decoder"), *encoder = cfg_str(c, "model.encoder");
    codec_prepare_decoder(decoder, ep, m->term != 0, &m->heads);

    *d = {m->D, H, nl, m->A, mingru, m->bins.K, m->bins.R, m->sigma_ratio, S, m->term, bn, knots,
          tglu && cfg_int(c, "model.cross_up"), 0, 0, 0, 0, 0, 3, m->obs_raw, m->action_dim, m->mask_bytes, m->heads};
    codec_prepare_encoder(encoder, ep, c, d);
    *encoder_out = encoder, *decoder_out = decoder;
}

static void model_setup_weights(Model* m, const PqnDims& d, const char* encoder, const char* decoder, uint64_t seed,
                                float sp_beta) {
    auto enc_fn = [&](ad::Module* p) { return make_encoder(p, encoder, d); };
    auto dec_fn = [&](ad::Module* p) { return make_decoder(p, decoder, d); };
    m->reg = new ad::Registry;
    m->pm = new PqnModel(*m->reg, d, enc_fn, dec_fn);
    auto sts = m->pm->trunk->states();
    m->gru_width = sts.empty() ? 0 : sts[0]->width;
    m->reg->finalize(seed);

    ad::Group& g = m->reg->group("net");
    const std::vector<float>& hw = m->reg->host_weights(g);
    const std::vector<ad::ParamSpec>& specs = m->reg->specs(g);
    long n = (long)hw.size();
    net_alloc(&m->net, n);
    net_alloc(&m->snap_net, n);
    ad::attach_group(g, m->net.ps.w, m->net.ps.wa, m->net.ps.g);

    m->snap_reg = new ad::Registry;
    m->snap_pm = new PqnModel(*m->snap_reg, d, enc_fn, dec_fn);
    std::map<std::string, long> offset;
    for (const ad::ParamSpec& s : specs) offset[s.path] = s.offset;
    ad::bind_group(m->snap_reg->group("net"), m->snap_net.ps.w, m->snap_net.ps.wa, NULL, n,
                   [&](const ad::Param& p) { return offset.at(m->snap_reg->path(p)); });
    GPU_CHECK(gpuMemcpy(m->net.ps.w, hw.data(), sizeof(float) * n, gpuMemcpyHostToDevice));
    net_sync_shadow(&m->net);

    InitDist dc = {(float*)calloc(n, sizeof(float)), (float*)calloc(n, sizeof(float))};
    for (const ad::ParamSpec& s : specs) {
        float sc = 1.0f / sqrtf((float)s.cols), *u = dc.u + s.offset, *sd = dc.s + s.offset;
        for (long i = 0; i < (long)s.rows * s.cols; i++) {
            if (s.init.kind == ad::Init::UniformFanIn) u[i] = sc;
            if (s.init.kind == ad::Init::Kaiming) sd[i] = s.init.a * sc;
            if (s.init.kind == ad::Init::Normal) sd[i] = s.init.a;
        }
    }
    net_shrink_perturb_init(&m->net, hw.data(), &dc, sp_beta, pcg_hash_host((uint32_t)seed ^ 0x5A5A5A5Au));
    free(dc.u);
    free(dc.s);

    if (d.bn) {
        std::vector<float> init(2 * m->D, 0.0f);
        for (int i = 0; i < m->D; i++) init[m->D + i] = 1.0f;
        for (float** p : {&m->bn_run, &m->snap_bn_run}) gpu_alloc_h2d((void**)p, init.data(), sizeof(float) * 2 * m->D);
    }
    std::vector<float> tab(ENC_N);
    enc_table_host(m->bins, m->sigma_ratio, tab.data());
    gpu_alloc_h2d((void**)&m->enc_tab, tab.data(), sizeof(float) * ENC_N);
}

static void model_setup_optim(Model* m, const Config* c, GemmLane* learn_lane) {
    NorMuon* nm = &m->nm;
    memset(nm, 0, sizeof(*nm));
    nm->mu = cfg_float(c, "train.muon_momentum");
    nm->beta2 = cfg_float(c, "train.muon_beta2");
    nm->eps = 1e-8f;
    nm->wd = cfg_float(c, "train.weight_decay");

    const std::vector<ad::ParamSpec>& specs = m->reg->specs(m->reg->group("net"));
    struct MatSlice {
        long offset;
        int rows, cols;
    };
    std::vector<MatSlice> mats;
    for (const ad::ParamSpec& s : specs) {
        if (s.role != ad::Role::Matrix) continue;
        assert(s.rows % s.splits == 0);
        int r = s.rows / s.splits;
        for (int k = 0; k < s.splits; k++) mats.push_back({s.offset + (long)k * r * s.cols, r, s.cols});
    }
    std::stable_sort(mats.begin(), mats.end(), [](const MatSlice& a, const MatSlice& b) {
        return std::make_tuple(std::min(a.rows, a.cols), std::max(a.rows, a.cols)) <
               std::make_tuple(std::min(b.rows, b.cols), std::max(b.rows, b.cols));
    });
    if (!cfg_int(c, "train.all_adam"))
        for (const MatSlice& s : mats) net_normuon_add(nm, &m->net, s.offset, s.rows, s.cols);
    m->net.out_mult = cfg_float(c, "train.output_lr_mult");
    if (m->net.out_mult != 1.0f)
        for (const ad::ParamSpec& s : specs)
            if (s.lr == ad::LrMult::Output) net_lr_mult(&m->net, s.offset, (long)s.rows * s.cols);
    net_nm_mask_upload(&m->net);
    nm_finalize(nm, learn_lane);
    m->net.wd = nm->wd;
    float lr = cfg_float(c, "train.learning_rate");
    GPU_CHECK(gpuMemcpy(m->net.lr, &lr, sizeof(float), gpuMemcpyHostToDevice));
}

void model_create(Model* m, const EnvPlugin* ep, const Config* c, uint64_t seed, GemmLane* learn_lane) {
    *m = Model{};
    PqnDims d{};
    const char *encoder = NULL, *decoder = NULL;
    model_validate_config(m, ep, c, &d, &encoder, &decoder);
    model_setup_weights(m, d, encoder, decoder, seed, cfg_float(c, "train.shrink_perturb"));
    model_setup_optim(m, c, learn_lane);
}

void model_destroy(Model* m) {
    nm_free(&m->nm);
    net_free(&m->net);
    net_free(&m->snap_net);
    if (m->bn_run) GPU_CHECK(gpuFree(m->bn_run));
    if (m->snap_bn_run) GPU_CHECK(gpuFree(m->snap_bn_run));
    if (m->enc_tab) GPU_CHECK(gpuFree(m->enc_tab));
    delete m->pm;
    delete m->snap_pm;
    delete m->reg;
    delete m->snap_reg;
    *m = Model{};
}

void model_snapshot(Model* m, gpuStream_t st) {
    GPU_CHECK(gpuMemcpyAsync(m->snap_net.ps.w, m->net.ps.w, sizeof(float) * m->net.ps.n, gpuMemcpyDeviceToDevice, st));
    GPU_CHECK(gpuMemcpyAsync(m->snap_net.ps.wa, m->net.ps.wa, sizeof(act_t) * m->net.ps.n, gpuMemcpyDeviceToDevice, st));
    if (m->bn_run)
        GPU_CHECK(gpuMemcpyAsync(m->snap_bn_run, m->bn_run, sizeof(float) * 2 * m->D, gpuMemcpyDeviceToDevice, st));
}

QProgram* qprog_create(const Model* m, const PqnModel& pm, const float* bn, int B, int N, GemmLane* lane,
                       gpuStream_t st, ad::Graph::SeqLayout::Kind seq, bool diag) {
    QProgram* qp = new QProgram;
    ad::Graph& g = qp->g;
    qp->obs = g.input("obs", {B, m->D}, pm.encoder->input_dtype());
    if (pm.decoder->needs_mask_in_infer()) qp->mask = g.input("mask", {B, m->mask_bytes}, ad::DType::U8);
    auto sts = pm.trunk->states();
    if (!sts.empty()) {
        std::vector<int> ident(N);
        for (int i = 0; i < N; i++) ident[i] = i;
        gpu_alloc_h2d((void**)&qp->env, ident.data(), sizeof(int) * N);
        qp->done = g.input("done", {B, 1}, ad::DType::F32);
        qp->trunc = g.input("trunc", {B, 1}, ad::DType::F32);
        g.set_seq({seq, B / N, N, N, g.input("env", {N}, ad::DType::I32, qp->env), qp->done, qp->trunc});
    }
    InputBatchNorm::Stats bs;
    if (pm.bn) bs = pm.running(g, bn, bn + m->D);
    EncOut enc = pm.encode(qp->obs, bs);
    ad::Tensor z = (*pm.trunk)(enc.feat);
    pm.decoder->wire_infer(g, z, enc, qp->mask, diag);
    if (!sts.empty()) {
        for (const ad::State* h : sts) {
            qp->h.push_back(g.state_input(*h));
            if (seq == ad::Graph::SeqLayout::Step) qp->hn.push_back(g.input_named((h->path + ".next").c_str()));
        }
        qp->NH = (long)N * m->gru_width;
    }
    qp->prog = ad::Program::compile(qp->g, ad::Tensor(), {}, {}, st, lane);
    if (const FlatQDecoder* fd = dynamic_cast<const FlatQDecoder*>(pm.decoder.get())) {
        qp->q = (const float*)qp->prog.output("q");
        qp->v = diag && fd->v ? (const float*)qp->prog.output("v") : NULL;
        qp->ht = diag && m->term ? (const float*)qp->prog.output("h") : NULL;
    }
    return qp;
}

void qprog_destroy(QProgram* qp) {
    if (!qp) return;
    if (qp->env) GPU_CHECK(gpuFree(qp->env));
    delete qp;
}

const float* qprog_run(const QProgram* qp, const void* obs, gpuStream_t st, const float* done, const float* trunc,
                       float* h, float* hn, const unsigned char* mask) {
    ad::Feed feed;
    feed.set(qp->obs, obs);
    if (qp->mask.g_) {
        assert(mask != NULL);
        feed.set(qp->mask, mask);
    }
    if (!qp->h.empty()) {
        feed.set(qp->done, done).set(qp->trunc, trunc);
        for (size_t l = 0; l < qp->h.size(); l++) feed.set(qp->h[l], h + l * qp->NH);
        for (size_t l = 0; l < qp->hn.size(); l++) feed.set(qp->hn[l], hn + l * qp->NH);
    }
    qp->prog.run(st, feed);
    return qp->q;
}

void pinned_vec_create(PinnedVec* pv, const EnvPlugin* ep, const Config* cfg, int num_envs, int num_threads,
                       uint32_t seed) {
    memset(pv, 0, sizeof(*pv));
    int D = ep->obs_size;
    if (!ep->obs_raw) pv->obs = (float*)malloc(sizeof(float) * (long)num_envs * D);
    size_t row_bytes = ep->obs_raw ? (size_t)D : sizeof(act_t) * (size_t)D;
    GPU_CHECK(gpuHostAlloc(&pv->obs_act, row_bytes * (size_t)num_envs));
    GPU_CHECK(gpuHostAlloc((void**)&pv->actions, sizeof(int) * (long)num_envs * ep->action_dim));
    if (ep->mask_bytes > 0) GPU_CHECK(gpuHostAlloc((void**)&pv->mask, (size_t)num_envs * ep->mask_bytes));
    GPU_CHECK(gpuHostAlloc((void**)&pv->rewards, sizeof(float) * num_envs));
    GPU_CHECK(gpuHostAlloc((void**)&pv->dones, num_envs));
    GPU_CHECK(gpuHostAlloc((void**)&pv->truncs, num_envs));
#ifdef ROE_FP32
    int pack_bf16 = 0;
#else
    int pack_bf16 = 1;
#endif
    vec_init(&pv->vec, ep, cfg, num_envs, num_threads, seed, pv->obs, pv->obs_act, pack_bf16, pv->actions, pv->rewards,
             pv->dones, pv->truncs, pv->mask);
}

void pinned_vec_destroy(PinnedVec* pv) {
    vec_shutdown(&pv->vec);
    if (pv->obs) free(pv->obs);
    for (void* p : {(void*)pv->obs_act, (void*)pv->actions, (void*)pv->mask, (void*)pv->rewards,
                    (void*)pv->dones, (void*)pv->truncs})
        if (p) GPU_CHECK(gpuFreeHost(p));
    memset(pv, 0, sizeof(*pv));
}

void policy_runner_create(PolicyRunner* r, const Model* m, const PqnModel& pm, const float* bn, ObsNorm* norm,
                          int normalize_obs, float obs_clip, int B, GemmLane* lane, gpuStream_t st, bool diag) {
    memset(r, 0, sizeof(*r));
    r->model = m, r->pm = &pm, r->norm = norm, r->normalize_obs = normalize_obs;
    r->obs_clip = obs_clip, r->B = B, r->st = st;
    r->qp = qprog_create(m, pm, bn, B, B, lane, st, ad::Graph::SeqLayout::Step, diag);
    if (!m->obs_raw) {
        GPU_CHECK(gpuMalloc(&r->raw_act, sizeof(act_t) * (long)B * m->D));
        GPU_CHECK(gpuMalloc(&r->raw_f32, sizeof(float) * (long)B * m->D));
    }
    GPU_CHECK(gpuMalloc(&r->obs, (size_t)B * m->obs_row_bytes));
    if (m->mask_bytes > 0) GPU_CHECK(gpuMalloc(&r->mask_dev, (size_t)B * m->mask_bytes));
    GPU_CHECK(gpuMalloc(&r->act_dev, sizeof(int) * (long)B * m->action_dim));
    if (m->gru) {
        long hs = (long)m->gru * B * m->gru_width;
        gpu_alloc_zero((void**)&r->h, sizeof(float) * hs);
        GPU_CHECK(gpuMalloc(&r->hn, sizeof(float) * hs));
        gpu_alloc_zero((void**)&r->zero, sizeof(float) * B);
    }
}

void policy_runner_destroy(PolicyRunner* r) {
    if (!r->qp) return;
    GPU_CHECK(gpuStreamSynchronize(r->st));
    qprog_destroy(r->qp);
    for (void* p : {(void*)r->raw_act, (void*)r->raw_f32, (void*)r->obs, (void*)r->mask_dev, (void*)r->act_dev,
                    (void*)r->h, (void*)r->hn, (void*)r->zero})
        if (p) GPU_CHECK(gpuFree(p));
    memset(r, 0, sizeof(*r));
}

static void stage_pad_h2d(void* dst, const void* src, size_t row_bytes, int rows, int B, gpuStream_t st) {
    GPU_CHECK(gpuMemcpyAsync(dst, src, (size_t)rows * row_bytes, gpuMemcpyHostToDevice, st));
    if (rows < B)
        GPU_CHECK(gpuMemsetAsync((char*)dst + (size_t)rows * row_bytes, 0, (size_t)(B - rows) * row_bytes, st));
}

const float* policy_runner_q(PolicyRunner* r, const void* host_obs, int rows, bool from_f32,
                             const unsigned char* host_mask) {
    int D = r->model->D;
    if (r->model->obs_raw) {
        assert(!from_f32 && !r->normalize_obs);
        stage_pad_h2d(r->obs, host_obs, (size_t)r->model->obs_row_bytes, rows, r->B, r->st);
    } else if (from_f32) {
        stage_pad_h2d(r->raw_f32, host_obs, sizeof(float) * (size_t)D, rows, r->B, r->st);
        obsnorm_apply(r->norm, r->normalize_obs, r->obs_clip, r->raw_f32, (act_t*)r->obs, r->B, 0, r->st);
    } else if (r->normalize_obs) {
        stage_pad_h2d(r->raw_act, host_obs, sizeof(act_t) * (size_t)D, rows, r->B, r->st);
        obsnorm_apply(r->norm, 1, r->obs_clip, r->raw_act, (act_t*)r->obs, r->B, 0, r->st);
    } else {
        GPU_CHECK(gpuMemcpyAsync(r->obs, host_obs, sizeof(act_t) * (long)rows * D, gpuMemcpyHostToDevice, r->st));
    }
    if (r->mask_dev) {
        assert(host_mask != NULL);
        stage_pad_h2d(r->mask_dev, host_mask, (size_t)r->model->mask_bytes, rows, r->B, r->st);
    }
    return qprog_run(r->qp, r->obs, r->st, r->zero, r->zero, r->h, r->hn, r->mask_dev);
}

const float* policy_runner_act(PolicyRunner* r, const void* host_obs, int rows, uint32_t seed, uint32_t step,
                               float eps, int* act_host, bool from_f32, const unsigned char* host_mask) {
    const float* q = policy_runner_q(r, host_obs, rows, from_f32, host_mask);
    ExploreParams p;
    p.eps_max = eps;
    p.seed = seed;
    p.step = step;
    r->pm->decoder->act(&r->qp->prog, r->mask_dev, rows, &p, r->act_dev, act_host, NULL, NULL, r->st);
    if (r->model->gru) std::swap(r->h, r->hn);
    return q;
}

void policy_runner_reset_states(PolicyRunner* r, const unsigned char* done, const unsigned char* trunc) {
    if (!r->model->gru) return;
    k_gru_reset<<<nn_grid((long)r->model->gru * r->B * r->model->gru_width), NN_BLOCK, 0, r->st>>>(
        r->h, done, trunc, r->model->gru, r->B, r->model->gru_width);
}
