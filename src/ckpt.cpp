// ckpt.cpp — self-describing named-tensor checkpoints (ROEPQN04).
//
// Format:
//   8 bytes  magic "ROEPQN04"
//   8 bytes  uint64_t manifest_len
//   manifest_len bytes  UTF-8 JSON:
//     {"env":..., "obs_size":..., "num_actions":..., "steps":..., "iter":...,
//      "step_counter":..., "train_seconds":...,
//      "config": {"k":"v", ...},
//      "tensors": [{"name":..., "dtype":..., "shape":[...], "offset":..., "bytes":...}, ...]}
//   payload  concatenated raw little-endian tensor bytes at each tensor's offset.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <string>
#include <vector>

#include "ckpt.h"

static constexpr char kMagic[8] = {'R', 'O', 'E', 'P', 'Q', 'N', '0', '4'};

[[noreturn]] static void ckpt_fail(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("checkpoint: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

struct TensorEntry {
    std::string name, dtype;
    std::vector<int> shape;
    uint64_t offset = 0, bytes = 0;
};

struct Manifest {
    std::string env;
    int obs_size = 0, num_actions = 0, action_dim = 1, mask_bytes = 0;
    CkptMeta meta;
    std::map<std::string, std::string> config;
    std::map<std::string, TensorEntry> tensors;
};

static std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += (char)c;
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o += (char)c;
    }
    return o;
}

// Minimal recursive-descent JSON parser for our own manifest format.
struct JsonReader {
    const std::string& s;
    size_t p = 0;
    void ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) p++;
    }
    void expect(char c) {
        ws();
        if (p >= s.size() || s[p] != c) ckpt_fail("malformed JSON manifest at byte %zu", p);
        p++;
    }
    std::string str() {
        expect('"');
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                char c = s[++p];
                out += c == 'n' ? '\n' : c == 'r' ? '\r' : c == 't' ? '\t' : c;
            } else {
                out += s[p];
            }
            p++;
        }
        expect('"');
        return out;
    }
    double num() {
        ws();
        char* end = nullptr;
        double v = strtod(s.c_str() + p, &end);
        if (end == s.c_str() + p) ckpt_fail("expected number at byte %zu", p);
        p = (size_t)(end - s.c_str());
        return v;
    }
    bool peek(char c) { ws(); return p < s.size() && s[p] == c; }
    void skip_comma() { if (peek(',')) expect(','); }
};

static FILE* read_manifest(const char* path, Manifest& out, uint64_t* payload_start) {
    FILE* f = fopen(path, "rb");
    if (!f) ckpt_fail("cannot open %s", path);
    char magic[8];
    uint64_t mlen = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, kMagic, 8) != 0 || fread(&mlen, 8, 1, f) != 1)
        ckpt_fail("%s is not a ROEPQN04 checkpoint", path);
    std::string raw(mlen, '\0');
    if (fread(&raw[0], 1, mlen, f) != mlen) ckpt_fail("%s manifest truncated", path);
    *payload_start = 16 + mlen;
    JsonReader jr{raw};
    jr.expect('{');
    while (!jr.peek('}')) {
        std::string key = jr.str();
        jr.expect(':');
        if (key == "env") out.env = jr.str();
        else if (key == "obs_size") out.obs_size = (int)jr.num();
        else if (key == "num_actions") out.num_actions = (int)jr.num();
        else if (key == "action_dim") out.action_dim = (int)jr.num();
        else if (key == "mask_bytes") out.mask_bytes = (int)jr.num();
        else if (key == "steps") out.meta.steps = (long)jr.num();
        else if (key == "iter") out.meta.iter = (int)jr.num();
        else if (key == "step_counter") out.meta.step_counter = (uint32_t)jr.num();
        else if (key == "train_seconds") out.meta.train_seconds = jr.num();
        else if (key == "config") {
            jr.expect('{');
            while (!jr.peek('}')) {
                std::string ck = jr.str();
                jr.expect(':');
                out.config[ck] = jr.str();
                jr.skip_comma();
            }
            jr.expect('}');
        } else if (key == "tensors") {
            jr.expect('[');
            while (!jr.peek(']')) {
                TensorEntry te;
                jr.expect('{');
                while (!jr.peek('}')) {
                    std::string tk = jr.str();
                    jr.expect(':');
                    if (tk == "name") te.name = jr.str();
                    else if (tk == "dtype") te.dtype = jr.str();
                    else if (tk == "offset") te.offset = (uint64_t)jr.num();
                    else if (tk == "bytes") te.bytes = (uint64_t)jr.num();
                    else if (tk == "shape") {
                        jr.expect('[');
                        while (!jr.peek(']')) {
                            te.shape.push_back((int)jr.num());
                            jr.skip_comma();
                        }
                        jr.expect(']');
                    }
                    jr.skip_comma();
                }
                jr.expect('}');
                out.tensors[te.name] = te;
                jr.skip_comma();
            }
            jr.expect(']');
        }
        jr.skip_comma();
    }
    jr.expect('}');
    return f;
}

void ckpt_apply_config(Config* c, const char* path, const char* expected_env) {
    Manifest mf;
    uint64_t ps = 0;
    FILE* f = read_manifest(path, mf, &ps);
    fclose(f);
    if (expected_env && mf.env != expected_env)
        ckpt_fail("%s was trained on %s, requested env is %s", path, mf.env.c_str(), expected_env);
    for (const auto& kv : mf.config) cfg_set(c, kv.first.c_str(), kv.second.c_str());
}

struct CkptBlob {
    std::string name, dtype;
    std::vector<int> shape;
    std::vector<char> data;
};

struct AuxTensor {
    const char *name, *dtype;
    std::vector<int> shape;
    void* dev;
    size_t bytes;
};

static std::vector<AuxTensor> aux_tensors(const Model* m, const ObsNorm* norm, int normalize_obs) {
    std::vector<AuxTensor> out = {{"net.step", "i32", {1}, m->net.step, sizeof(int)}};
    if (m->bn_run) out.push_back({"bn.run", "f32", {2, m->D}, m->bn_run, sizeof(float) * 2 * m->D});
    if (normalize_obs) {
        out.push_back({"obsnorm.mean", "f64", {norm->D}, norm->mean, sizeof(double) * norm->D});
        out.push_back({"obsnorm.var", "f64", {norm->D}, norm->var, sizeof(double) * norm->D});
        out.push_back({"obsnorm.count", "f64", {1}, norm->count, sizeof(double)});
        out.push_back({"obsnorm.scale", "f32", {norm->D}, norm->scale, sizeof(float) * norm->D});
        out.push_back({"obsnorm.shift", "f32", {norm->D}, norm->shift, sizeof(float) * norm->D});
    }
    return out;
}

static std::string build_manifest_json(const EnvPlugin* ep, const Config* cfg, const Model* m, CkptMeta meta,
                                       const std::vector<CkptBlob>& blobs) {
    char hdr[512];
    snprintf(hdr, sizeof(hdr),
             "{\"env\":\"%s\",\"obs_size\":%d,\"num_actions\":%d,\"action_dim\":%d,\"mask_bytes\":%d,"
             "\"steps\":%ld,\"iter\":%d,\"step_counter\":%u,\"train_seconds\":%.17g,\"config\":{",
             json_escape(ep->name).c_str(), m->D, m->A, m->action_dim, m->mask_bytes, meta.steps, meta.iter,
             meta.step_counter, meta.train_seconds);
    std::string js = hdr;
    for (int i = 0; i < cfg->n; i++) {
        if (i) js += ',';
        js += "\"" + json_escape(cfg->key[i]) + "\":\"" + json_escape(cfg->val[i]) + "\"";
    }
    js += "},\"tensors\":[";
    uint64_t off = 0;
    for (size_t i = 0; i < blobs.size(); i++) {
        const CkptBlob& b = blobs[i];
        if (i) js += ',';
        js += "{\"name\":\"" + json_escape(b.name) + "\",\"dtype\":\"" + b.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < b.shape.size(); k++) js += (k ? "," : "") + std::to_string(b.shape[k]);
        char tail[128];
        snprintf(tail, sizeof(tail), "],\"offset\":%llu,\"bytes\":%llu}", (unsigned long long)off,
                 (unsigned long long)b.data.size());
        js += tail;
        off += b.data.size();
    }
    return js + "]}";
}

void ckpt_save(const char* path, const EnvPlugin* ep, const Config* cfg, const Model* m, const ObsNorm* norm,
               int normalize_obs, CkptMeta meta, bool quiet) {
    GPU_CHECK(gpuDeviceSynchronize());
    std::vector<CkptBlob> blobs;
    const auto& specs = m->reg->specs(m->reg->group("net"));
    long n = m->net.ps.n;
    const float* dev_ptrs[3] = {m->net.ps.w, m->net.ps.m, m->net.ps.v};
    const char* pfx[3] = {"w:", "m:", "v:"};
    std::vector<float> host[3];
    for (int k = 0; k < 3; k++) {
        host[k].resize(n);
        GPU_CHECK(gpuMemcpy(host[k].data(), dev_ptrs[k], sizeof(float) * n, gpuMemcpyDeviceToHost));
    }
    for (const ad::ParamSpec& s : specs) {
        size_t bytes = sizeof(float) * (size_t)s.rows * s.cols;
        for (int k = 0; k < 3; k++) {
            CkptBlob b{pfx[k] + s.path, "f32", {s.rows, s.cols}, std::vector<char>(bytes)};
            memcpy(b.data.data(), host[k].data() + s.offset, bytes);
            blobs.push_back(std::move(b));
        }
    }
    for (auto& ax : aux_tensors(m, norm, normalize_obs)) {
        CkptBlob b{ax.name, ax.dtype, std::move(ax.shape), std::vector<char>(ax.bytes)};
        GPU_CHECK(gpuMemcpy(b.data.data(), ax.dev, ax.bytes, gpuMemcpyDeviceToHost));
        blobs.push_back(std::move(b));
    }

    std::string js = build_manifest_json(ep, cfg, m, meta, blobs);
    std::string tmp = std::string(path) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) ckpt_fail("cannot write %s", tmp.c_str());
    uint64_t mlen = js.size();
    if (fwrite(kMagic, 1, 8, f) != 8 || fwrite(&mlen, 8, 1, f) != 1 || fwrite(js.data(), 1, mlen, f) != mlen)
        ckpt_fail("write header to %s failed", tmp.c_str());
    for (const CkptBlob& b : blobs)
        if (fwrite(b.data.data(), 1, b.data.size(), f) != b.data.size())
            ckpt_fail("write payload to %s failed", tmp.c_str());
    if (fclose(f) != 0 || rename(tmp.c_str(), path) != 0) ckpt_fail("cannot finish %s", path);
    if (!quiet) {
        printf("roe | saved %s (it %d, steps %ld)\n", path, meta.iter, meta.steps);
        fflush(stdout);
    }
}

CkptMeta ckpt_load(const char* path, const EnvPlugin* ep, Model* m, ObsNorm* norm, int normalize_obs, gpuStream_t st) {
    Manifest mf;
    uint64_t payload_start = 0;
    FILE* f = read_manifest(path, mf, &payload_start);
    if (mf.env != ep->name || mf.obs_size != m->D || mf.num_actions != m->A || mf.action_dim != m->action_dim ||
        mf.mask_bytes != m->mask_bytes) {
        ckpt_fail("%s mismatch (saved %s obs=%d act=%d adim=%d mask=%d; now %s obs=%d act=%d adim=%d mask=%d)",
                  path, mf.env.c_str(), mf.obs_size, mf.num_actions, mf.action_dim, mf.mask_bytes, ep->name, m->D, m->A,
                  m->action_dim, m->mask_bytes);
    }

    auto read_tensor = [&](const std::string& name, void* host_dst, size_t expected_bytes) {
        auto it = mf.tensors.find(name);
        if (it == mf.tensors.end()) ckpt_fail("%s missing tensor '%s'", path, name.c_str());
        if (it->second.bytes != expected_bytes)
            ckpt_fail("%s tensor '%s' has %llu bytes, expected %zu", path, name.c_str(),
                      (unsigned long long)it->second.bytes, expected_bytes);
        fseeko(f, (off_t)(payload_start + it->second.offset), SEEK_SET);
        if (fread(host_dst, 1, expected_bytes, f) != expected_bytes)
            ckpt_fail("%s truncated reading '%s'", path, name.c_str());
    };

    const auto& specs = m->reg->specs(m->reg->group("net"));
    long n = m->net.ps.n;
    float* dev_ptrs[3] = {m->net.ps.w, m->net.ps.m, m->net.ps.v};
    const char* pfx[3] = {"w:", "m:", "v:"};
    std::vector<float> host(n, 0.0f);
    for (int k = 0; k < 3; k++) {
        for (const ad::ParamSpec& s : specs)
            read_tensor(pfx[k] + s.path, host.data() + s.offset, sizeof(float) * (size_t)s.rows * s.cols);
        GPU_CHECK(gpuMemcpy(dev_ptrs[k], host.data(), sizeof(float) * n, gpuMemcpyHostToDevice));
    }
    for (const auto& ax : aux_tensors(m, norm, normalize_obs)) {
        std::vector<char> tmp(ax.bytes);
        read_tensor(ax.name, tmp.data(), ax.bytes);
        GPU_CHECK(gpuMemcpy(ax.dev, tmp.data(), ax.bytes, gpuMemcpyHostToDevice));
    }
    fclose(f);
    net_sync_shadow(&m->net);
    model_snapshot(m, st);
    GPU_CHECK(gpuStreamSynchronize(st));
    printf("roe | loaded %s (it %d, steps %ld, %.1fs trained)\n", path, mf.meta.iter, mf.meta.steps,
           mf.meta.train_seconds);
    return mf.meta;
}
