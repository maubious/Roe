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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <string>
#include <vector>

#include "ckpt.h"

static constexpr char kMagic[8] = {'R', 'O', 'E', 'P', 'Q', 'N', '0', '4'};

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
        if (p >= s.size() || s[p] != c) {
            fprintf(stderr, "checkpoint: malformed JSON manifest at byte %zu\n", p);
            exit(1);
        }
        p++;
    }
    std::string str() {
        expect('"');
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                p++;
                if (s[p] == 'n') out += '\n';
                else if (s[p] == 'r') out += '\r';
                else if (s[p] == 't') out += '\t';
                else out += s[p];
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
        if (end == s.c_str() + p) {
            fprintf(stderr, "checkpoint: expected number at byte %zu\n", p);
            exit(1);
        }
        p = (size_t)(end - s.c_str());
        return v;
    }
    bool peek(char c) {
        ws();
        return p < s.size() && s[p] == c;
    }
};

static FILE* read_manifest(const char* path, Manifest& out, uint64_t* payload_start) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "checkpoint: cannot open %s\n", path);
        exit(1);
    }
    char magic[8];
    uint64_t mlen = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, kMagic, 8) != 0 || fread(&mlen, 8, 1, f) != 1) {
        fprintf(stderr, "checkpoint: %s is not a ROEPQN04 checkpoint\n", path);
        exit(1);
    }
    std::string raw(mlen, '\0');
    if (fread(&raw[0], 1, mlen, f) != mlen) {
        fprintf(stderr, "checkpoint: %s manifest truncated\n", path);
        exit(1);
    }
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
                if (jr.peek(',')) jr.expect(',');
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
                            if (jr.peek(',')) jr.expect(',');
                        }
                        jr.expect(']');
                    }
                    if (jr.peek(',')) jr.expect(',');
                }
                jr.expect('}');
                out.tensors[te.name] = te;
                if (jr.peek(',')) jr.expect(',');
            }
            jr.expect(']');
        }
        if (jr.peek(',')) jr.expect(',');
    }
    jr.expect('}');
    return f;
}

void ckpt_apply_config(Config* c, const char* path, const char* expected_env) {
    Manifest mf;
    uint64_t ps = 0;
    FILE* f = read_manifest(path, mf, &ps);
    fclose(f);
    if (expected_env && mf.env != expected_env) {
        fprintf(stderr, "checkpoint: %s was trained on %s, requested env is %s\n", path, mf.env.c_str(), expected_env);
        exit(1);
    }
    for (const auto& kv : mf.config) cfg_set(c, kv.first.c_str(), kv.second.c_str());
}

void ckpt_save(const char* path, const EnvPlugin* ep, const Config* cfg, const Model* m, const ObsNorm* norm,
               int normalize_obs, CkptMeta meta, bool quiet) {
    GPU_CHECK(gpuDeviceSynchronize());
    struct Blob {
        std::string name, dtype;
        std::vector<int> shape;
        std::vector<char> data;
    };
    std::vector<Blob> blobs;
    auto push_dev = [&](const std::string& name, const char* dtype, std::vector<int> shape, const void* dev, size_t bytes) {
        Blob b{name, dtype, std::move(shape), std::vector<char>(bytes)};
        GPU_CHECK(gpuMemcpy(b.data.data(), dev, bytes, gpuMemcpyDeviceToHost));
        blobs.push_back(std::move(b));
    };

    const ad::Group& g = m->reg->group("net");
    const auto& specs = m->reg->specs(g);
    long n = m->net.ps.n;
    std::vector<float> hw(n), hm(n), hv(n);
    GPU_CHECK(gpuMemcpy(hw.data(), m->net.ps.w, sizeof(float) * n, gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuMemcpy(hm.data(), m->net.ps.m, sizeof(float) * n, gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuMemcpy(hv.data(), m->net.ps.v, sizeof(float) * n, gpuMemcpyDeviceToHost));

    auto push_slice = [&](const std::string& name, const std::vector<float>& src, const ad::ParamSpec& s) {
        size_t bytes = sizeof(float) * (size_t)s.rows * s.cols;
        Blob b{name, "f32", {s.rows, s.cols}, std::vector<char>(bytes)};
        memcpy(b.data.data(), src.data() + s.offset, bytes);
        blobs.push_back(std::move(b));
    };
    for (const ad::ParamSpec& s : specs) {
        push_slice("w:" + s.path, hw, s);
        push_slice("m:" + s.path, hm, s);
        push_slice("v:" + s.path, hv, s);
    }
    push_dev("net.step", "i32", {1}, m->net.step, sizeof(int));
    if (m->bn_run) push_dev("bn.run", "f32", {2, m->D}, m->bn_run, sizeof(float) * 2 * m->D);
    if (normalize_obs) {
        push_dev("obsnorm.mean", "f64", {norm->D}, norm->mean, sizeof(double) * norm->D);
        push_dev("obsnorm.var", "f64", {norm->D}, norm->var, sizeof(double) * norm->D);
        push_dev("obsnorm.count", "f64", {1}, norm->count, sizeof(double));
        push_dev("obsnorm.scale", "f32", {norm->D}, norm->scale, sizeof(float) * norm->D);
        push_dev("obsnorm.shift", "f32", {norm->D}, norm->shift, sizeof(float) * norm->D);
    }

    std::string js;
    char hdr[512];
    snprintf(hdr, sizeof(hdr),
             "{\"env\":\"%s\",\"obs_size\":%d,\"num_actions\":%d,\"action_dim\":%d,\"mask_bytes\":%d,"
             "\"steps\":%ld,\"iter\":%d,\"step_counter\":%u,\"train_seconds\":%.17g,\"config\":{",
             json_escape(ep->name).c_str(), m->D, m->A, m->action_dim, m->mask_bytes, meta.steps, meta.iter,
             meta.step_counter, meta.train_seconds);
    js += hdr;
    for (int i = 0; i < cfg->n; i++) {
        if (i) js += ',';
        js += "\"" + json_escape(cfg->key[i]) + "\":\"" + json_escape(cfg->val[i]) + "\"";
    }
    js += "},\"tensors\":[";
    uint64_t off = 0;
    for (size_t i = 0; i < blobs.size(); i++) {
        if (i) js += ',';
        const Blob& b = blobs[i];
        js += "{\"name\":\"" + json_escape(b.name) + "\",\"dtype\":\"" + b.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < b.shape.size(); k++) {
            if (k) js += ',';
            js += std::to_string(b.shape[k]);
        }
        char tail[128];
        snprintf(tail, sizeof(tail), "],\"offset\":%llu,\"bytes\":%llu}", (unsigned long long)off,
                 (unsigned long long)b.data.size());
        js += tail;
        off += b.data.size();
    }
    js += "]}";

    std::string tmp = std::string(path) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "checkpoint: cannot write %s\n", tmp.c_str());
        exit(1);
    }
    uint64_t mlen = js.size();
    if (fwrite(kMagic, 1, 8, f) != 8 || fwrite(&mlen, 8, 1, f) != 1 || fwrite(js.data(), 1, mlen, f) != mlen) {
        fprintf(stderr, "checkpoint: write header to %s failed\n", tmp.c_str());
        exit(1);
    }
    for (const Blob& b : blobs) {
        if (fwrite(b.data.data(), 1, b.data.size(), f) != b.data.size()) {
            fprintf(stderr, "checkpoint: write payload to %s failed\n", tmp.c_str());
            exit(1);
        }
    }
    if (fclose(f) != 0 || rename(tmp.c_str(), path) != 0) {
        fprintf(stderr, "checkpoint: cannot finish %s\n", path);
        exit(1);
    }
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
        fprintf(stderr,
                "checkpoint: %s mismatch (saved %s obs=%d act=%d adim=%d mask=%d; now %s obs=%d act=%d adim=%d mask=%d)\n",
                path, mf.env.c_str(), mf.obs_size, mf.num_actions, mf.action_dim, mf.mask_bytes, ep->name, m->D, m->A,
                m->action_dim, m->mask_bytes);
        exit(1);
    }

    auto read_tensor = [&](const std::string& name, void* host_dst, size_t expected_bytes) {
        auto it = mf.tensors.find(name);
        if (it == mf.tensors.end()) {
            fprintf(stderr, "checkpoint: %s missing tensor '%s'\n", path, name.c_str());
            exit(1);
        }
        if (it->second.bytes != expected_bytes) {
            fprintf(stderr, "checkpoint: %s tensor '%s' has %llu bytes, expected %zu\n", path, name.c_str(),
                    (unsigned long long)it->second.bytes, expected_bytes);
            exit(1);
        }
        fseeko(f, (off_t)(payload_start + it->second.offset), SEEK_SET);
        if (fread(host_dst, 1, expected_bytes, f) != expected_bytes) {
            fprintf(stderr, "checkpoint: %s truncated reading '%s'\n", path, name.c_str());
            exit(1);
        }
    };
    auto load_dev = [&](const std::string& name, void* dev_dst, size_t bytes) {
        std::vector<char> tmp(bytes);
        read_tensor(name, tmp.data(), bytes);
        GPU_CHECK(gpuMemcpy(dev_dst, tmp.data(), bytes, gpuMemcpyHostToDevice));
    };

    const ad::Group& g = m->reg->group("net");
    const auto& specs = m->reg->specs(g);
    long n = m->net.ps.n;
    std::vector<float> hw(n, 0.0f), hm(n, 0.0f), hv(n, 0.0f);
    for (const ad::ParamSpec& s : specs) {
        size_t bytes = sizeof(float) * (size_t)s.rows * s.cols;
        read_tensor("w:" + s.path, hw.data() + s.offset, bytes);
        read_tensor("m:" + s.path, hm.data() + s.offset, bytes);
        read_tensor("v:" + s.path, hv.data() + s.offset, bytes);
    }
    GPU_CHECK(gpuMemcpy(m->net.ps.w, hw.data(), sizeof(float) * n, gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(m->net.ps.m, hm.data(), sizeof(float) * n, gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(m->net.ps.v, hv.data(), sizeof(float) * n, gpuMemcpyHostToDevice));
    load_dev("net.step", m->net.step, sizeof(int));
    if (m->bn_run) load_dev("bn.run", m->bn_run, sizeof(float) * 2 * m->D);
    if (normalize_obs) {
        load_dev("obsnorm.mean", norm->mean, sizeof(double) * norm->D);
        load_dev("obsnorm.var", norm->var, sizeof(double) * norm->D);
        load_dev("obsnorm.count", norm->count, sizeof(double));
        load_dev("obsnorm.scale", norm->scale, sizeof(float) * norm->D);
        load_dev("obsnorm.shift", norm->shift, sizeof(float) * norm->D);
    }
    fclose(f);
    net_sync_shadow(&m->net);
    model_snapshot(m, st);
    GPU_CHECK(gpuStreamSynchronize(st));
    printf("roe | loaded %s (it %d, steps %ld, %.1fs trained)\n", path, mf.meta.iter, mf.meta.steps,
           mf.meta.train_seconds);
    return mf.meta;
}
