// codecs/registry.h — factory and validation registry for model.encoder / model.decoder names.
#pragma once

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <memory>
#include <string>

#include "config.h"
#include "env.h"
#include "pqn/model.h"

using EncoderFactory = std::unique_ptr<Encoder> (*)(ad::Module*, const PqnDims&);
using DecoderFactory = std::unique_ptr<Decoder> (*)(ad::Module*, const PqnDims&);

struct CodecRegistry {
    std::map<std::string, EncoderFactory> encoders;
    std::map<std::string, DecoderFactory> decoders;
    std::map<std::string, bool> enc_obs_raw;
    static CodecRegistry& get() {
        static CodecRegistry r;
        return r;
    }
};

struct CodecRegistrar {
    CodecRegistrar(const char* name, EncoderFactory enc, DecoderFactory dec, bool obs_raw = true) {
        auto& r = CodecRegistry::get();
        if (enc) {
            r.encoders[name] = enc;
            r.enc_obs_raw[name] = obs_raw;
        }
        if (dec) r.decoders[name] = dec;
    }
};

template <class Map>
[[noreturn]] inline void codec_missing_error(const char* kind, const char* name, const char* builtins, const Map& reg) {
    if (strcmp(name, "balatro") == 0) {
        fprintf(stderr, "model.%s = balatro is not built into ./roe; rebuild with: ./build.sh balatro\n", kind);
    } else {
        fprintf(stderr, "unknown model.%s '%s' (expected %s", kind, name, builtins);
        for (const auto& kv : reg) fprintf(stderr, ", %s", kv.first.c_str());
        fprintf(stderr, ")\n");
    }
    exit(1);
}

inline void codec_prepare_encoder(const char* name, const EnvPlugin* ep, const Config* c, PqnDims* d) {
    const bool patch = strcmp(name, "patch") == 0;
    if (patch || strcmp(name, "conv") == 0) {
        if (ep->obs_raw || ep->grid_planes <= 0 || ep->grid_size <= 0) {
            fprintf(stderr, "model.encoder = %s: env %s defines no float grid (ENV_GRID_PLANES, ENV_GRID_SIZE)\n",
                    name, ep->name);
            exit(1);
        }
        d->conv_planes = ep->grid_planes, d->conv_grid = ep->grid_size, d->conv_patch = patch;
        d->conv_channels = cfg_int(c, patch ? "model.patch_channels" : "model.conv_channels");
        d->conv_layers = patch ? 1 : cfg_int(c, "model.conv_layers");
        d->patch_kernel = cfg_int(c, "model.patch_kernel");
        if (d->conv_channels < 1 || d->conv_layers < 1) {
            fprintf(stderr, "model.conv_channels, model.patch_channels and model.conv_layers must be >= 1\n");
            exit(1);
        }
        if (patch && ep->grid_size % 3) {
            fprintf(stderr, "model.encoder = patch: the grid size must be a multiple of 3 (got %d)\n", ep->grid_size);
            exit(1);
        }
        return;
    }
    if (strcmp(name, "linear") == 0) {
        if (ep->obs_raw) {
            fprintf(stderr, "model.encoder = linear requires float observations (obs_raw = 0)\n");
            exit(1);
        }
        return;
    }
    const auto& r = CodecRegistry::get();
    if (!r.encoders.count(name)) codec_missing_error("encoder", name, "linear, conv, patch", r.encoders);
    bool need_raw = r.enc_obs_raw.at(name);
    if ((ep->obs_raw != 0) != need_raw) {
        fprintf(stderr, "model.encoder = %s requires %s observations (obs_raw = %d)\n", name,
                need_raw ? "raw byte" : "float", need_raw ? 1 : 0);
        exit(1);
    }
}

inline void codec_prepare_decoder(const char* name, const EnvPlugin* ep, bool term, ActionHeads* heads) {
    if (strcmp(name, "flat") == 0) {
        if (!ep->action_sizes) {
            fprintf(stderr, "model.decoder = flat requires an env with flat/multi-discrete action_sizes\n");
            exit(1);
        }
        *heads = action_heads_from(ep->action_sizes, ep->action_dim);
        assert(heads->total == ep->num_actions);
        if (ep->mask_bytes != 0 && ep->mask_bytes != ep->num_actions) {
            fprintf(stderr, "model.decoder = flat requires mask_bytes == 0 or num_actions (got %d vs %d)\n",
                    ep->mask_bytes, ep->num_actions);
            exit(1);
        }
        if (term && heads->n > 1) {
            fprintf(stderr, "model.term_head requires a single discrete action head\n");
            exit(1);
        }
        return;
    }
    const auto& decs = CodecRegistry::get().decoders;
    if (!decs.count(name)) codec_missing_error("decoder", name, "flat", decs);
}

inline std::unique_ptr<Encoder> make_encoder(ad::Module* parent, const char* name, const PqnDims& d) {
    if (strcmp(name, "linear") == 0) return std::make_unique<IdentityEncoder>(parent, d.D);
    if (strcmp(name, "conv") == 0 || strcmp(name, "patch") == 0)
        return std::make_unique<ConvEncoder>(parent, d.D, d.conv_planes, d.conv_grid, d.conv_channels, d.conv_layers,
                                             d.conv_patch != 0, d.patch_kernel);
    const auto& encs = CodecRegistry::get().encoders;
    if (auto it = encs.find(name); it != encs.end()) return it->second(parent, d);
    codec_missing_error("encoder", name, "linear, conv, patch", encs);
}

inline std::unique_ptr<Decoder> make_decoder(ad::Module* parent, const char* name, const PqnDims& d) {
    if (strcmp(name, "flat") == 0) return std::make_unique<FlatQDecoder>(parent, d);
    const auto& decs = CodecRegistry::get().decoders;
    if (auto it = decs.find(name); it != decs.end()) return it->second(parent, d);
    codec_missing_error("decoder", name, "flat", decs);
}
