// codecs/registry.h — factory dispatching config model.encoder / model.decoder names.
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <memory>

#include "codecs/balatro.h"
#include "pqn/model.h"

inline std::unique_ptr<Encoder> make_encoder(ad::Module* parent, const char* name, const PqnDims& d) {
    if (strcmp(name, "linear") == 0) return std::make_unique<IdentityEncoder>(parent, d.D);
    if (strcmp(name, "conv") == 0 || strcmp(name, "patch") == 0)
        return std::make_unique<ConvEncoder>(parent, d.D, d.conv_planes, d.conv_grid, d.conv_channels, d.conv_layers,
                                             d.conv_patch != 0, d.patch_kernel);
    if (strcmp(name, "balatro") == 0) return make_balatro_encoder(parent, d);
    fprintf(stderr, "model.encoder must be linear, conv, patch or balatro (got %s)\n", name);
    exit(1);
}

inline std::unique_ptr<Decoder> make_decoder(ad::Module* parent, const char* name, const PqnDims& d) {
    if (strcmp(name, "flat") == 0) return std::make_unique<FlatQDecoder>(parent, d);
    if (strcmp(name, "balatro") == 0) return make_balatro_decoder(parent, d);
    fprintf(stderr, "model.decoder must be flat or balatro (got %s)\n", name);
    exit(1);
}
