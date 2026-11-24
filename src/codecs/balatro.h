// codecs/balatro.h — Balatro packed-byte entity Encoder and autoregressive categorical Q Decoder.
#pragma once

#include <memory>

#include "pqn/model.h"

std::unique_ptr<Encoder> make_balatro_encoder(ad::Module* parent, const PqnDims& m);
std::unique_ptr<Decoder> make_balatro_decoder(ad::Module* parent, const PqnDims& m);
