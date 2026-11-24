// codecs/balatro.cu — Balatro packed-byte entity Encoder and telescopic autoregressive
// monotonic-tilt categorical Q Decoder.
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

#include "ad/params.h"
#include "ad/program.h"
#include "codecs/balatro.h"
#include "gpu.h"
#include "nn.cuh"
#include "pqn/kernels.cuh"
#include "../../envs/balatro/balatro_abi.h"
#include "../../envs/balatro/consumable_signatures.h"
#include "../../envs/balatro/joker_signatures.h"

namespace {

#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#define BA_DEV_CODE 1
#else
#define BA_DEV_CODE 0
#endif

static constexpr int RAW_DIM = BA_RAW_DIM;
static constexpr int TOKEN_DIM = BA_TOKEN_DIM;
static constexpr int TOKEN_KINDS = 5;  // playing, joker, consumable, voucher, booster
static constexpr int KEY_DIM = BA_KEY_DIM;
static constexpr int ZONES = 8;
static constexpr int SPECIAL_ZONE = 7;
static constexpr int KEY_CAP = BA_KEY_CAP;
static constexpr int POOL_SECTIONS = BA_POOL_SECTIONS;

static constexpr int BLIND_EMBED_ROWS = BLIND_COUNT;
static constexpr int DECK_EMBED_ROWS = 17;  // 0=none, 1..16 (incl. CENTER_B_ZODIAC=16)
static constexpr int LOCK_EMBED_ROWS = HAND_COUNT + 1;
static constexpr int PLAYED_HAND_EMBED_ROWS = HAND_COUNT;
static constexpr int PLANET_HAND_EMBED_ROWS = HAND_COUNT;
static constexpr int SKIP_EMBED_ROWS = 3;
static constexpr int TAG_EMBED_ROWS = TAG_COUNT;
static constexpr int VOUCHER_ID_EMBED_ROWS = 34;
static constexpr int TAROT_EMBED_ROWS = CENTER_COUNT;

static constexpr int CARD_FLAG_ROWS = 7;
static constexpr int ENH_EMBED_ROWS = 9;
static constexpr int ED_EMBED_ROWS = 5;
static constexpr int SEAL_EMBED_ROWS = 5;

static constexpr int TOKEN_CENTER_ROW = 0;
static constexpr int TOKEN_RANK_ROW = TOKEN_CENTER_ROW + CENTER_COUNT;
static constexpr int TOKEN_SUIT_ROW = TOKEN_RANK_ROW + 15;
static constexpr int TOKEN_ZONE_ROW = TOKEN_SUIT_ROW + 4;
static constexpr int TOKEN_FLAG_ROW = TOKEN_ZONE_ROW + ZONES;
static constexpr int TOKEN_ENH_ROW = TOKEN_FLAG_ROW + CARD_FLAG_ROWS;
static constexpr int TOKEN_ED_ROW = TOKEN_ENH_ROW + ENH_EMBED_ROWS;
static constexpr int TOKEN_SEAL_ROW = TOKEN_ED_ROW + ED_EMBED_ROWS;
static constexpr int TOKEN_HAND_POS_ROW = TOKEN_SEAL_ROW + SEAL_EMBED_ROWS;
static constexpr int TOKEN_JOKER_POS_ROW = TOKEN_HAND_POS_ROW + MAX_HAND;
static constexpr int TOKEN_CONSUMABLE_POS_ROW = TOKEN_JOKER_POS_ROW + MAX_JOKERS;
static constexpr int TOKEN_CONSUMABLE_CLASS_ROW = TOKEN_CONSUMABLE_POS_ROW + MAX_CONSUMABLES;
static constexpr int TOKEN_LOCATION_ROW = TOKEN_CONSUMABLE_CLASS_ROW + 4;
static constexpr int TOKEN_RANK_COUNT_ROW = TOKEN_LOCATION_ROW + 2;
static constexpr int TOKEN_SUIT_COUNT_ROW = TOKEN_RANK_COUNT_ROW + 6;
static constexpr int TOKEN_RUN_LENGTH_ROW = TOKEN_SUIT_COUNT_ROW + 6;
static constexpr int TOKEN_STRAIGHT_ANCHOR_ROW = TOKEN_RUN_LENGTH_ROW + 6;
static constexpr int TOKEN_HAND_TYPE_ROW = TOKEN_STRAIGHT_ANCHOR_ROW + 10;
static constexpr int TOKEN_JOKER_TRIG_ROW = TOKEN_HAND_TYPE_ROW + HAND_COUNT;
static constexpr int TOKEN_JOKER_COND_ROW = TOKEN_JOKER_TRIG_ROW + 7;
static constexpr int TOKEN_JOKER_SCALE_ROW = TOKEN_JOKER_COND_ROW + 11;
static constexpr int TOKEN_JOKER_RULE_ROW = TOKEN_JOKER_SCALE_ROW + 18;
static constexpr int TOKEN_CONS_KIND_ROW = TOKEN_JOKER_RULE_ROW + 6;
static constexpr int TOKEN_EMBED_ROWS = TOKEN_CONS_KIND_ROW + 20;

static constexpr int STATE_BLIND_ROW = 0;
static constexpr int STATE_DECK_ROW = STATE_BLIND_ROW + BLIND_EMBED_ROWS;
static constexpr int STATE_LOCK_ROW = STATE_DECK_ROW + DECK_EMBED_ROWS;
static constexpr int STATE_PLAYED_HAND_ROW = STATE_LOCK_ROW + LOCK_EMBED_ROWS;
static constexpr int STATE_PLANET_HAND_ROW = STATE_PLAYED_HAND_ROW + PLAYED_HAND_EMBED_ROWS;
static constexpr int STATE_SKIP_ROW = STATE_PLANET_HAND_ROW + PLANET_HAND_EMBED_ROWS;
static constexpr int STATE_TAG_ROW = STATE_SKIP_ROW + SKIP_EMBED_ROWS;
static constexpr int STATE_VOUCHER_ROW = STATE_TAG_ROW + TAG_EMBED_ROWS;
static constexpr int STATE_TAROT_ROW = STATE_VOUCHER_ROW + VOUCHER_ID_EMBED_ROWS;
static constexpr int STATE_RANK_ROW = STATE_TAROT_ROW + TAROT_EMBED_ROWS;
static constexpr int STATE_SUIT_ROW = STATE_RANK_ROW + 15;
static constexpr int STATE_EMBED_ROWS = STATE_SUIT_ROW + 4;
static constexpr int STATE_EMBED_DIM = 8;

static constexpr int OFF_GLOBALS = 0;
static constexpr int OFF_DECK_EMBED = 0;
static constexpr int OFF_BLIND_EMBED = 8;
static constexpr int OFF_BOSS_EMBED = 16;
static constexpr int OFF_VOUCHER_EMBED = 24;
static constexpr int OFF_TAROT_EMBED = 32;
static constexpr int OFF_PENDING_EMBED = 40;
static constexpr int OFF_PHASE = 48;
static constexpr int OFF_MOST_PLAYED = 54;
static constexpr int OFF_LAST_HAND = 62;
static constexpr int OFF_LOCK_EMBED = 70;
static constexpr int OFF_PLAYED_HANDS = 78;
static constexpr int OFF_PLANET_USAGE = 86;
static constexpr int OFF_SKIP_EMBED = 94;
static constexpr int OFF_TAG_EMBED = 98;
static constexpr int OFF_BLIND_TAGS = 102;
static constexpr int OFF_ANCIENT_SUIT = 110;
static constexpr int OFF_IDOL_RANK = 118;
static constexpr int OFF_IDOL_SUIT = 126;
static constexpr int OFF_MAIL_RANK = 134;
static constexpr int OFF_CASTLE_SUIT = 142;
static constexpr int OFF_ORBITAL = 150;
static constexpr int OFF_SCALARS = 174;
static constexpr int SCALAR_FEATURES = 66;
static constexpr int GLOBALS_FEATURES = OFF_SCALARS + SCALAR_FEATURES;
static constexpr int DECK_FEATURES = 208;
static constexpr int OFF_DECK = OFF_GLOBALS + GLOBALS_FEATURES;
static constexpr int OFF_VOUCHER = OFF_DECK + DECK_FEATURES;
static constexpr int VOUCHER_FEATURES = 64;
static constexpr int OFF_COUNTS = OFF_VOUCHER + VOUCHER_FEATURES;
static constexpr int COUNT_FEATURES = 11;
static constexpr int OFF_POKER = OFF_COUNTS + COUNT_FEATURES;
static constexpr int POKER_FEATURES = HAND_COUNT * 6;
static constexpr int OFF_BLIND_SIG = OFF_POKER + POKER_FEATURES;
static constexpr int BLIND_SIG_FEATURES = 48;
static constexpr int FIXED = OFF_BLIND_SIG + BLIND_SIG_FEATURES;

static constexpr int POOLED_FEATURES = POOL_SECTIONS * TOKEN_DIM;
static constexpr int OFF_POOLED = FIXED;
static constexpr int MAX_POOL_SECTIONS = 4;
static constexpr int MAX_POOL_FEATURES = MAX_POOL_SECTIONS * TOKEN_DIM;
static constexpr int OFF_MAX_POOL = OFF_POOLED + POOLED_FEATURES;
static constexpr int OFF_SPECIAL = OFF_MAX_POOL + MAX_POOL_FEATURES;
static constexpr int SPECIAL_FEATURES = TOKEN_DIM;
static constexpr int REL_HAND_FEATURES = 32;
static constexpr int HAND_SUM_FEATURES = TOKEN_DIM;
static constexpr int OFF_HAND_SUM = OFF_SPECIAL + SPECIAL_FEATURES;
static constexpr int OFF_RANK_MEMORY = OFF_HAND_SUM + HAND_SUM_FEATURES;
static constexpr int RANK_MEMORY_FEATURES = 13 * TOKEN_DIM;
static constexpr int OFF_HAND_FACTS = OFF_RANK_MEMORY + RANK_MEMORY_FEATURES;
static constexpr int SLOT_JOKERS = 8;
static constexpr int SLOT_CONSUMABLES = 3;
static constexpr int SLOT_SHOP = 4;
static constexpr int SLOT_BOOSTERS = 2;
static constexpr int SLOT_PACK = 5;
static constexpr int UNPOOLED_SLOTS = SLOT_JOKERS + SLOT_CONSUMABLES + SLOT_SHOP + SLOT_BOOSTERS + SLOT_PACK;
static constexpr int OFF_SLOTS = OFF_HAND_FACTS + 32;
static constexpr int TOTAL = OFF_SLOTS + UNPOOLED_SLOTS * TOKEN_DIM;

static_assert(sizeof(Observation) == 4296, "Observation size mismatch");
static_assert(FIXED == 643 && TOTAL == BA_ENC_TOTAL, "Balatro encoder layout mismatch");

static constexpr float FXP_SCALE = 68719476736.0f;  // 2^36: exact in f32, 1.45e-11 step, +/-1.34e8 range in int64
static constexpr double FXP_INV = 1.0 / 68719476736.0;
static constexpr float INV_SQRT32 = 0.17677669529663688f;
static constexpr double INV_SQRT32_D = 0.17677669529663688;
static constexpr int ENCODER_STRIPES = 4;
static constexpr int DECODER_STRIPES = 32;
static constexpr int MAX_DEC_BINS = 256;
static constexpr float REORDER_LOSS_WEIGHT = 0.25f;

// ------------------------------------------------------------------ signature tables
enum BlindSpecialRule : uint8_t {
    BLIND_SPECIAL_ARM = 1u << 0,
    BLIND_SPECIAL_ACORN = 1u << 1,
    BLIND_SPECIAL_BELL = 1u << 2,
    BLIND_SPECIAL_HEART = 1u << 3,
    BLIND_SPECIAL_LEAF = 1u << 4,
    BLIND_SPECIAL_SERPENT = 1u << 5,
};

enum BlindFacedownRule : uint8_t {
    BLIND_FACEDOWN_HOUSE = 1u << 0,
    BLIND_FACEDOWN_WHEEL = 1u << 1,
    BLIND_FACEDOWN_FISH = 1u << 2,
    BLIND_FACEDOWN_MARK = 1u << 3,
};

struct BlindSignature {
    uint8_t debuff_suit;
    uint8_t debuff_face;
    uint8_t debuff_played;
    uint8_t special_mask;
    uint8_t min_play_size;
    uint8_t max_hands;
    uint8_t max_discards;
    uint8_t single_hand_type;
    uint8_t no_repeat_hands;
    uint8_t base_score_halved;
    uint8_t chips_mult;
    uint8_t discard_random_on_play;
    uint8_t money_lost_on_play;
    uint8_t set_money_zero_on_most;
    uint8_t facedown_mask;
    uint8_t hand_size_reduced;
};

#define BA_BLIND_SIG_LIST                                                                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, BLIND_SPECIAL_ARM, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {2, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                        \
    {255, 0, 0, 0, 1, 0, 255, 0, 1, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, BLIND_SPECIAL_ACORN, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                    \
    {255, 0, 0, BLIND_SPECIAL_BELL, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                     \
    {255, 0, 0, BLIND_SPECIAL_HEART, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                    \
    {255, 0, 0, BLIND_SPECIAL_LEAF, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                     \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 3, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, BLIND_FACEDOWN_FISH, 0},                    \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 1, 1, 0, 0, 0, 0, 0},                                      \
    {3, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                        \
    {0, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                        \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 1, 0, 0, 0, 0},                                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, BLIND_FACEDOWN_HOUSE, 0},                   \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 1},                                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, BLIND_FACEDOWN_MARK, 0},                    \
    {255, 0, 0, 0, 1, 0, 255, 1, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, 0, 1, 1, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 1, 0, 0},                                      \
    {255, 0, 1, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 1, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, 0, 5, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, BLIND_SPECIAL_SERPENT, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                  \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 1, 0, 0, 0},                                      \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 2, 0, 0, 0, 0, 0},                                      \
    {255, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0},                                        \
    {255, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, BLIND_FACEDOWN_WHEEL, 0},                   \
    {1, 0, 0, 0, 1, 0, 255, 0, 0, 0, 1, 0, 0, 0, 0, 0}

static constexpr BlindSignature h_BLIND_SIGNATURES[31] = {BA_BLIND_SIG_LIST};
static __device__ __constant__ BlindSignature d_BLIND_SIGNATURES[31] = {BA_BLIND_SIG_LIST};
static __device__ __constant__ ConsumableSignature d_CONSUMABLE_SIGNATURES[CENTER_COUNT];
static __device__ __constant__ JokerSignature d_JOKER_SIGNATURES[CENTER_COUNT];
static std::once_flag g_sig_once;

template <class Fn>
static void run_host_op(const std::vector<ad::HostTensor>& in, std::vector<ad::HostTensor>& out, Fn&& fn) {
    std::vector<const double*> ip;
    std::vector<double*> op;
    ip.reserve(in.size());
    op.reserve(out.size());
    for (const auto& t : in) ip.push_back(t.v.data());
    for (auto& t : out) op.push_back(t.v.data());
    fn(ip, op);
}

// ------------------------------------------------------------------ shared host/device helpers
__host__ __device__ __forceinline__ int popcnt64(uint64_t x) {
#if BA_DEV_CODE
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}

__host__ __device__ __forceinline__ int ctz32(uint32_t x) {
#if BA_DEV_CODE
    return __ffs(x) - 1;
#else
    return __builtin_ctz(x);
#endif
}

__host__ __device__ __forceinline__ int ctz64(uint64_t x) {
#if BA_DEV_CODE
    return __ffsll((unsigned long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

__host__ __device__ __forceinline__ uint64_t mask_below(int n) {
    return n <= 0 ? 0ULL : (n >= 64 ? ~0ULL : ((UINT64_C(1) << n) - 1ULL));
}

__host__ __device__ __forceinline__ int read_byte(const unsigned char* obs, int64_t base, int offset) {
    return (int)obs[base + offset];
}

__host__ __device__ __forceinline__ int read_u16(const unsigned char* obs, int64_t base, int offset) {
    return read_byte(obs, base, offset) | (read_byte(obs, base, offset + 1) << 8);
}

__host__ __device__ __forceinline__ uint32_t read_u32(const unsigned char* obs, int64_t base, int offset) {
    return (uint32_t)read_byte(obs, base, offset) | ((uint32_t)read_byte(obs, base, offset + 1) << 8) |
           ((uint32_t)read_byte(obs, base, offset + 2) << 16) | ((uint32_t)read_byte(obs, base, offset + 3) << 24);
}

__host__ __device__ __forceinline__ float read_f32(const unsigned char* obs, int64_t base, int offset) {
    uint32_t u = read_u32(obs, base, offset);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__host__ __device__ __forceinline__ uint64_t read_u64(const unsigned char* buf, int64_t base, int offset) {
    uint64_t v = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) v |= (uint64_t)buf[base + offset + i] << (8 * i);
    return v;
}

__host__ __device__ __forceinline__ float blind_sig_value(const BlindSignature* sig, int d) {
    switch (d) {
    case 0: return sig->debuff_suit < 4 ? ((float)sig->debuff_suit + 1.0f) / 4.0f : 0.0f;
    case 1: return (float)sig->debuff_face;
    case 2: return (float)sig->debuff_played;
    case 3: case 4: case 5: case 6: case 7: case 8:
        return (float)((sig->special_mask >> (d - 3)) & 1u);
    case 9: return sig->min_play_size > 1 ? (float)sig->min_play_size / 5.0f : 0.0f;
    case 10: return sig->max_hands > 0 ? (float)sig->max_hands / 4.0f : 0.0f;
    case 11: return sig->max_discards == 0 ? 1.0f : 0.0f;
    case 12: return (float)sig->single_hand_type;
    case 13: return (float)sig->no_repeat_hands;
    case 14: return (float)sig->base_score_halved;
    case 15: return (float)sig->chips_mult / 3.0f;
    case 16: return (float)sig->discard_random_on_play;
    case 17: return (float)sig->money_lost_on_play;
    case 18: return (float)sig->set_money_zero_on_most;
    case 19: case 20: case 21: case 22:
        return (float)((sig->facedown_mask >> (d - 19)) & 1u);
    default: return (float)sig->hand_size_reduced;
    }
}

__host__ __device__ __forceinline__ float sig_value(const JokerSignature* sig, int d) {
    switch (d) {
    case 0: return sig->trigger / 6.0f;
    case 1: return sig->condition / 10.0f;
    case 2: return sig->cond_value / 14.0f;
    case 3: return sig->hand_size / 5.0f;
    case 4: return sig->discards / 3.0f;
    case 5: return sig->chips / 500.0f;
    case 6: return sig->mult / 64.0f;
    case 7: return sig->xmult_pct / 400.0f;
    case 8: return sig->dollars / 16.0f;
    case 9: return sig->scale / 16.0f;
    case 10: return sig->growth / 32.0f;
    case 11: return sig->chance_pct / 100.0f;
    case 12: return sig->retriggers / 4.0f;
    case 13: return sig->levels / 8.0f;
    case 14: return sig->rule / 5.0f;
    default: return (float)sig->opaque;
    }
}

__host__ __device__ __forceinline__ float consumable_sig_value(const ConsumableSignature* sig, int d) {
    switch (d) {
    case 0: return (float)sig->kind / 30.0f;
    case 1: return (float)sig->use_rule / 8.0f;
    case 2: return (float)sig->target_effect / 5.0f;
    case 3: return (float)sig->target_value / 16.0f;
    case 4: return (float)sig->target_min / 4.0f;
    case 5: return (float)sig->target_max / 4.0f;
    case 6: return (float)sig->target_filter / 2.0f;
    case 7: return sig->kind == CONS_PLANET ? (float)sig->planet_hand / 12.0f : 0.0f;
    case 8: return (float)sig->spawn_set / 8.0f;
    case 9: return (float)sig->spawn_count / 4.0f;
    case 10: return (float)sig->spectral_ranks / 16.0f;
    case 11: return (float)sig->joker_effect / 4.0f;
    case 12: return (float)sig->chance_percent / 100.0f;
    case 13: return (float)sig->rarity / 4.0f;
    case 14: return sig->legendary ? 1.0f : 0.0f;
    default: return (float)sig->reset_dollars;
    }
}

__host__ __device__ __forceinline__ float voucher_sig_value(int center, int d) {
    int idx = center - CENTER_V_ANTIMATTER;
    switch (d) {
    case 0: return (float)(idx + 1) / 34.0f;
    case 1: return 1.0f;
    case 2: case 3: return 0.0f;
    case 4: return idx == 0 ? 1.0f : 0.0f;
    case 5: return (idx == 6 || idx == 13) ? 1.0f : 0.0f;  // Grabber, Nacho Tong
    case 6: return (idx == 23 || idx == 31) ? 1.0f : 0.0f;
    case 7: return (idx == 2 || idx == 10) ? 1.0f : 0.0f;
    case 8: return (idx == 12 || idx == 27) ? 1.0f : 0.0f;
    case 9: return (idx == 18 || idx == 19) ? 1.0f : 0.0f;
    case 10: return (idx == 16 || idx == 17) ? 1.0f : 0.0f;
    case 11: return (idx == 24 || idx == 25) ? 1.0f : 0.0f;
    case 12: return (idx == 4 || idx == 26) ? 1.0f : 0.0f;
    case 13: return (idx == 7 || idx == 20) ? 1.0f : 0.0f;
    case 14: return (idx == 14 || idx == 30) ? 1.0f : 0.0f;
    default: return 1.0f;
    }
}

__host__ __device__ __forceinline__ float booster_sig_value(int center, int d) {
    int kind = (center >= CENTER_P_ARCANA_JUMBO_1 && center <= CENTER_P_ARCANA_NORMAL_4) ? 0
               : (center >= CENTER_P_BUFFOON_JUMBO_1 && center <= CENTER_P_BUFFOON_NORMAL_2) ? 1
               : (center >= CENTER_P_CELESTIAL_JUMBO_1 && center <= CENTER_P_CELESTIAL_NORMAL_4) ? 2
               : (center >= CENTER_P_SPECTRAL_JUMBO_1 && center <= CENTER_P_SPECTRAL_NORMAL_2) ? 3 : 4;
    int is_mega = (center == CENTER_P_ARCANA_MEGA_1 || center == CENTER_P_ARCANA_MEGA_2 ||
                   center == CENTER_P_BUFFOON_MEGA_1 || center == CENTER_P_CELESTIAL_MEGA_1 ||
                   center == CENTER_P_CELESTIAL_MEGA_2 || center == CENTER_P_SPECTRAL_MEGA_1 ||
                   center == CENTER_P_STANDARD_MEGA_1 || center == CENTER_P_STANDARD_MEGA_2);
    int is_jumbo = (center == CENTER_P_ARCANA_JUMBO_1 || center == CENTER_P_ARCANA_JUMBO_2 ||
                    center == CENTER_P_BUFFOON_JUMBO_1 || center == CENTER_P_CELESTIAL_JUMBO_1 ||
                    center == CENTER_P_CELESTIAL_JUMBO_2 || center == CENTER_P_SPECTRAL_JUMBO_1 ||
                    center == CENTER_P_STANDARD_JUMBO_1 || center == CENTER_P_STANDARD_JUMBO_2);
    float cost = is_mega ? 8.0f : (is_jumbo ? 6.0f : 4.0f);
    float choices = is_mega ? 2.0f : 1.0f;
    float options = (kind == 1 || kind == 3) ? ((is_mega || is_jumbo) ? 4.0f : 2.0f)
                                             : ((is_mega || is_jumbo) ? 5.0f : 3.0f);
    switch (d) {
    case 0: return (float)kind / 4.0f;
    case 1: return cost / 10.0f;
    case 2: return choices / 2.0f;
    case 3: return options / 5.0f;
    case 4: return kind == 0 ? 1.0f : 0.0f;
    case 5: return kind == 1 ? 1.0f : 0.0f;
    case 6: return kind == 2 ? 1.0f : 0.0f;
    case 7: return kind == 3 ? 1.0f : 0.0f;
    case 8: return kind == 4 ? 1.0f : 0.0f;
    case 9: return is_mega ? 1.0f : 0.0f;
    case 10: return is_jumbo ? 1.0f : 0.0f;
    default: return 1.0f;
    }
}

__host__ __device__ __forceinline__ int token_start(const int* counts, int zone) {
    int start = 0;
    for (int current = 0; current < zone; ++current) start += counts[current];
    return start;
}

__host__ __device__ __forceinline__ void live_counts(const unsigned char* obs, int64_t in, int counts[POOL_SECTIONS]) {
    int base = offsetof(Observation, counts);
    counts[0] = read_byte(obs, in, base + offsetof(ObservationCounts, hand_count));
    counts[1] = read_byte(obs, in, base + offsetof(ObservationCounts, joker_count));
    counts[2] = read_byte(obs, in, base + offsetof(ObservationCounts, consumable_count));
    counts[3] = read_byte(obs, in, base + offsetof(ObservationCounts, shop_count));
    counts[4] = read_byte(obs, in, base + offsetof(ObservationCounts, voucher_count));
    counts[5] = read_byte(obs, in, base + offsetof(ObservationCounts, booster_count));
    counts[6] = read_byte(obs, in, base + offsetof(ObservationCounts, pack_count));
}

__host__ __device__ __forceinline__ int slot_section(const int counts[POOL_SECTIONS], int slot, int* local) {
    int cursor = 0;
    for (int s = 0; s < POOL_SECTIONS; ++s) {
        if (slot < cursor + counts[s]) {
            *local = slot - cursor;
            return s;
        }
        cursor += counts[s];
    }
    return -1;
}

struct TokenInfo {
    int id, zone, playing, rank, suit, enhancement, edition, seal, flags, cost, sell_cost, perma_bonus;
    int state[4];
};

__host__ __device__ __forceinline__ TokenInfo token_info(const unsigned char* obs, int64_t in,
                                                         const int counts[POOL_SECTIONS], int token_idx) {
    int local = 0;
    int zone = slot_section(counts, token_idx, &local);
    assert(zone >= 0 && local >= 0);
    TokenInfo info = {};
    info.zone = zone;
    if (zone == ZONE_HAND) {
        int base = offsetof(Observation, hand) + local * (int)sizeof(PlayingCardView);
        int attr = read_u16(obs, in, base + offsetof(PlayingCardView, attributes));
        info.playing = 1;
        info.rank = attr & 15;
        info.suit = (attr >> 4) & 3;
        info.enhancement = (attr >> 6) & 15;
        info.edition = (attr >> 10) & 7;
        info.seal = (attr >> 13) & 7;
        info.flags = read_byte(obs, in, base + offsetof(PlayingCardView, flags));
        info.perma_bonus = (int16_t)read_u16(obs, in, base + offsetof(PlayingCardView, perma_bonus));
    } else if (zone == ZONE_JOKER) {
        int base = offsetof(Observation, jokers) + local * (int)sizeof(JokerView);
        info.id = read_u16(obs, in, base + offsetof(JokerView, center_id));
        info.edition = read_byte(obs, in, base + offsetof(JokerView, edition));
        info.flags = read_byte(obs, in, base + offsetof(JokerView, flags));
        info.cost = (int16_t)read_u16(obs, in, base + offsetof(JokerView, cost));
        info.sell_cost = (int16_t)read_u16(obs, in, base + offsetof(JokerView, sell_cost));
        for (int i = 0; i < 4; ++i)
            info.state[i] = (int32_t)read_u32(obs, in, base + offsetof(JokerView, state) + 4 * i);
    } else if (zone == ZONE_CONSUMABLE) {
        int base = offsetof(Observation, consumables) + local * (int)sizeof(ConsumableView);
        info.id = read_u16(obs, in, base + offsetof(ConsumableView, center_id));
        info.edition = read_byte(obs, in, base + offsetof(ConsumableView, edition));
        info.flags = read_byte(obs, in, base + offsetof(ConsumableView, flags));
        info.cost = (int16_t)read_u16(obs, in, base + offsetof(ConsumableView, cost));
        info.sell_cost = (int16_t)read_u16(obs, in, base + offsetof(ConsumableView, sell_cost));
    } else if (zone == ZONE_SHOP_MAIN || zone == ZONE_PACK_CARD) {
        int base = offsetof(Observation, market) +
                   (zone == ZONE_SHOP_MAIN ? offsetof(MarketView, shop) : offsetof(MarketView, pack)) +
                   local * (int)sizeof(OfferView);
        info.id = read_u16(obs, in, base + offsetof(OfferView, center_id));
        info.rank = read_byte(obs, in, base + offsetof(OfferView, rank));
        info.suit = read_byte(obs, in, base + offsetof(OfferView, suit));
        info.enhancement = read_byte(obs, in, base + offsetof(OfferView, enhancement));
        info.edition = read_byte(obs, in, base + offsetof(OfferView, edition));
        info.seal = read_byte(obs, in, base + offsetof(OfferView, seal));
        info.flags = read_byte(obs, in, base + offsetof(OfferView, flags));
        info.perma_bonus = (int16_t)read_u16(obs, in, base + offsetof(OfferView, perma_bonus));
        info.cost = (int16_t)read_u16(obs, in, base + offsetof(OfferView, cost));
        info.sell_cost = (int16_t)read_u16(obs, in, base + offsetof(OfferView, sell_cost));
        for (int i = 0; i < 4; ++i)
            info.state[i] = (int32_t)read_u32(obs, in, base + offsetof(OfferView, state) + 4 * i);
        info.playing = info.rank >= 2 && info.rank <= 14 && info.suit < 4;
    } else {
        int base = offsetof(Observation, market) +
                   (zone == ZONE_SHOP_VOUCHER ? offsetof(MarketView, vouchers) : offsetof(MarketView, boosters)) +
                   local * (int)sizeof(MarketCardView);
        info.id = read_u16(obs, in, base + offsetof(MarketCardView, center_id));
        info.cost = (int16_t)read_u16(obs, in, base + offsetof(MarketCardView, cost));
        info.sell_cost = (int16_t)read_u16(obs, in, base + offsetof(MarketCardView, sell_cost));
    }
    if (info.playing) info.id = (info.rank << 8) | info.suit;
    return info;
}

__host__ __device__ __forceinline__ int entity_kind(int playing, int id, const ConsumableSignature* csigs) {
    if (playing) return 0;
    if (id >= 0 && id < CENTER_COUNT) {
        if (csigs[id].kind != CONS_NONE) return 2;
        if (id >= CENTER_V_ANTIMATTER && id <= CENTER_V_WASTEFUL) return 3;
        if (id >= CENTER_P_ARCANA_JUMBO_1 && id <= CENTER_P_STANDARD_NORMAL_4) return 4;
    }
    return 1;
}

__host__ __device__ __forceinline__ int unpooled_slot(int sec, int local) {
    if (sec == ZONE_JOKER) return local < SLOT_JOKERS ? local : -1;
    if (sec == ZONE_CONSUMABLE) return local < SLOT_CONSUMABLES ? SLOT_JOKERS + local : -1;
    if (sec == ZONE_SHOP_MAIN) return local < SLOT_SHOP ? SLOT_JOKERS + SLOT_CONSUMABLES + local : -1;
    if (sec == ZONE_SHOP_BOOSTER)
        return local < SLOT_BOOSTERS ? SLOT_JOKERS + SLOT_CONSUMABLES + SLOT_SHOP + local : -1;
    if (sec == ZONE_PACK_CARD)
        return local < SLOT_PACK ? SLOT_JOKERS + SLOT_CONSUMABLES + SLOT_SHOP + SLOT_BOOSTERS + local : -1;
    return -1;
}

__host__ __device__ __forceinline__ void token_features(const unsigned char* obs, int64_t in,
                                                        const int counts[POOL_SECTIONS], const TokenInfo& info,
                                                        float v[RAW_DIM]) {
#if BA_DEV_CODE
    const ConsumableSignature* csigs = d_CONSUMABLE_SIGNATURES;
    const JokerSignature* jsigs = d_JOKER_SIGNATURES;
#else
    const ConsumableSignature* csigs = CONSUMABLE_SIGNATURES;
    const JokerSignature* jsigs = JOKER_SIGNATURES;
#endif
    for (int d = 0; d < RAW_DIM; ++d) v[d] = 0.0f;
    int gbase = offsetof(Observation, globals);
    int dollars = (int32_t)read_u32(obs, in, gbase + offsetof(ObservationGlobals, dollars));
    if (info.playing) {
        bool hidden = (info.flags & PUBLIC_CARD_FACEDOWN) != 0 || info.rank < 2 || info.rank > 14;
        bool stone = !hidden && info.enhancement == ENHANCEMENT_STONE;
        v[5] = (float)info.flags / 127.0f;
        v[6] = (float)info.sell_cost / 16.0f;
        v[7] = 1.0f;
        for (int k = 0; k < 7; ++k) v[8 + k] = (k == info.zone) ? 1.0f : 0.0f;
        v[27] = (float)info.cost / 16.0f;
        v[30] = (info.flags & PUBLIC_CARD_DEBUFFED) ? 1.0f : 0.0f;
        if (!hidden) {
            v[2] = (float)info.enhancement / 8.0f;
            v[3] = (float)info.edition / 4.0f;
            v[4] = (float)info.seal / 4.0f;
            v[24] = (float)info.perma_bonus / (fabsf((float)info.perma_bonus) + 10.0f);
            v[25] = (float)info.perma_bonus / 100.0f;
            v[31] = (info.enhancement == ENHANCEMENT_STEEL || info.enhancement == ENHANCEMENT_GOLD) ? 1.0f : 0.0f;
            if (!stone) {
                v[0] = (float)info.rank / 14.0f;
                v[1] = (float)info.suit / 3.0f;
                for (int k = 0; k < 4; ++k) v[15 + k] = (k == info.suit) ? 1.0f : 0.0f;
                v[19] = (info.rank >= 11 && info.rank <= 13) ? 1.0f : 0.0f;
                v[20] = (info.rank == 14) ? 1.0f : 0.0f;
                v[21] = (info.rank % 2 == 0) ? 1.0f : 0.0f;
                v[22] = (info.rank % 2 == 1 && info.rank != 14) ? 1.0f : 0.0f;
                v[28] = (info.rank == 14 ? 11.0f : info.rank >= 10 ? 10.0f : (float)info.rank) / 11.0f;
                int suit_count = 0, rank_count = 0;
                if (info.zone == ZONE_HAND) {
                    int hand_count = counts[ZONE_HAND];
                    for (int h = 0; h < hand_count; ++h) {
                        int h_base = offsetof(Observation, hand) + h * (int)sizeof(PlayingCardView);
                        if (read_byte(obs, in, h_base + offsetof(PlayingCardView, flags)) & PUBLIC_CARD_FACEDOWN) continue;
                        int attr = read_u16(obs, in, h_base + offsetof(PlayingCardView, attributes));
                        int h_rank = attr & 15, h_enh = (attr >> 6) & 15;
                        if (h_enh == ENHANCEMENT_STONE || h_rank < 2 || h_rank > 14) continue;
                        if (((attr >> 4) & 3) == info.suit || h_enh == ENHANCEMENT_WILD || info.enhancement == ENHANCEMENT_WILD)
                            suit_count++;
                        if (h_rank == info.rank) rank_count++;
                    }
                }
                v[23] = (float)suit_count / 5.0f;
                v[26] = (float)rank_count / 4.0f;
                v[29] = suit_count >= 4 ? 1.0f : 0.0f;
            }
        }
    } else {
        int center = info.id;
        int kind = entity_kind(0, center, csigs);
        if (center >= 0 && center < CENTER_COUNT) {
            if (kind == 2) {
                for (int d = 0; d < 16; ++d) v[d] = consumable_sig_value(&csigs[center], d);
            } else if (kind == 3) {
                for (int d = 0; d < 16; ++d) v[d] = voucher_sig_value(center, d);
            } else if (kind == 4) {
                for (int d = 0; d < 16; ++d) v[d] = booster_sig_value(center, d);
            } else {
                for (int d = 0; d < 16; ++d) v[d] = sig_value(&jsigs[center], d);
            }
        }
        if (kind == 1 && center >= 0 && center < CENTER_COUNT) {
            const JokerSignature* jsig = &jsigs[center];
            v[16] = (float)jsig->hands / 3.0f;
            v[17] = (float)info.edition / 4.0f;
            v[18] = (float)jsig->sell_growth / 4.0f;
            v[19] = (float)info.flags / 127.0f;
            v[20] = (float)info.cost / 16.0f;
            v[21] = (float)info.sell_cost / 16.0f;
            v[22] = (float)info.zone / 6.0f;
            v[23] = jsig->nondeterministic ? 1.0f : 0.0f;
        } else {
            v[16] = (float)info.enhancement / 8.0f;
            v[17] = (float)info.edition / 4.0f;
            v[18] = (float)info.seal / 4.0f;
            v[19] = (float)info.flags / 127.0f;
            v[20] = (float)info.cost / 16.0f;
            v[21] = (float)info.sell_cost / 16.0f;
            v[22] = (float)info.zone / 6.0f;
            v[23] = (float)info.perma_bonus / (fabsf((float)info.perma_bonus) + 10.0f);
        }
        float affordable = info.cost <= dollars ? 1.0f : 0.0f;
        if (kind == 2) {
            const ConsumableSignature* csig = &csigs[center];
            v[24] = (float)consumable_class(center) / 3.0f;
            v[25] = counts[ZONE_HAND] > 0 ? 1.0f : 0.0f;
            v[26] = (float)csig->target_max / 4.0f;
            v[27] = (float)csig->target_min / 4.0f;
            v[28] = (csig->kind == CONS_PLANET && csig->planet_hand < HAND_COUNT) ? (float)csig->planet_hand / 12.0f : 0.0f;
            v[29] = (float)csig->spawn_count / 4.0f;
            v[30] = affordable;
            if (csig->kind == CONS_PLANET && csig->planet_hand < HAND_COUNT) {
                int rec = offsetof(Observation, poker_hands) + csig->planet_hand * (int)sizeof(PokerHandStat);
                float lvl = (float)read_byte(obs, in, rec + offsetof(PokerHandStat, level));
                float plays = (float)read_u16(obs, in, rec + offsetof(PokerHandStat, total_plays));
                v[31] = lvl / 8.0f + plays / 32.0f;
            } else {
                int cslots = read_byte(obs, in, gbase + offsetof(ObservationGlobals, consumable_slots));
                v[31] = (counts[ZONE_CONSUMABLE] < cslots || info.edition == EDITION_NEGATIVE) ? 1.0f : 0.0f;
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                float st = (float)info.state[i];
                v[24 + i] = copysignf(log2f(1.0f + fabsf(st)), st) / 10.0f;
            }
            v[28] = affordable;
            if (kind == 1) {
                int jslots = read_byte(obs, in, gbase + offsetof(ObservationGlobals, joker_slots));
                v[29] = (counts[ZONE_JOKER] < jslots || info.edition == EDITION_NEGATIVE) ? 1.0f : 0.0f;
            } else {
                v[29] = 1.0f;
            }
            v[30] = (float)info.state[0] / 100.0f;
            v[31] = (float)info.state[1] / 100.0f;
        }
    }
}

__host__ __device__ void hand_features(const unsigned char* obs, int64_t in, int n_hand, uint8_t* counts) {
    for (int i = 0; i < REL_HAND_FEATURES; ++i) counts[i] = 0;
    int j_count = read_byte(obs, in, offsetof(Observation, counts) + offsetof(ObservationCounts, joker_count));
    int four_fingers = 0, shortcut = 0, smeared = 0;
    for (int j = 0; j < j_count; ++j) {
        int jb = offsetof(Observation, jokers) + j * (int)sizeof(JokerView);
        if (read_byte(obs, in, jb + offsetof(JokerView, flags)) & PUBLIC_CARD_DEBUFFED) continue;
        int cid = read_u16(obs, in, jb + offsetof(JokerView, center_id));
        if (cid == CENTER_J_FOUR_FINGERS) four_fingers = 1;
        else if (cid == CENTER_J_SHORTCUT) shortcut = 1;
        else if (cid == CENTER_J_SMEARED) smeared = 1;
    }
    for (int h = 0; h < n_hand; ++h) {
        int h_base = offsetof(Observation, hand) + h * (int)sizeof(PlayingCardView);
        if (read_byte(obs, in, h_base + offsetof(PlayingCardView, flags)) & PUBLIC_CARD_FACEDOWN) continue;
        int attr = read_u16(obs, in, h_base + offsetof(PlayingCardView, attributes));
        int rank = attr & 15, suit = (attr >> 4) & 3, enh = (attr >> 6) & 15;
        if (enh == ENHANCEMENT_STONE || rank < 2 || rank > 14) continue;
        counts[rank - 2]++;
        if (enh == ENHANCEMENT_WILD) {
            for (int s = 0; s < 4; ++s) counts[13 + s]++;
        } else if (smeared) {
            int bs = suit < 2 ? 0 : 2;
            counts[13 + bs]++;
            counts[13 + bs + 1]++;
        } else {
            counts[13 + suit]++;
        }
    }
    uint32_t mask = 0;
    for (int r = 0; r < 13; ++r)
        if (counts[r] > 0) mask |= (1u << (r + 2));
    if (mask & (1u << 14)) mask |= (1u << 1);
    for (int r = 2; r <= 14; ++r) {
        if (!(mask & (1u << r))) {
            counts[17 + r - 2] = 0;
            continue;
        }
        int down = 0, up = 0;
        if (!shortcut) {
            while (r - 1 - down >= 1 && (mask & (1u << (r - 1 - down)))) down++;
            while (r + 1 + up <= 14 && (mask & (1u << (r + 1 + up)))) up++;
        } else {
            int cur = r;
            while (cur > 1) {
                if (mask & (1u << (cur - 1))) { cur -= 1; down++; }
                else if (cur > 2 && (mask & (1u << (cur - 2)))) { cur -= 2; down++; }
                else break;
            }
            cur = r;
            while (cur < 14) {
                if (mask & (1u << (cur + 1))) { cur += 1; up++; }
                else if (cur < 13 && (mask & (1u << (cur + 2)))) { cur += 2; up++; }
                else break;
            }
        }
        int len = 1 + down + up;
        if (r == 14) {
            int low_up = 0;
            if (!shortcut) {
                while (2 + low_up <= 14 && (mask & (1u << (2 + low_up)))) low_up++;
            } else {
                int cur = 1;
                while (cur < 14) {
                    if (mask & (1u << (cur + 1))) { cur += 1; low_up++; }
                    else if (cur < 13 && (mask & (1u << (cur + 2)))) { cur += 2; low_up++; }
                    else break;
                }
            }
            if (1 + low_up > len) len = 1 + low_up;
        }
        counts[17 + r - 2] = (uint8_t)(len > 5 ? 5 : len);
    }
    int str_need = four_fingers ? 4 : 5;
    uint16_t straight_mask = (uint16_t)(four_fingers ? 1u : 0u);
    for (int R = 5; R <= 14; ++R) {
        uint32_t win = (mask >> (R - 4)) & 0x1Fu;
        if (popcnt64(win) >= str_need) straight_mask |= (1u << R);
    }
    counts[30] = (uint8_t)(straight_mask & 255);
    counts[31] = (uint8_t)(straight_mask >> 8);
}

__host__ __device__ __forceinline__ float hand_fact_value(int sec, int playing, int flags, int enh, int rank, int suit,
                                                          const uint8_t s_hand_counts[REL_HAND_FEATURES], int d) {
    if (!(sec == ZONE_HAND && playing && !(flags & PUBLIC_CARD_FACEDOWN) && enh != ENHANCEMENT_STONE &&
          rank >= 2 && rank <= 14))
        return 0.0f;
    if (d < 13) return rank == d + 2 ? 1.0f : 0.0f;
    if (d < 17) return (suit == d - 13 || enh == ENHANCEMENT_WILD) ? 1.0f : 0.0f;
    int flush_req = (s_hand_counts[30] & 1u) ? 4 : 5;
    uint16_t windows = ((uint16_t)s_hand_counts[30] | ((uint16_t)s_hand_counts[31] << 8)) & 0xFFE0u;
    if (d < 27) {
        int high = d - 17 + 5;
        return ((windows & (1u << high)) && ((rank >= high - 4 && rank <= high) || (high == 5 && rank == 14))) ? 1.0f
                                                                                                                : 0.0f;
    }
    if (d < 30) return s_hand_counts[rank - 2] >= d - 25 ? 1.0f : 0.0f;
    if (d == 30) {
        for (int color = 0; color < 4; ++color)
            if ((suit == color || enh == ENHANCEMENT_WILD) && s_hand_counts[13 + color] >= flush_req) return 1.0f;
        return 0.0f;
    }
    if ((int)s_hand_counts[17 + rank - 2] >= flush_req) return 1.0f;
    for (int high = 5; high <= 14; ++high)
        if ((windows & (1u << high)) && ((rank >= high - 4 && rank <= high) || (high == 5 && rank == 14))) return 1.0f;
    return 0.0f;
}

__device__ __forceinline__ void ba_fxp_atomic_add(long* addr, float value) {
    atomicAdd((unsigned long long*)addr, (unsigned long long)(long long)__float2ll_rn(value * FXP_SCALE));
}

// ------------------------------------------------------------------ encoder GPU kernels
static constexpr int kScalarOffsets[44] = {
    offsetof(ObservationGlobals, stake), offsetof(ObservationGlobals, win_ante),
    offsetof(ObservationGlobals, stake_scaling), offsetof(ObservationGlobals, blind_on_deck),
    offsetof(ObservationGlobals, ante), offsetof(ObservationGlobals, round),
    offsetof(ObservationGlobals, blind_disabled), offsetof(ObservationGlobals, hand_sort_suit),
    offsetof(ObservationGlobals, boss_rerolled), offsetof(ObservationGlobals, free_rerolls),
    offsetof(ObservationGlobals, reroll_base), offsetof(ObservationGlobals, reroll_increase),
    offsetof(ObservationGlobals, discount_percent), offsetof(ObservationGlobals, hands_per_round),
    offsetof(ObservationGlobals, discards_per_round), offsetof(ObservationGlobals, base_hand_size),
    offsetof(ObservationGlobals, hand_size), offsetof(ObservationGlobals, joker_slots),
    offsetof(ObservationGlobals, consumable_slots), offsetof(ObservationGlobals, skips),
    offsetof(ObservationGlobals, pack_choices), offsetof(ObservationGlobals, pack_kind),
    offsetof(ObservationGlobals, shop_return_phase), offsetof(ObservationGlobals, first_shop_buffoon),
    offsetof(ObservationGlobals, shop_joker_max), offsetof(ObservationGlobals, double_tag),
    offsetof(ObservationGlobals, tag_hand_bonus), offsetof(ObservationGlobals, tag_force_rarity),
    offsetof(ObservationGlobals, tag_force_rarity_count), offsetof(ObservationGlobals, tag_force_edition),
    offsetof(ObservationGlobals, tag_force_edition_count), offsetof(ObservationGlobals, tag_voucher_pending),
    offsetof(ObservationGlobals, tag_coupon_pending), offsetof(ObservationGlobals, tag_coupon_active),
    offsetof(ObservationGlobals, tag_saved_discount), offsetof(ObservationGlobals, tag_investment_pending),
    offsetof(ObservationGlobals, tag_d_six_pending), offsetof(ObservationGlobals, tag_d_six_active),
    offsetof(ObservationGlobals, ecto_penalty), offsetof(ObservationGlobals, gros_michel_extinct),
    offsetof(ObservationGlobals, hands_left), offsetof(ObservationGlobals, discards_left),
    offsetof(ObservationGlobals, hands_played), offsetof(ObservationGlobals, discards_used),
};

static constexpr int kCountOffsets[11] = {
    offsetof(Observation, counts) + offsetof(ObservationCounts, hand_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, joker_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, consumable_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, shop_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, voucher_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, booster_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, pack_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, deck_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, discard_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, special_count),
    offsetof(Observation, counts) + offsetof(ObservationCounts, total_playing_cards),
};

static constexpr float kCountScales[11] = {
    1.0f / 16.0f, 1.0f / 8.0f,  1.0f / 4.0f,   1.0f / 4.0f,   1.0f / 2.0f,  1.0f / 2.0f,
    1.0f / 5.0f,  1.0f / 64.0f, 1.0f / 64.0f,  1.0f / 64.0f,  1.0f / 64.0f,
};

__host__ __device__ __forceinline__ float global_scalar_value(const unsigned char* obs, int64_t in, int base, int s) {
    if (s < 44) {
        float div = (s == 12) ? 100.0f : 8.0f;
        return (float)read_byte(obs, in, base + kScalarOffsets[s]) / div;
    }
    if (s < 46) {
        int off = (s == 44) ? offsetof(ObservationGlobals, unused_discards)
                            : offsetof(ObservationGlobals, tarots_used);
        return (float)read_u16(obs, in, base + off) / 32.0f;
    }
    if (s < 50) {
        if (s == 46) return (float)(int16_t)read_u16(obs, in, base + offsetof(ObservationGlobals, interest_cap)) / 50.0f;
        static constexpr int offs[3] = {offsetof(ObservationGlobals, interest_amount),
                                        offsetof(ObservationGlobals, rental_rate),
                                        offsetof(ObservationGlobals, blind_reward)};
        static constexpr float divs[3] = {5.0f, 10.0f, 10.0f};
        return (float)(int8_t)read_byte(obs, in, base + offs[s - 47]) / divs[s - 47];
    }
    if (s == 50) return (float)read_u32(obs, in, base + offsetof(ObservationGlobals, run_hands_played)) / 64.0f;
    if (s < 54) {
        static constexpr int offs[3] = {offsetof(ObservationGlobals, dollars),
                                        offsetof(ObservationGlobals, reroll_cost),
                                        offsetof(ObservationGlobals, round_earnings)};
        static constexpr float divs[3] = {25.0f, 10.0f, 20.0f};
        return (float)(int32_t)read_u32(obs, in, base + offs[s - 51]) / divs[s - 51];
    }
    if (s < 59) return read_f32(obs, in, base + offsetof(ObservationGlobals, score_features) + 4 * (s - 54)) / 16.0f;
    if (s == 59) {
        float sf5 = read_f32(obs, in, base + offsetof(ObservationGlobals, score_features) + 20);
        return sf5 > 0.0f ? fminf(exp2f(sf5) - 1.0f, 2.0f) : 0.0f;
    }
    return read_f32(obs, in, base + offsetof(ObservationGlobals, joker_rate) + 4 * (s - 60)) / 20.0f;
}

__global__ void encode_globals_kernel(act_t* __restrict__ pooled, const act_t* __restrict__ state_embed,
                                      const unsigned char* __restrict__ obs, int B, int obs_size) {
    int b = blockIdx.x;
    if (b >= B) return;
    int64_t in = (int64_t)b * obs_size;
    int base = offsetof(Observation, globals);
    int deck = read_byte(obs, in, base + offsetof(ObservationGlobals, deck_id));
    int blind = read_u16(obs, in, base + offsetof(ObservationGlobals, blind_id));
    int boss = read_u16(obs, in, base + offsetof(ObservationGlobals, next_boss_id));
    int voucher = read_u16(obs, in, base + offsetof(ObservationGlobals, next_voucher_id));
    int tarot = read_u16(obs, in, base + offsetof(ObservationGlobals, last_tarot_planet));
    int pending = read_u16(obs, in, base + offsetof(ObservationGlobals, pending_free_pack_id));

    int deck_base = offsetof(Observation, plain_deck);
    for (int i = threadIdx.x; i < 52; i += blockDim.x) {
        int slot_off = deck_base + i * (int)sizeof(PlainDeckView);
        pooled[(int64_t)b * TOTAL + OFF_DECK + i * 4 + 0] =
            f2act((float)read_u16(obs, in, slot_off + offsetof(PlainDeckView, unseen)) / 4.0f);
        pooled[(int64_t)b * TOTAL + OFF_DECK + i * 4 + 1] =
            f2act((float)read_u16(obs, in, slot_off + offsetof(PlainDeckView, discard)) / 4.0f);
        pooled[(int64_t)b * TOTAL + OFF_DECK + i * 4 + 2] =
            f2act((float)read_u16(obs, in, slot_off + offsetof(PlainDeckView, played_unseen)) / 4.0f);
        pooled[(int64_t)b * TOTAL + OFF_DECK + i * 4 + 3] =
            f2act((float)read_u16(obs, in, slot_off + offsetof(PlainDeckView, played_discard)) / 4.0f);
    }

    for (int rec = threadIdx.x; rec < HAND_COUNT; rec += blockDim.x) {
        int record = offsetof(Observation, poker_hands) + rec * (int)sizeof(PokerHandStat);
        pooled[(int64_t)b * TOTAL + OFF_POKER + rec * 6 + 0] =
            f2act((float)read_byte(obs, in, record + offsetof(PokerHandStat, visible)));
        pooled[(int64_t)b * TOTAL + OFF_POKER + rec * 6 + 1] =
            f2act((float)read_byte(obs, in, record + offsetof(PokerHandStat, level)) / 8.0f);
        pooled[(int64_t)b * TOTAL + OFF_POKER + rec * 6 + 2] =
            f2act(read_f32(obs, in, record + offsetof(PokerHandStat, chips_log2)) / 16.0f);
        pooled[(int64_t)b * TOTAL + OFF_POKER + rec * 6 + 3] =
            f2act(read_f32(obs, in, record + offsetof(PokerHandStat, mult_log2)) / 16.0f);
        pooled[(int64_t)b * TOTAL + OFF_POKER + rec * 6 + 4] =
            f2act((float)read_u16(obs, in, record + offsetof(PokerHandStat, total_plays)) / 32.0f);
        pooled[(int64_t)b * TOTAL + OFF_POKER + rec * 6 + 5] =
            f2act((float)read_byte(obs, in, record + offsetof(PokerHandStat, round_plays)) / 8.0f);
    }

    for (int bit = threadIdx.x; bit < 64; bit += blockDim.x) {
        int byte = read_byte(obs, in, base + offsetof(ObservationGlobals, redeemed_vouchers_mask) + (bit >> 3));
        pooled[(int64_t)b * TOTAL + OFF_VOUCHER + bit] = f2act((float)((byte >> (bit & 7)) & 1));
    }

    for (int i = threadIdx.x; i < COUNT_FEATURES; i += blockDim.x) {
        int raw = i < 7 ? read_byte(obs, in, kCountOffsets[i]) : read_u16(obs, in, kCountOffsets[i]);
        pooled[(int64_t)b * TOTAL + OFF_COUNTS + i] = f2act((float)raw * kCountScales[i]);
    }

    for (int local = threadIdx.x; local < 48; local += blockDim.x) {
        float val = (local < 24)
                        ? ((blind >= 0 && blind < 31) ? blind_sig_value(&d_BLIND_SIGNATURES[blind], local) : 0.0f)
                        : ((boss >= 0 && boss < 31) ? blind_sig_value(&d_BLIND_SIGNATURES[boss], local - 24) : 0.0f);
        pooled[(int64_t)b * TOTAL + OFF_BLIND_SIG + local] = f2act(val);
    }

    for (int local = threadIdx.x; local < GLOBALS_FEATURES; local += blockDim.x) {
        float value = 0.0f;
        if (local < 48) {
            int d = local & 7, row = local >> 3;
            if (row == 0) value = act2f(state_embed[(STATE_DECK_ROW + (deck < DECK_EMBED_ROWS ? deck : 0)) * 8 + d]);
            else if (row == 1) value = act2f(state_embed[(STATE_BLIND_ROW + (blind < BLIND_COUNT ? blind : 0)) * 8 + d]);
            else if (row == 2) value = act2f(state_embed[(STATE_BLIND_ROW + (boss < BLIND_COUNT ? boss : 0)) * 8 + d]);
            else if (row == 3) {
                int v_idx = (voucher >= CENTER_V_ANTIMATTER && voucher <= CENTER_V_WASTEFUL)
                                ? (voucher - CENTER_V_ANTIMATTER + 1) : 0;
                value = act2f(state_embed[(STATE_VOUCHER_ROW + v_idx) * 8 + d]);
            } else if (row == 4) {
                value = act2f(state_embed[(STATE_TAROT_ROW + (tarot < CENTER_COUNT ? tarot : 0)) * 8 + d]);
            } else {
                value = act2f(state_embed[(STATE_TAROT_ROW + (pending < CENTER_COUNT ? pending : 0)) * 8 + d]);
            }
        } else if (local < OFF_MOST_PLAYED) {
            int phase = read_byte(obs, in, base + offsetof(ObservationGlobals, phase));
            value = (local - OFF_PHASE) == phase ? 1.0f : 0.0f;
        } else if (local < OFF_LAST_HAND) {
            int most = read_byte(obs, in, base + offsetof(ObservationGlobals, most_played_hand));
            value = act2f(state_embed[(STATE_LOCK_ROW + (most < HAND_COUNT ? most : HAND_COUNT)) * 8 + local - OFF_MOST_PLAYED]);
        } else if (local < OFF_LOCK_EMBED) {
            int last = read_byte(obs, in, base + offsetof(ObservationGlobals, last_hand_type));
            value = act2f(state_embed[(STATE_LOCK_ROW + (last < HAND_COUNT ? last : HAND_COUNT)) * 8 + local - OFF_LAST_HAND]);
        } else if (local < OFF_PLAYED_HANDS) {
            int lock_raw = read_byte(obs, in, base + offsetof(ObservationGlobals, blind_only_hand));
            value = act2f(state_embed[(STATE_LOCK_ROW + (lock_raw < HAND_COUNT ? lock_raw : HAND_COUNT)) * 8 + local - OFF_LOCK_EMBED]);
        } else if (local < OFF_PLANET_USAGE) {
            int d = local - OFF_PLAYED_HANDS;
            uint32_t m = read_u16(obs, in, base + offsetof(ObservationGlobals, blind_hands_mask)) & 0x0FFFu;
            float sum = 0.0f;
            while (m) {
                int h = ctz32(m);
                m &= m - 1;
                sum += act2f(state_embed[(STATE_PLAYED_HAND_ROW + h) * 8 + d]);
            }
            value = sum;
        } else if (local < OFF_SKIP_EMBED) {
            int d = local - OFF_PLANET_USAGE;
            uint32_t m = read_u16(obs, in, base + offsetof(ObservationGlobals, planet_usage_mask)) & 0x0FFFu;
            float sum = 0.0f;
            while (m) {
                int h = ctz32(m);
                m &= m - 1;
                sum += act2f(state_embed[(STATE_PLANET_HAND_ROW + h) * 8 + d]);
            }
            value = sum;
        } else if (local < OFF_TAG_EMBED) {
            int d = local - OFF_SKIP_EMBED;
            int skip_mask = read_byte(obs, in, base + offsetof(ObservationGlobals, blind_skipped_mask));
            float sum = 0.0f;
            for (int s = 0; s < 3; ++s)
                if ((skip_mask >> s) & 1) sum += act2f(state_embed[(STATE_SKIP_ROW + s) * 8 + d]);
            value = sum;
        } else if (local < OFF_BLIND_TAGS) {
            int atag = read_byte(obs, in, base + offsetof(ObservationGlobals, active_tag));
            value = act2f(state_embed[(STATE_TAG_ROW + (atag < TAG_COUNT ? atag : 0)) * 8 + local - OFF_TAG_EMBED]);
        } else if (local < OFF_ANCIENT_SUIT) {
            int item = (local - OFF_BLIND_TAGS) >> 2, d = (local - OFF_BLIND_TAGS) & 3;
            int tag = read_byte(obs, in, base + offsetof(ObservationGlobals, blind_tags) + item);
            value = act2f(state_embed[(STATE_TAG_ROW + (tag < TAG_COUNT ? tag : 0)) * 8 + d]);
        } else if (local < OFF_IDOL_RANK) {
            int suit = read_byte(obs, in, base + offsetof(ObservationGlobals, ancient_suit));
            value = act2f(state_embed[(STATE_SUIT_ROW + (suit < 4 ? suit : 0)) * 8 + local - OFF_ANCIENT_SUIT]);
        } else if (local < OFF_IDOL_SUIT) {
            int rank = read_byte(obs, in, base + offsetof(ObservationGlobals, idol_rank));
            value = act2f(state_embed[(STATE_RANK_ROW + (rank < 15 ? rank : 0)) * 8 + local - OFF_IDOL_RANK]);
        } else if (local < OFF_MAIL_RANK) {
            int suit = read_byte(obs, in, base + offsetof(ObservationGlobals, idol_suit));
            value = act2f(state_embed[(STATE_SUIT_ROW + (suit < 4 ? suit : 0)) * 8 + local - OFF_IDOL_SUIT]);
        } else if (local < OFF_CASTLE_SUIT) {
            int rank = read_byte(obs, in, base + offsetof(ObservationGlobals, mail_rank));
            value = act2f(state_embed[(STATE_RANK_ROW + (rank < 15 ? rank : 0)) * 8 + local - OFF_MAIL_RANK]);
        } else if (local < OFF_ORBITAL) {
            int suit = read_byte(obs, in, base + offsetof(ObservationGlobals, castle_suit));
            value = act2f(state_embed[(STATE_SUIT_ROW + (suit < 4 ? suit : 0)) * 8 + local - OFF_CASTLE_SUIT]);
        } else if (local < OFF_SCALARS) {
            int item = (local - OFF_ORBITAL) >> 3, d = (local - OFF_ORBITAL) & 7;
            int hand = read_byte(obs, in, base + offsetof(ObservationGlobals, orbital_hands) + item);
            value = act2f(state_embed[(STATE_LOCK_ROW + (hand < HAND_COUNT ? hand : HAND_COUNT)) * 8 + d]);
        } else {
            value = global_scalar_value(obs, in, base, local - OFF_SCALARS);
        }
        pooled[(int64_t)b * TOTAL + OFF_GLOBALS + local] = f2act(value);
    }
}

template <int Threads>
__global__ void __launch_bounds__(Threads, 4) encode_tokens_kernel(
    act_t* __restrict__ pooled, act_t* __restrict__ keys, int* __restrict__ counts_out,
    int* __restrict__ relu_mask, int* __restrict__ pool_argmax, const act_t* __restrict__ token_w,
    const act_t* __restrict__ token_b, const act_t* __restrict__ token_embed,
    const unsigned char* __restrict__ obs, int B, int obs_size) {
    static_assert(Threads == 64);
    constexpr int TOKEN_WARPS = Threads / 32;
    __shared__ float s_pool_sum[TOKEN_WARPS][POOL_SECTIONS][TOKEN_DIM];
    __shared__ float s_special_sum[TOKEN_WARPS][TOKEN_DIM];
    __shared__ float rank_memory[TOKEN_WARPS][13][TOKEN_DIM];
    __shared__ float hand_facts[TOKEN_WARPS][32];
    __shared__ unsigned long long s_pool_max[MAX_POOL_SECTIONS][TOKEN_DIM];
    __shared__ float s_raw[TOKEN_WARPS][RAW_DIM];
    __shared__ int s_counts[POOL_SECTIONS];
    __shared__ int s_total;
    __shared__ uint8_t s_hand_counts[REL_HAND_FEATURES];

    int b = blockIdx.x;
    if (b >= B) return;
    int64_t in = (int64_t)b * obs_size;
    if (threadIdx.x == 0) {
        live_counts(obs, in, s_counts);
        int tot = 0;
        for (int s = 0; s < POOL_SECTIONS; ++s) tot += s_counts[s];
        assert(tot <= KEY_CAP);
        s_total = tot;
        hand_features(obs, in, s_counts[ZONE_HAND], s_hand_counts);
    }
    for (int i = threadIdx.x; i < TOKEN_WARPS * POOL_SECTIONS * TOKEN_DIM; i += blockDim.x)
        ((float*)s_pool_sum)[i] = 0.0f;
    for (int i = threadIdx.x; i < TOKEN_WARPS * TOKEN_DIM; i += blockDim.x) ((float*)s_special_sum)[i] = 0.0f;
    for (int i = threadIdx.x; i < TOKEN_WARPS * 32; i += blockDim.x) ((float*)hand_facts)[i] = 0.0f;
    for (int i = threadIdx.x; i < MAX_POOL_FEATURES; i += blockDim.x) s_pool_max[i >> 5][i & 31] = 0;
    for (int i = threadIdx.x; i < TOKEN_WARPS * RANK_MEMORY_FEATURES; i += blockDim.x)
        ((float*)rank_memory)[i] = 0.0f;
    for (int i = threadIdx.x; i < UNPOOLED_SLOTS * TOKEN_DIM; i += blockDim.x)
        pooled[(int64_t)b * TOTAL + OFF_SLOTS + i] = f2act(0.0f);
    __syncthreads();

    int total = s_total;
    if (counts_out && threadIdx.x < POOL_SECTIONS) counts_out[b * POOL_SECTIONS + threadIdx.x] = s_counts[threadIdx.x];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    for (int slot = warp; slot < total; slot += TOKEN_WARPS) {
        int id = 0, sec = 0, playing = 0, enh = 0, ed = 0, seal = 0, flags = 0, local = 0, state0 = 0;
        if (lane == 0) {
            sec = slot_section(s_counts, slot, &local);
            TokenInfo info = token_info(obs, in, s_counts, slot);
            token_features(obs, in, s_counts, info, s_raw[warp]);
            id = info.id;
            playing = info.playing;
            enh = info.enhancement;
            ed = info.edition;
            seal = info.seal;
            flags = info.flags;
            state0 = info.state[0];
        }
        uint32_t p0 = SHFL_IDX((uint32_t)((id & 0xFFFF) | (sec << 16) | (playing << 24) | ((local & 0x7F) << 25)), 0);
        uint32_t p1 = SHFL_IDX((uint32_t)(enh | (ed << 8) | (seal << 16) | (flags << 24)), 0);
        state0 = SHFL_IDX(state0, 0);
        id = (int)(p0 & 0xFFFFu);
        sec = (int)((p0 >> 16) & 0xFFu);
        playing = (int)((p0 >> 24) & 1u);
        local = (int)((p0 >> 25) & 0x7Fu);
        enh = (int)(p1 & 0xFFu);
        ed = (int)((p1 >> 8) & 0xFFu);
        seal = (int)((p1 >> 16) & 0xFFu);
        flags = (int)((p1 >> 24) & 0xFFu);
        int rank = playing ? id >> 8 : 0;
        int suit = playing ? id & 0xFF : 0;
        bool visible_rs = playing && !(flags & PUBLIC_CARD_FACEDOWN) && enh != ENHANCEMENT_STONE && rank >= 2 && rank <= 14;

        float z = act2f(token_b[lane]) + act2f(token_embed[(TOKEN_ZONE_ROW + sec) * TOKEN_DIM + lane]);
        if (playing) {
            if (visible_rs) {
                float r_emb = act2f(token_embed[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + lane]);
                float s_emb = act2f(token_embed[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + lane]);
                z += r_emb + s_emb + r_emb * s_emb;
            }
        } else {
            z += act2f(token_embed[(TOKEN_CENTER_ROW + id) * TOKEN_DIM + lane]);
        }
        int kind = entity_kind(playing, id, d_CONSUMABLE_SIGNATURES);
        if (sec == ZONE_HAND) {
            z += act2f(token_embed[(TOKEN_HAND_POS_ROW + local) * TOKEN_DIM + lane]);
            if (visible_rs) {
                int rank_count = min((int)s_hand_counts[rank - 2], 5);
                int suit_count = min((int)s_hand_counts[13 + suit], 5);
                int run_length = (int)s_hand_counts[17 + rank - 2];
                uint16_t sm = ((uint16_t)s_hand_counts[30] | ((uint16_t)s_hand_counts[31] << 8)) & 0xFFE0u;
                z += act2f(token_embed[(TOKEN_RANK_COUNT_ROW + rank_count) * TOKEN_DIM + lane]);
                z += act2f(token_embed[(TOKEN_SUIT_COUNT_ROW + suit_count) * TOKEN_DIM + lane]);
                z += act2f(token_embed[(TOKEN_RUN_LENGTH_ROW + run_length) * TOKEN_DIM + lane]);
                for (int R = 5; R <= 14; ++R)
                    if ((sm & (1u << R)) && ((rank >= R - 4 && rank <= R) || (rank == 14 && R == 5)))
                        z += act2f(token_embed[(TOKEN_STRAIGHT_ANCHOR_ROW + (R - 5)) * TOKEN_DIM + lane]);
            }
        } else if (sec == ZONE_JOKER) {
            z += act2f(token_embed[(TOKEN_JOKER_POS_ROW + local) * TOKEN_DIM + lane]);
        } else if (sec == ZONE_CONSUMABLE) {
            z += act2f(token_embed[(TOKEN_CONSUMABLE_POS_ROW + local) * TOKEN_DIM + lane]);
        }
        if (!playing && id >= 0 && id < CENTER_COUNT) {
            if (kind == 2) {
                const ConsumableSignature* csig = &d_CONSUMABLE_SIGNATURES[id];
                z += act2f(token_embed[(TOKEN_CONSUMABLE_CLASS_ROW + consumable_class((uint16_t)id)) * TOKEN_DIM + lane]);
                if (csig->kind < 20) z += act2f(token_embed[(TOKEN_CONS_KIND_ROW + csig->kind) * TOKEN_DIM + lane]);
                if (csig->target_effect == TARGET_SUIT && csig->target_value < 4)
                    z += act2f(token_embed[(TOKEN_SUIT_ROW + csig->target_value) * TOKEN_DIM + lane]);
                else if (csig->target_effect == TARGET_ENHANCEMENT && csig->target_value > 0 && csig->target_value < 9)
                    z += act2f(token_embed[(TOKEN_ENH_ROW + csig->target_value) * TOKEN_DIM + lane]);
                else if (csig->target_effect == TARGET_SEAL && csig->target_value > 0 && csig->target_value < 5)
                    z += act2f(token_embed[(TOKEN_SEAL_ROW + csig->target_value) * TOKEN_DIM + lane]);
                else if (csig->kind == CONS_PLANET && csig->planet_hand < HAND_COUNT)
                    z += act2f(token_embed[(TOKEN_HAND_TYPE_ROW + csig->planet_hand) * TOKEN_DIM + lane]);
            } else if (kind == 1) {
                const JokerSignature* jsig = &d_JOKER_SIGNATURES[id];
                if (jsig->trigger < 7) z += act2f(token_embed[(TOKEN_JOKER_TRIG_ROW + jsig->trigger) * TOKEN_DIM + lane]);
                if (jsig->condition < 11) z += act2f(token_embed[(TOKEN_JOKER_COND_ROW + jsig->condition) * TOKEN_DIM + lane]);
                if (jsig->scale < 18) z += act2f(token_embed[(TOKEN_JOKER_SCALE_ROW + jsig->scale) * TOKEN_DIM + lane]);
                if (jsig->rule < 6) z += act2f(token_embed[(TOKEN_JOKER_RULE_ROW + jsig->rule) * TOKEN_DIM + lane]);
                if (jsig->condition == SIG_COND_SUIT && jsig->cond_value < 4)
                    z += act2f(token_embed[(TOKEN_SUIT_ROW + jsig->cond_value) * TOKEN_DIM + lane]);
                else if (jsig->condition == SIG_COND_RANK && jsig->cond_value >= 2 && jsig->cond_value <= 14)
                    z += act2f(token_embed[(TOKEN_RANK_ROW + jsig->cond_value) * TOKEN_DIM + lane]);
                else if (jsig->condition == SIG_COND_RANK_SET && (jsig->rank_mask & 0x1FFFu)) {
                    uint32_t rm = jsig->rank_mask & 0x1FFFu;
                    float inv_rm = 1.0f / (float)popcnt64(rm);
                    while (rm) {
                        int r = ctz32(rm);
                        rm &= rm - 1;
                        z += inv_rm * act2f(token_embed[(TOKEN_RANK_ROW + r + 2) * TOKEN_DIM + lane]);
                    }
                } else if (jsig->condition == SIG_COND_HAND_TYPE && jsig->cond_value < HAND_COUNT)
                    z += act2f(token_embed[(TOKEN_HAND_TYPE_ROW + jsig->cond_value) * TOKEN_DIM + lane]);
                else if (jsig->condition == SIG_COND_ENHANCEMENT && jsig->cond_value > 0 && jsig->cond_value < 9)
                    z += act2f(token_embed[(TOKEN_ENH_ROW + jsig->cond_value) * TOKEN_DIM + lane]);
                if (id == CENTER_J_TODO_LIST && state0 >= 0 && state0 < HAND_COUNT)
                    z += act2f(token_embed[(TOKEN_HAND_TYPE_ROW + state0) * TOKEN_DIM + lane]);
            }
        }
        if (enh > 0 && enh < 9) z += act2f(token_embed[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + lane]);
        if (ed > 0 && ed < 5) z += act2f(token_embed[(TOKEN_ED_ROW + ed) * TOKEN_DIM + lane]);
        if (seal > 0 && seal < 5) z += act2f(token_embed[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + lane]);
#pragma unroll
        for (int f = 0; f < CARD_FLAG_ROWS; ++f)
            if ((flags >> f) & 1) z += act2f(token_embed[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + lane]);
        int tw_row = (kind * TOKEN_DIM + lane) * RAW_DIM;
#pragma unroll
        for (int k = 0; k < RAW_DIM; ++k) z += act2f(token_w[tw_row + k]) * s_raw[warp][k];
        float token_value = fmaxf(z, 0.0f);
        if (relu_mask) {
            uint32_t mask = BALLOT_32(token_value > 0.0f);
            if (lane == 0) relu_mask[(int64_t)b * KEY_CAP + slot] = (int)mask;
        }
        float fact = hand_fact_value(sec, playing, flags, enh, rank, suit, s_hand_counts, lane);
        if (keys) {
            keys[((int64_t)b * KEY_CAP + slot) * KEY_DIM + lane] = f2act(token_value);
            keys[((int64_t)b * KEY_CAP + slot) * KEY_DIM + 32 + lane] = f2act(fact);
        }
        int us = unpooled_slot(sec, local);
        if (us >= 0) pooled[(int64_t)b * TOTAL + OFF_SLOTS + us * TOKEN_DIM + lane] = f2act(token_value);
        hand_facts[warp][lane] += fact;
        s_pool_sum[warp][sec][lane] += token_value;
        if (sec == ZONE_HAND && visible_rs) rank_memory[warp][rank - 2][lane] += token_value;
        int max_section = sec == ZONE_HAND ? 0 : sec == ZONE_JOKER ? 1 : sec == ZONE_CONSUMABLE ? 2
                          : sec == ZONE_SHOP_MAIN ? 3 : -1;
        if (max_section >= 0 && token_value > 0.0f) {
            unsigned long long packed =
                ((unsigned long long)__float_as_uint(token_value) << 32) | (unsigned int)(UINT_MAX - slot);
            atomicMax(&s_pool_max[max_section][lane], packed);
        }
        SYNC_WARP();
    }

    int special_count = read_u16(obs, in, offsetof(Observation, counts) + offsetof(ObservationCounts, special_count));
    for (int special = warp; special < special_count; special += TOKEN_WARPS) {
        int rank = 0, suit = 0, enh = 0, ed = 0, seal = 0, flags = 0, location = 0;
        if (lane == 0) {
            int offset = offsetof(Observation, specials) + special * (int)sizeof(DeckCardView);
            int attr = read_u16(obs, in, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, attributes));
            rank = attr & 15;
            suit = (attr >> 4) & 3;
            enh = (attr >> 6) & 15;
            ed = (attr >> 10) & 7;
            seal = (attr >> 13) & 7;
            flags = read_byte(obs, in, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, flags));
            int perma = (int16_t)read_u16(obs, in, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, perma_bonus));
            location = read_byte(obs, in, offset + offsetof(DeckCardView, location));
            assert(location < 2);
            for (int k = 0; k < RAW_DIM; ++k) s_raw[warp][k] = 0.0f;
            s_raw[warp][0] = (float)rank / 14.0f;
            s_raw[warp][1] = (float)suit / 3.0f;
            s_raw[warp][2] = (float)enh / 8.0f;
            s_raw[warp][3] = (float)ed / 4.0f;
            s_raw[warp][4] = (float)seal / 4.0f;
            s_raw[warp][5] = (float)flags / 127.0f;
            s_raw[warp][7] = 1.0f;
            s_raw[warp][24] = (float)perma / (fabsf((float)perma) + 10.0f);
            s_raw[warp][25] = (float)perma / 100.0f;
        }
        rank = SHFL_IDX(rank, 0);
        suit = SHFL_IDX(suit, 0);
        enh = SHFL_IDX(enh, 0);
        ed = SHFL_IDX(ed, 0);
        seal = SHFL_IDX(seal, 0);
        flags = SHFL_IDX(flags, 0);
        location = SHFL_IDX(location, 0);
        float rv = act2f(token_embed[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + lane]);
        float sv = act2f(token_embed[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + lane]);
        float z = act2f(token_b[lane]) + act2f(token_embed[(TOKEN_ZONE_ROW + SPECIAL_ZONE) * TOKEN_DIM + lane]) +
                  act2f(token_embed[(TOKEN_LOCATION_ROW + location) * TOKEN_DIM + lane]) + rv + sv + rv * sv;
        if (enh > 0 && enh < 9) z += act2f(token_embed[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + lane]);
        if (ed > 0 && ed < 5) z += act2f(token_embed[(TOKEN_ED_ROW + ed) * TOKEN_DIM + lane]);
        if (seal > 0 && seal < 5) z += act2f(token_embed[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + lane]);
#pragma unroll
        for (int f = 0; f < CARD_FLAG_ROWS; ++f)
            if ((flags >> f) & 1) z += act2f(token_embed[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + lane]);
#pragma unroll
        for (int k = 0; k < RAW_DIM; ++k) z += act2f(token_w[lane * RAW_DIM + k]) * s_raw[warp][k];
        s_special_sum[warp][lane] += fmaxf(z, 0.0f);
        SYNC_WARP();
    }

    __syncthreads();
    for (int w = 1; w < TOKEN_WARPS; ++w) {
        for (int i = threadIdx.x; i < POOL_SECTIONS * TOKEN_DIM; i += blockDim.x)
            ((float*)s_pool_sum[0])[i] += ((float*)s_pool_sum[w])[i];
        for (int i = threadIdx.x; i < TOKEN_DIM; i += blockDim.x) s_special_sum[0][i] += s_special_sum[w][i];
    }
    __syncthreads();

    for (int i = threadIdx.x; i < MAX_POOL_FEATURES; i += blockDim.x) {
        unsigned long long packed = s_pool_max[i >> 5][i & 31];
        float value = __uint_as_float((unsigned int)(packed >> 32));
        int slot = packed ? (int)(UINT_MAX - (unsigned int)packed) : -1;
        pooled[(int64_t)b * TOTAL + OFF_MAX_POOL + i] = f2act(value);
        if (pool_argmax) pool_argmax[(int64_t)b * MAX_POOL_FEATURES + i] = slot;
    }
    for (int i = threadIdx.x; i < RANK_MEMORY_FEATURES; i += blockDim.x) {
        float value = 0.0f;
        for (int w = 0; w < TOKEN_WARPS; ++w) value += ((float*)rank_memory[w])[i];
        pooled[(int64_t)b * TOTAL + OFF_RANK_MEMORY + i] = f2act(value / 4.0f);
    }
    if (threadIdx.x < 32) {
        float value = 0.0f;
        for (int w = 0; w < TOKEN_WARPS; ++w) value += hand_facts[w][threadIdx.x];
        pooled[(int64_t)b * TOTAL + OFF_HAND_FACTS + threadIdx.x] = f2act(value / 8.0f);
    }
    for (int c = threadIdx.x; c < POOLED_FEATURES; c += blockDim.x) {
        int sec = c >> 5, d = c & 31, cnt = s_counts[sec];
        pooled[(int64_t)b * TOTAL + OFF_POOLED + c] = f2act(cnt > 0 ? s_pool_sum[0][sec][d] / (float)cnt : 0.0f);
    }
    if (threadIdx.x < SPECIAL_FEATURES)
        pooled[(int64_t)b * TOTAL + OFF_SPECIAL + threadIdx.x] = f2act(s_special_sum[0][threadIdx.x] / 16.0f);
    for (int d = threadIdx.x; d < HAND_SUM_FEATURES; d += blockDim.x)
        pooled[(int64_t)b * TOTAL + OFF_HAND_SUM + d] = f2act(s_pool_sum[0][ZONE_HAND][d] / 8.0f);
}

static constexpr int ENC_TW_N = TOKEN_KINDS * TOKEN_DIM * RAW_DIM;
static constexpr int ENC_TB_N = TOKEN_DIM;
static constexpr int ENC_TE_N = TOKEN_EMBED_ROWS * TOKEN_DIM;
static constexpr int ENC_SE_N = STATE_EMBED_ROWS * STATE_EMBED_DIM;
static constexpr int ENC_ACC_TOTAL = ENC_TW_N + ENC_TB_N + ENC_TE_N + ENC_SE_N;

template <int stripes>
__global__ void ba_fxp_to_f32_kernel(float* __restrict__ d_tw, float* __restrict__ d_tb, float* __restrict__ d_te,
                                     float* __restrict__ d_se, const long* __restrict__ src) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ENC_ACC_TOTAL) return;
    float* dsts[4] = {d_tw, d_tb, d_te, d_se};
    constexpr int sizes[4] = {ENC_TW_N, ENC_TB_N, ENC_TE_N, ENC_SE_N};
    int offset = 0;
    for (int k = 0; k < 4; ++k) {
        int sz = sizes[k];
        if (i < offset + sz) {
            if (!dsts[k]) return;
            long sum = 0;
            for (int st = 0; st < stripes; ++st) sum += src[(long)offset * stripes + (long)st * sz + (i - offset)];
            dsts[k][i - offset] = (float)((double)sum * FXP_INV);
            return;
        }
        offset += sz;
    }
}

template <int stripes, int Threads>
__global__ void __launch_bounds__(Threads, 4) ba_token_backward_kernel(
    const float* __restrict__ d_pooled, const float* __restrict__ key_grad, const int* __restrict__ counts_data,
    const int* __restrict__ relu_mask, const int* __restrict__ pool_argmax, long* __restrict__ token_w_acc,
    long* __restrict__ token_b_acc, long* __restrict__ token_embed_acc, long* __restrict__ state_embed_acc,
    const act_t* __restrict__ token_w, const act_t* __restrict__ token_b, const act_t* __restrict__ token_embed,
    const unsigned char* __restrict__ obs, int obs_size, int B) {
    int stripe = blockIdx.x % stripes;
    token_w_acc += (long)stripe * ENC_TW_N;
    token_b_acc += (long)stripe * ENC_TB_N;
    token_embed_acc += (long)stripe * ENC_TE_N;
    state_embed_acc += (long)stripe * ENC_SE_N;
    constexpr int TOKEN_WARPS = Threads / 32;
    __shared__ float raw[TOKEN_WARPS][RAW_DIM];
    __shared__ int s_counts[POOL_SECTIONS];
    __shared__ int s_total;
    __shared__ float s_token_b[TOKEN_DIM];
    __shared__ float s_token_w[TOKEN_DIM][RAW_DIM + 1];
    __shared__ uint8_t s_hand_counts[REL_HAND_FEATURES];

    int b = blockIdx.x;
    if (b >= B) return;
    int64_t in = (int64_t)b * obs_size;
    if (threadIdx.x < POOL_SECTIONS) s_counts[threadIdx.x] = counts_data[b * POOL_SECTIONS + threadIdx.x];
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int s = 0; s < POOL_SECTIONS; ++s) tot += counts_data[b * POOL_SECTIONS + s];
        s_total = tot;
        hand_features(obs, in, counts_data[b * POOL_SECTIONS + ZONE_HAND], s_hand_counts);
    }
    for (int i = threadIdx.x; i < TOKEN_DIM; i += blockDim.x) s_token_b[i] = 0.0f;
    for (int i = threadIdx.x; i < TOKEN_DIM * RAW_DIM; i += blockDim.x) s_token_w[i / RAW_DIM][i % RAW_DIM] = 0.0f;
    __syncthreads();

    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, d = lane;
    float part_b = 0.0f, part_w[RAW_DIM] = {};
    int total = s_total, base = offsetof(Observation, globals);

    if (warp == 0) {
        int octet = lane >> 3, sub = lane & 7;
        if (octet == 0) {
            int deck = read_byte(obs, in, base + offsetof(ObservationGlobals, deck_id));
            float gd = d_pooled[(int64_t)b * TOTAL + OFF_DECK_EMBED + sub];
            if (gd != 0.0f)
                ba_fxp_atomic_add(&state_embed_acc[(STATE_DECK_ROW + (deck < DECK_EMBED_ROWS ? deck : 0)) * 8 + sub], gd);
            int blind = read_u16(obs, in, base + offsetof(ObservationGlobals, blind_id));
            float gb = d_pooled[(int64_t)b * TOTAL + OFF_BLIND_EMBED + sub];
            if (gb != 0.0f)
                ba_fxp_atomic_add(&state_embed_acc[(STATE_BLIND_ROW + (blind < BLIND_COUNT ? blind : 0)) * 8 + sub], gb);
        } else if (octet == 1) {
            int boss = read_u16(obs, in, base + offsetof(ObservationGlobals, next_boss_id));
            float gb = d_pooled[(int64_t)b * TOTAL + OFF_BOSS_EMBED + sub];
            if (gb != 0.0f)
                ba_fxp_atomic_add(&state_embed_acc[(STATE_BLIND_ROW + (boss < BLIND_COUNT ? boss : 0)) * 8 + sub], gb);
            int voucher = read_u16(obs, in, base + offsetof(ObservationGlobals, next_voucher_id));
            int v_idx = (voucher >= CENTER_V_ANTIMATTER && voucher <= CENTER_V_WASTEFUL)
                            ? (voucher - CENTER_V_ANTIMATTER + 1) : 0;
            float gv = d_pooled[(int64_t)b * TOTAL + OFF_VOUCHER_EMBED + sub];
            if (gv != 0.0f) ba_fxp_atomic_add(&state_embed_acc[(STATE_VOUCHER_ROW + v_idx) * 8 + sub], gv);
        } else if (octet == 2) {
            int tarot = read_u16(obs, in, base + offsetof(ObservationGlobals, last_tarot_planet));
            float gt = d_pooled[(int64_t)b * TOTAL + OFF_TAROT_EMBED + sub];
            if (gt != 0.0f)
                ba_fxp_atomic_add(&state_embed_acc[(STATE_TAROT_ROW + (tarot < CENTER_COUNT ? tarot : 0)) * 8 + sub], gt);
            int lock_raw = read_byte(obs, in, base + offsetof(ObservationGlobals, blind_only_hand));
            float gl = d_pooled[(int64_t)b * TOTAL + OFF_LOCK_EMBED + sub];
            if (gl != 0.0f)
                ba_fxp_atomic_add(&state_embed_acc[(STATE_LOCK_ROW + (lock_raw < HAND_COUNT ? lock_raw : HAND_COUNT)) * 8 + sub], gl);
        } else {
            uint32_t hm = read_u16(obs, in, base + offsetof(ObservationGlobals, blind_hands_mask)) & 0x0FFFu;
            float gh = d_pooled[(int64_t)b * TOTAL + OFF_PLAYED_HANDS + sub];
            if (gh != 0.0f) {
                while (hm) {
                    int h = ctz32(hm);
                    hm &= hm - 1;
                    ba_fxp_atomic_add(&state_embed_acc[(STATE_PLAYED_HAND_ROW + h) * 8 + sub], gh);
                }
            }
            uint32_t pm = read_u16(obs, in, base + offsetof(ObservationGlobals, planet_usage_mask)) & 0x0FFFu;
            float gp = d_pooled[(int64_t)b * TOTAL + OFF_PLANET_USAGE + sub];
            if (gp != 0.0f) {
                while (pm) {
                    int h = ctz32(pm);
                    pm &= pm - 1;
                    ba_fxp_atomic_add(&state_embed_acc[(STATE_PLANET_HAND_ROW + h) * 8 + sub], gp);
                }
            }
            if (sub < 4) {
                int sm = read_byte(obs, in, base + offsetof(ObservationGlobals, blind_skipped_mask));
                float gs = d_pooled[(int64_t)b * TOTAL + OFF_SKIP_EMBED + sub];
                if (gs != 0.0f)
                    for (int s = 0; s < 3; ++s)
                        if ((sm >> s) & 1) ba_fxp_atomic_add(&state_embed_acc[(STATE_SKIP_ROW + s) * 8 + sub], gs);
                int atag = read_byte(obs, in, base + offsetof(ObservationGlobals, active_tag));
                float gat = d_pooled[(int64_t)b * TOTAL + OFF_TAG_EMBED + sub];
                if (gat != 0.0f)
                    ba_fxp_atomic_add(&state_embed_acc[(STATE_TAG_ROW + (atag < TAG_COUNT ? atag : 0)) * 8 + sub], gat);
                for (int bi = 0; bi < 2; ++bi) {
                    int btag = read_byte(obs, in, base + offsetof(ObservationGlobals, blind_tags) + bi);
                    float gbt = d_pooled[(int64_t)b * TOTAL + OFF_BLIND_TAGS + bi * 4 + sub];
                    if (gbt != 0.0f)
                        ba_fxp_atomic_add(&state_embed_acc[(STATE_TAG_ROW + (btag < TAG_COUNT ? btag : 0)) * 8 + sub], gbt);
                }
            }
        }
    }

    if (threadIdx.x < 8) {
        int s = threadIdx.x;
        int pending = read_u16(obs, in, base + offsetof(ObservationGlobals, pending_free_pack_id));
        float gp = d_pooled[(int64_t)b * TOTAL + OFF_PENDING_EMBED + s];
        if (gp != 0.0f)
            ba_fxp_atomic_add(&state_embed_acc[(STATE_TAROT_ROW + (pending < CENTER_COUNT ? pending : 0)) * 8 + s], gp);
        int most = read_byte(obs, in, base + offsetof(ObservationGlobals, most_played_hand));
        float gm = d_pooled[(int64_t)b * TOTAL + OFF_MOST_PLAYED + s];
        if (gm != 0.0f)
            ba_fxp_atomic_add(&state_embed_acc[(STATE_LOCK_ROW + (most < HAND_COUNT ? most : HAND_COUNT)) * 8 + s], gm);
        int last = read_byte(obs, in, base + offsetof(ObservationGlobals, last_hand_type));
        float gl = d_pooled[(int64_t)b * TOTAL + OFF_LAST_HAND + s];
        if (gl != 0.0f)
            ba_fxp_atomic_add(&state_embed_acc[(STATE_LOCK_ROW + (last < HAND_COUNT ? last : HAND_COUNT)) * 8 + s], gl);
        static constexpr int offs[5] = {
            offsetof(ObservationGlobals, ancient_suit), offsetof(ObservationGlobals, idol_rank),
            offsetof(ObservationGlobals, idol_suit),    offsetof(ObservationGlobals, mail_rank),
            offsetof(ObservationGlobals, castle_suit),
        };
        static constexpr int outs[5] = {OFF_ANCIENT_SUIT, OFF_IDOL_RANK, OFF_IDOL_SUIT, OFF_MAIL_RANK, OFF_CASTLE_SUIT};
        for (int t = 0; t < 5; ++t) {
            int val = read_byte(obs, in, base + offs[t]);
            bool is_suit = (t == 0 || t == 2 || t == 4);
            int row = is_suit ? (STATE_SUIT_ROW + (val < 4 ? val : 0)) : (STATE_RANK_ROW + (val < 15 ? val : 0));
            float gt = d_pooled[(int64_t)b * TOTAL + outs[t] + s];
            if (gt != 0.0f) ba_fxp_atomic_add(&state_embed_acc[row * 8 + s], gt);
        }
        for (int item = 0; item < 3; ++item) {
            int hand = read_byte(obs, in, base + offsetof(ObservationGlobals, orbital_hands) + item);
            float go = d_pooled[(int64_t)b * TOTAL + OFF_ORBITAL + item * 8 + s];
            if (go != 0.0f)
                ba_fxp_atomic_add(&state_embed_acc[(STATE_LOCK_ROW + (hand < HAND_COUNT ? hand : HAND_COUNT)) * 8 + s], go);
        }
    }

    for (int slot = warp; slot < total; slot += TOKEN_WARPS) {
        int id = 0, zone = 0, is_playing = 0, enh = 0, ed = 0, seal = 0, flags = 0, state0 = 0;
        if (lane == 0) {
            TokenInfo info = token_info(obs, in, s_counts, slot);
            token_features(obs, in, s_counts, info, raw[warp]);
            id = info.id;
            zone = info.zone;
            is_playing = info.playing;
            enh = info.enhancement;
            ed = info.edition;
            seal = info.seal;
            flags = info.flags;
            state0 = info.state[0];
        }
        uint32_t p0 = SHFL_IDX((uint32_t)((id & 0xFFFF) | (zone << 16) | (is_playing << 24)), 0);
        uint32_t p1 = SHFL_IDX((uint32_t)(enh | (ed << 8) | (seal << 16) | (flags << 24)), 0);
        state0 = SHFL_IDX(state0, 0);
        id = (int)(p0 & 0xFFFFu);
        zone = (int)((p0 >> 16) & 0xFFu);
        is_playing = (int)((p0 >> 24) & 1u);
        enh = (int)(p1 & 0xFFu);
        ed = (int)((p1 >> 8) & 0xFFu);
        seal = (int)((p1 >> 16) & 0xFFu);
        flags = (int)((p1 >> 24) & 0xFFu);

        int local = 0;
        int sec = slot_section(s_counts, slot, &local);
        int rank = is_playing ? id >> 8 : 0;
        int suit = is_playing ? id & 0xFF : 0;
        bool visible_rs = is_playing && !(flags & PUBLIC_CARD_FACEDOWN) && enh != ENHANCEMENT_STONE && rank >= 2 && rank <= 14;

        float g = d_pooled[(int64_t)b * TOTAL + OFF_POOLED + sec * TOKEN_DIM + d] / (float)s_counts[sec];
        if (sec == ZONE_HAND) g += d_pooled[(int64_t)b * TOTAL + OFF_HAND_SUM + d] / 8.0f;
        int max_section = sec == ZONE_HAND ? 0 : sec == ZONE_JOKER ? 1 : sec == ZONE_CONSUMABLE ? 2
                          : sec == ZONE_SHOP_MAIN ? 3 : -1;
        if (max_section >= 0 && pool_argmax[(int64_t)b * MAX_POOL_FEATURES + max_section * TOKEN_DIM + d] == slot)
            g += d_pooled[(int64_t)b * TOTAL + OFF_MAX_POOL + max_section * TOKEN_DIM + d];
        if (sec == ZONE_HAND && visible_rs)
            g += d_pooled[(int64_t)b * TOTAL + OFF_RANK_MEMORY + (rank - 2) * TOKEN_DIM + d] / 4.0f;
        int us = unpooled_slot(sec, local);
        if (us >= 0) g += d_pooled[(int64_t)b * TOTAL + OFF_SLOTS + us * TOKEN_DIM + d];
        if (key_grad) g += key_grad[((int64_t)b * KEY_CAP + slot) * KEY_DIM + d];
        uint32_t rmask = (uint32_t)relu_mask[(int64_t)b * KEY_CAP + slot];
        if (((rmask >> d) & 1u) == 0 || g == 0.0f) continue;

        ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ZONE_ROW + zone) * TOKEN_DIM + d], g);
        if (is_playing) {
            if (visible_rs) {
                float r_emb = act2f(token_embed[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d]);
                float s_emb = act2f(token_embed[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d]);
                ba_fxp_atomic_add(&token_embed_acc[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d], g * (1.0f + s_emb));
                ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d], g * (1.0f + r_emb));
            }
        } else {
            ba_fxp_atomic_add(&token_embed_acc[(TOKEN_CENTER_ROW + id) * TOKEN_DIM + d], g);
        }
        int kind = entity_kind(is_playing, id, d_CONSUMABLE_SIGNATURES);
        if (sec == ZONE_HAND) {
            ba_fxp_atomic_add(&token_embed_acc[(TOKEN_HAND_POS_ROW + local) * TOKEN_DIM + d], g);
            if (visible_rs) {
                int rank_count = min((int)s_hand_counts[rank - 2], 5);
                int suit_count = min((int)s_hand_counts[13 + suit], 5);
                int run_length = (int)s_hand_counts[17 + rank - 2];
                ba_fxp_atomic_add(&token_embed_acc[(TOKEN_RANK_COUNT_ROW + rank_count) * TOKEN_DIM + d], g);
                ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SUIT_COUNT_ROW + suit_count) * TOKEN_DIM + d], g);
                ba_fxp_atomic_add(&token_embed_acc[(TOKEN_RUN_LENGTH_ROW + run_length) * TOKEN_DIM + d], g);
                uint16_t sm = ((uint16_t)s_hand_counts[30] | ((uint16_t)s_hand_counts[31] << 8)) & 0xFFE0u;
                for (int R = 5; R <= 14; ++R)
                    if ((sm & (1u << R)) && ((rank >= R - 4 && rank <= R) || (rank == 14 && R == 5)))
                        ba_fxp_atomic_add(&token_embed_acc[(TOKEN_STRAIGHT_ANCHOR_ROW + (R - 5)) * TOKEN_DIM + d], g);
            }
        } else if (sec == ZONE_JOKER) {
            ba_fxp_atomic_add(&token_embed_acc[(TOKEN_JOKER_POS_ROW + local) * TOKEN_DIM + d], g);
        } else if (sec == ZONE_CONSUMABLE) {
            ba_fxp_atomic_add(&token_embed_acc[(TOKEN_CONSUMABLE_POS_ROW + local) * TOKEN_DIM + d], g);
        }
        if (!is_playing && id >= 0 && id < CENTER_COUNT) {
            if (kind == 2) {
                const ConsumableSignature* csig = &d_CONSUMABLE_SIGNATURES[id];
                ba_fxp_atomic_add(&token_embed_acc[(TOKEN_CONSUMABLE_CLASS_ROW + consumable_class((uint16_t)id)) * TOKEN_DIM + d], g);
                if (csig->kind < 20) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_CONS_KIND_ROW + csig->kind) * TOKEN_DIM + d], g);
                if (csig->target_effect == TARGET_SUIT && csig->target_value < 4)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SUIT_ROW + csig->target_value) * TOKEN_DIM + d], g);
                else if (csig->target_effect == TARGET_ENHANCEMENT && csig->target_value > 0 && csig->target_value < 9)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ENH_ROW + csig->target_value) * TOKEN_DIM + d], g);
                else if (csig->target_effect == TARGET_SEAL && csig->target_value > 0 && csig->target_value < 5)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SEAL_ROW + csig->target_value) * TOKEN_DIM + d], g);
                else if (csig->kind == CONS_PLANET && csig->planet_hand < HAND_COUNT)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_HAND_TYPE_ROW + csig->planet_hand) * TOKEN_DIM + d], g);
            } else if (kind == 1) {
                const JokerSignature* jsig = &d_JOKER_SIGNATURES[id];
                if (jsig->trigger < 7) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_JOKER_TRIG_ROW + jsig->trigger) * TOKEN_DIM + d], g);
                if (jsig->condition < 11) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_JOKER_COND_ROW + jsig->condition) * TOKEN_DIM + d], g);
                if (jsig->scale < 18) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_JOKER_SCALE_ROW + jsig->scale) * TOKEN_DIM + d], g);
                if (jsig->rule < 6) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_JOKER_RULE_ROW + jsig->rule) * TOKEN_DIM + d], g);
                if (jsig->condition == SIG_COND_SUIT && jsig->cond_value < 4)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SUIT_ROW + jsig->cond_value) * TOKEN_DIM + d], g);
                else if (jsig->condition == SIG_COND_RANK && jsig->cond_value >= 2 && jsig->cond_value <= 14)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_RANK_ROW + jsig->cond_value) * TOKEN_DIM + d], g);
                else if (jsig->condition == SIG_COND_RANK_SET && (jsig->rank_mask & 0x1FFFu)) {
                    uint32_t rm = jsig->rank_mask & 0x1FFFu;
                    float gr = g / (float)popcnt64(rm);
                    while (rm) {
                        int r = ctz32(rm);
                        rm &= rm - 1;
                        ba_fxp_atomic_add(&token_embed_acc[(TOKEN_RANK_ROW + r + 2) * TOKEN_DIM + d], gr);
                    }
                } else if (jsig->condition == SIG_COND_HAND_TYPE && jsig->cond_value < HAND_COUNT)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_HAND_TYPE_ROW + jsig->cond_value) * TOKEN_DIM + d], g);
                else if (jsig->condition == SIG_COND_ENHANCEMENT && jsig->cond_value > 0 && jsig->cond_value < 9)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ENH_ROW + jsig->cond_value) * TOKEN_DIM + d], g);
                if (id == CENTER_J_TODO_LIST && state0 >= 0 && state0 < HAND_COUNT)
                    ba_fxp_atomic_add(&token_embed_acc[(TOKEN_HAND_TYPE_ROW + state0) * TOKEN_DIM + d], g);
            }
        }
        if (enh > 0 && enh < 9) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + d], g);
        if (ed > 0 && ed < 5) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ED_ROW + ed) * TOKEN_DIM + d], g);
        if (seal > 0 && seal < 5) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + d], g);
#pragma unroll
        for (int f = 0; f < CARD_FLAG_ROWS; ++f)
            if ((flags >> f) & 1) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d], g);
        part_b += g;
        if (kind == 0) {
#pragma unroll
            for (int k = 0; k < RAW_DIM; ++k)
                if (raw[warp][k] != 0.0f) part_w[k] += g * raw[warp][k];
        } else {
            int tw_row = (kind * TOKEN_DIM + d) * RAW_DIM;
#pragma unroll
            for (int k = 0; k < RAW_DIM; ++k)
                if (raw[warp][k] != 0.0f) ba_fxp_atomic_add(&token_w_acc[tw_row + k], g * raw[warp][k]);
        }
    }

    int special_count = read_u16(obs, in, offsetof(Observation, counts) + offsetof(ObservationCounts, special_count));
    for (int special = warp; special < special_count; special += TOKEN_WARPS) {
        int rank = 0, suit = 0, enh = 0, ed = 0, seal = 0, flags = 0, location = 0;
        if (lane == 0) {
            int offset = offsetof(Observation, specials) + special * (int)sizeof(DeckCardView);
            int attr = read_u16(obs, in, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, attributes));
            rank = attr & 15;
            suit = (attr >> 4) & 3;
            enh = (attr >> 6) & 15;
            ed = (attr >> 10) & 7;
            seal = (attr >> 13) & 7;
            flags = read_byte(obs, in, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, flags));
            int perma = (int16_t)read_u16(obs, in, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, perma_bonus));
            location = read_byte(obs, in, offset + offsetof(DeckCardView, location));
            assert(location < 2);
            for (int k = 0; k < RAW_DIM; ++k) raw[warp][k] = 0.0f;
            raw[warp][0] = (float)rank / 14.0f;
            raw[warp][1] = (float)suit / 3.0f;
            raw[warp][2] = (float)enh / 8.0f;
            raw[warp][3] = (float)ed / 4.0f;
            raw[warp][4] = (float)seal / 4.0f;
            raw[warp][5] = (float)flags / 127.0f;
            raw[warp][7] = 1.0f;
            raw[warp][24] = (float)perma / (fabsf((float)perma) + 10.0f);
            raw[warp][25] = (float)perma / 100.0f;
        }
        rank = SHFL_IDX(rank, 0);
        suit = SHFL_IDX(suit, 0);
        enh = SHFL_IDX(enh, 0);
        ed = SHFL_IDX(ed, 0);
        seal = SHFL_IDX(seal, 0);
        flags = SHFL_IDX(flags, 0);
        location = SHFL_IDX(location, 0);
        float rv = act2f(token_embed[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d]);
        float sv = act2f(token_embed[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d]);
        float z = act2f(token_b[d]) + act2f(token_embed[(TOKEN_ZONE_ROW + SPECIAL_ZONE) * TOKEN_DIM + d]) +
                  act2f(token_embed[(TOKEN_LOCATION_ROW + location) * TOKEN_DIM + d]) + rv + sv + rv * sv;
        if (enh > 0 && enh < 9) z += act2f(token_embed[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + d]);
        if (ed > 0 && ed < 5) z += act2f(token_embed[(TOKEN_ED_ROW + ed) * TOKEN_DIM + d]);
        if (seal > 0 && seal < 5) z += act2f(token_embed[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + d]);
#pragma unroll
        for (int f = 0; f < CARD_FLAG_ROWS; ++f)
            if ((flags >> f) & 1) z += act2f(token_embed[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d]);
#pragma unroll
        for (int k = 0; k < RAW_DIM; ++k) z += act2f(token_w[d * RAW_DIM + k]) * raw[warp][k];
        float g = d_pooled[(int64_t)b * TOTAL + OFF_SPECIAL + d] / 16.0f;
        if (z <= 0.0f || g == 0.0f) continue;
        ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ZONE_ROW + SPECIAL_ZONE) * TOKEN_DIM + d], g);
        ba_fxp_atomic_add(&token_embed_acc[(TOKEN_LOCATION_ROW + location) * TOKEN_DIM + d], g);
        ba_fxp_atomic_add(&token_embed_acc[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d], g * (1.0f + sv));
        ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d], g * (1.0f + rv));
        if (enh > 0 && enh < 9) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + d], g);
        if (ed > 0 && ed < 5) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_ED_ROW + ed) * TOKEN_DIM + d], g);
        if (seal > 0 && seal < 5) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + d], g);
#pragma unroll
        for (int f = 0; f < CARD_FLAG_ROWS; ++f)
            if ((flags >> f) & 1) ba_fxp_atomic_add(&token_embed_acc[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d], g);
        part_b += g;
#pragma unroll
        for (int k = 0; k < RAW_DIM; ++k)
            if (raw[warp][k] != 0.0f) part_w[k] += g * raw[warp][k];
    }

    for (int w = 0; w < TOKEN_WARPS; ++w) {
        if (warp == w) {
            s_token_b[d] += part_b;
            for (int k = 0; k < RAW_DIM; ++k) s_token_w[d][k] += part_w[k];
        }
        __syncthreads();
    }
    if (threadIdx.x < TOKEN_DIM && s_token_b[threadIdx.x] != 0.0f)
        ba_fxp_atomic_add(&token_b_acc[threadIdx.x], s_token_b[threadIdx.x]);
    for (int i = threadIdx.x; i < TOKEN_DIM * RAW_DIM; i += blockDim.x) {
        float gw = s_token_w[i / RAW_DIM][i % RAW_DIM];
        if (gw != 0.0f) ba_fxp_atomic_add(&token_w_acc[i], gw);
    }
}

// ------------------------------------------------------------------ encoder host reference (for ad::gradcheck)
static void balatro_enc_host_fwd(const std::vector<const double*>& in, const std::vector<double*>& out, int B) {
    const double* obs_d = in[0];
    const double* tw = in[1];
    const double* tb = in[2];
    const double* te = in[3];
    const double* se = in[4];
    double* pooled = out[0];
    double* keys = out[1];
    double* counts_out = out[2];
    double* relu_mask = out[3];
    double* pool_argmax = out[4];

    const int obs_size = (int)sizeof(Observation);
    std::vector<unsigned char> obs_b((size_t)B * obs_size);
    for (size_t i = 0; i < obs_b.size(); ++i) obs_b[i] = (unsigned char)lrint(obs_d[i]);
    const unsigned char* obs = obs_b.data();

    for (int b = 0; b < B; ++b) {
        int64_t off = (int64_t)b * obs_size;
        double* pr = pooled + (int64_t)b * TOTAL;
        int base = offsetof(Observation, globals);
        int deck = read_byte(obs, off, base + offsetof(ObservationGlobals, deck_id));
        int blind = read_u16(obs, off, base + offsetof(ObservationGlobals, blind_id));
        int boss = read_u16(obs, off, base + offsetof(ObservationGlobals, next_boss_id));
        int voucher = read_u16(obs, off, base + offsetof(ObservationGlobals, next_voucher_id));
        int tarot = read_u16(obs, off, base + offsetof(ObservationGlobals, last_tarot_planet));
        int pending = read_u16(obs, off, base + offsetof(ObservationGlobals, pending_free_pack_id));

        int deck_base = offsetof(Observation, plain_deck);
        for (int i = 0; i < 52; ++i) {
            int so = deck_base + i * (int)sizeof(PlainDeckView);
            pr[OFF_DECK + i * 4 + 0] = (float)read_u16(obs, off, so + offsetof(PlainDeckView, unseen)) / 4.0f;
            pr[OFF_DECK + i * 4 + 1] = (float)read_u16(obs, off, so + offsetof(PlainDeckView, discard)) / 4.0f;
            pr[OFF_DECK + i * 4 + 2] = (float)read_u16(obs, off, so + offsetof(PlainDeckView, played_unseen)) / 4.0f;
            pr[OFF_DECK + i * 4 + 3] = (float)read_u16(obs, off, so + offsetof(PlainDeckView, played_discard)) / 4.0f;
        }
        for (int rec = 0; rec < HAND_COUNT; ++rec) {
            int r = offsetof(Observation, poker_hands) + rec * (int)sizeof(PokerHandStat);
            pr[OFF_POKER + rec * 6 + 0] = (float)read_byte(obs, off, r + offsetof(PokerHandStat, visible));
            pr[OFF_POKER + rec * 6 + 1] = (float)read_byte(obs, off, r + offsetof(PokerHandStat, level)) / 8.0f;
            pr[OFF_POKER + rec * 6 + 2] = read_f32(obs, off, r + offsetof(PokerHandStat, chips_log2)) / 16.0f;
            pr[OFF_POKER + rec * 6 + 3] = read_f32(obs, off, r + offsetof(PokerHandStat, mult_log2)) / 16.0f;
            pr[OFF_POKER + rec * 6 + 4] = (float)read_u16(obs, off, r + offsetof(PokerHandStat, total_plays)) / 32.0f;
            pr[OFF_POKER + rec * 6 + 5] = (float)read_byte(obs, off, r + offsetof(PokerHandStat, round_plays)) / 8.0f;
        }
        for (int bit = 0; bit < 64; ++bit) {
            int byte = read_byte(obs, off, base + offsetof(ObservationGlobals, redeemed_vouchers_mask) + (bit >> 3));
            pr[OFF_VOUCHER + bit] = (double)((byte >> (bit & 7)) & 1);
        }
        for (int i = 0; i < COUNT_FEATURES; ++i) {
            int raw = i < 7 ? read_byte(obs, off, kCountOffsets[i]) : read_u16(obs, off, kCountOffsets[i]);
            pr[OFF_COUNTS + i] = (double)((float)raw * kCountScales[i]);
        }
        for (int l = 0; l < 48; ++l) {
            float v = (l < 24) ? ((blind < 31) ? blind_sig_value(&h_BLIND_SIGNATURES[blind], l) : 0.0f)
                               : ((boss < 31) ? blind_sig_value(&h_BLIND_SIGNATURES[boss], l - 24) : 0.0f);
            pr[OFF_BLIND_SIG + l] = v;
        }
        for (int local = 0; local < GLOBALS_FEATURES; ++local) {
            double val = 0.0;
            if (local < 48) {
                int d = local & 7, row = local >> 3;
                if (row == 0) val = se[(STATE_DECK_ROW + (deck < DECK_EMBED_ROWS ? deck : 0)) * 8 + d];
                else if (row == 1) val = se[(STATE_BLIND_ROW + (blind < BLIND_COUNT ? blind : 0)) * 8 + d];
                else if (row == 2) val = se[(STATE_BLIND_ROW + (boss < BLIND_COUNT ? boss : 0)) * 8 + d];
                else if (row == 3) {
                    int vi = (voucher >= CENTER_V_ANTIMATTER && voucher <= CENTER_V_WASTEFUL)
                                 ? (voucher - CENTER_V_ANTIMATTER + 1) : 0;
                    val = se[(STATE_VOUCHER_ROW + vi) * 8 + d];
                } else if (row == 4) val = se[(STATE_TAROT_ROW + (tarot < CENTER_COUNT ? tarot : 0)) * 8 + d];
                else val = se[(STATE_TAROT_ROW + (pending < CENTER_COUNT ? pending : 0)) * 8 + d];
            } else if (local < OFF_MOST_PLAYED) {
                val = (local - OFF_PHASE) == read_byte(obs, off, base + offsetof(ObservationGlobals, phase)) ? 1.0 : 0.0;
            } else if (local < OFF_LAST_HAND) {
                int h = read_byte(obs, off, base + offsetof(ObservationGlobals, most_played_hand));
                val = se[(STATE_LOCK_ROW + (h < HAND_COUNT ? h : HAND_COUNT)) * 8 + local - OFF_MOST_PLAYED];
            } else if (local < OFF_LOCK_EMBED) {
                int h = read_byte(obs, off, base + offsetof(ObservationGlobals, last_hand_type));
                val = se[(STATE_LOCK_ROW + (h < HAND_COUNT ? h : HAND_COUNT)) * 8 + local - OFF_LAST_HAND];
            } else if (local < OFF_PLAYED_HANDS) {
                int h = read_byte(obs, off, base + offsetof(ObservationGlobals, blind_only_hand));
                val = se[(STATE_LOCK_ROW + (h < HAND_COUNT ? h : HAND_COUNT)) * 8 + local - OFF_LOCK_EMBED];
            } else if (local < OFF_PLANET_USAGE) {
                int d = local - OFF_PLAYED_HANDS;
                uint32_t m = read_u16(obs, off, base + offsetof(ObservationGlobals, blind_hands_mask)) & 0x0FFFu;
                while (m) {
                    int h = ctz32(m);
                    m &= m - 1;
                    val += se[(STATE_PLAYED_HAND_ROW + h) * 8 + d];
                }
            } else if (local < OFF_SKIP_EMBED) {
                int d = local - OFF_PLANET_USAGE;
                uint32_t m = read_u16(obs, off, base + offsetof(ObservationGlobals, planet_usage_mask)) & 0x0FFFu;
                while (m) {
                    int h = ctz32(m);
                    m &= m - 1;
                    val += se[(STATE_PLANET_HAND_ROW + h) * 8 + d];
                }
            } else if (local < OFF_TAG_EMBED) {
                int d = local - OFF_SKIP_EMBED;
                int sm = read_byte(obs, off, base + offsetof(ObservationGlobals, blind_skipped_mask));
                for (int s = 0; s < 3; ++s)
                    if ((sm >> s) & 1) val += se[(STATE_SKIP_ROW + s) * 8 + d];
            } else if (local < OFF_BLIND_TAGS) {
                int at = read_byte(obs, off, base + offsetof(ObservationGlobals, active_tag));
                val = se[(STATE_TAG_ROW + (at < TAG_COUNT ? at : 0)) * 8 + local - OFF_TAG_EMBED];
            } else if (local < OFF_ANCIENT_SUIT) {
                int item = (local - OFF_BLIND_TAGS) >> 2, d = (local - OFF_BLIND_TAGS) & 3;
                int bt = read_byte(obs, off, base + offsetof(ObservationGlobals, blind_tags) + item);
                val = se[(STATE_TAG_ROW + (bt < TAG_COUNT ? bt : 0)) * 8 + d];
            } else if (local < OFF_IDOL_RANK) {
                int s = read_byte(obs, off, base + offsetof(ObservationGlobals, ancient_suit));
                val = se[(STATE_SUIT_ROW + (s < 4 ? s : 0)) * 8 + local - OFF_ANCIENT_SUIT];
            } else if (local < OFF_IDOL_SUIT) {
                int r = read_byte(obs, off, base + offsetof(ObservationGlobals, idol_rank));
                val = se[(STATE_RANK_ROW + (r < 15 ? r : 0)) * 8 + local - OFF_IDOL_RANK];
            } else if (local < OFF_MAIL_RANK) {
                int s = read_byte(obs, off, base + offsetof(ObservationGlobals, idol_suit));
                val = se[(STATE_SUIT_ROW + (s < 4 ? s : 0)) * 8 + local - OFF_IDOL_SUIT];
            } else if (local < OFF_CASTLE_SUIT) {
                int r = read_byte(obs, off, base + offsetof(ObservationGlobals, mail_rank));
                val = se[(STATE_RANK_ROW + (r < 15 ? r : 0)) * 8 + local - OFF_MAIL_RANK];
            } else if (local < OFF_ORBITAL) {
                int s = read_byte(obs, off, base + offsetof(ObservationGlobals, castle_suit));
                val = se[(STATE_SUIT_ROW + (s < 4 ? s : 0)) * 8 + local - OFF_CASTLE_SUIT];
            } else if (local < OFF_SCALARS) {
                int item = (local - OFF_ORBITAL) >> 3, d = (local - OFF_ORBITAL) & 7;
                int h = read_byte(obs, off, base + offsetof(ObservationGlobals, orbital_hands) + item);
                val = se[(STATE_LOCK_ROW + (h < HAND_COUNT ? h : HAND_COUNT)) * 8 + d];
            } else {
                val = global_scalar_value(obs, off, base, local - OFF_SCALARS);
            }
            pr[OFF_GLOBALS + local] = val;
        }

        int counts[POOL_SECTIONS];
        live_counts(obs, off, counts);
        int total = 0;
        for (int s = 0; s < POOL_SECTIONS; ++s) {
            total += counts[s];
            counts_out[b * POOL_SECTIONS + s] = counts[s];
        }
        uint8_t hc[REL_HAND_FEATURES];
        hand_features(obs, off, counts[ZONE_HAND], hc);

        double pool_sum[POOL_SECTIONS][TOKEN_DIM] = {};
        double special_sum[TOKEN_DIM] = {};
        double rank_mem[13][TOKEN_DIM] = {};
        double hfacts[32] = {};
        double pool_max[MAX_POOL_SECTIONS][TOKEN_DIM] = {};
        int argmax[MAX_POOL_SECTIONS][TOKEN_DIM];
        for (int s = 0; s < MAX_POOL_SECTIONS; ++s)
            for (int d = 0; d < TOKEN_DIM; ++d) argmax[s][d] = -1;
        for (int i = 0; i < UNPOOLED_SLOTS * TOKEN_DIM; ++i) pr[OFF_SLOTS + i] = 0.0;

        for (int slot = 0; slot < total; ++slot) {
            int local = 0, sec = slot_section(counts, slot, &local);
            TokenInfo info = token_info(obs, off, counts, slot);
            float raw[RAW_DIM];
            token_features(obs, off, counts, info, raw);
            int rank = info.playing ? info.id >> 8 : 0, suit = info.playing ? info.id & 0xFF : 0;
            bool visible_rs = info.playing && !(info.flags & PUBLIC_CARD_FACEDOWN) &&
                              info.enhancement != ENHANCEMENT_STONE && rank >= 2 && rank <= 14;
            int kind = entity_kind(info.playing, info.id, CONSUMABLE_SIGNATURES);
            int us = unpooled_slot(sec, local);
            uint32_t rmask = 0;
            for (int d = 0; d < TOKEN_DIM; ++d) {
                double z = tb[d] + te[(TOKEN_ZONE_ROW + sec) * TOKEN_DIM + d];
                if (info.playing) {
                    if (visible_rs) {
                        double re = te[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d];
                        double se = te[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d];
                        z += re + se + re * se;
                    }
                } else {
                    z += te[(TOKEN_CENTER_ROW + info.id) * TOKEN_DIM + d];
                }
                if (sec == ZONE_HAND) {
                    z += te[(TOKEN_HAND_POS_ROW + local) * TOKEN_DIM + d];
                    if (visible_rs) {
                        int rc = std::min((int)hc[rank - 2], 5), sc = std::min((int)hc[13 + suit], 5);
                        int rl = hc[17 + rank - 2];
                        uint16_t sm = ((uint16_t)hc[30] | ((uint16_t)hc[31] << 8)) & 0xFFE0u;
                        z += te[(TOKEN_RANK_COUNT_ROW + rc) * TOKEN_DIM + d];
                        z += te[(TOKEN_SUIT_COUNT_ROW + sc) * TOKEN_DIM + d];
                        z += te[(TOKEN_RUN_LENGTH_ROW + rl) * TOKEN_DIM + d];
                        for (int R = 5; R <= 14; ++R)
                            if ((sm & (1u << R)) && ((rank >= R - 4 && rank <= R) || (rank == 14 && R == 5)))
                                z += te[(TOKEN_STRAIGHT_ANCHOR_ROW + (R - 5)) * TOKEN_DIM + d];
                    }
                } else if (sec == ZONE_JOKER) {
                    z += te[(TOKEN_JOKER_POS_ROW + local) * TOKEN_DIM + d];
                } else if (sec == ZONE_CONSUMABLE) {
                    z += te[(TOKEN_CONSUMABLE_POS_ROW + local) * TOKEN_DIM + d];
                }
                if (!info.playing && info.id >= 0 && info.id < CENTER_COUNT) {
                    if (kind == 2) {
                        const ConsumableSignature* csig = &CONSUMABLE_SIGNATURES[info.id];
                        z += te[(TOKEN_CONSUMABLE_CLASS_ROW + consumable_class((uint16_t)info.id)) * TOKEN_DIM + d];
                        if (csig->kind < 20) z += te[(TOKEN_CONS_KIND_ROW + csig->kind) * TOKEN_DIM + d];
                        if (csig->target_effect == TARGET_SUIT && csig->target_value < 4)
                            z += te[(TOKEN_SUIT_ROW + csig->target_value) * TOKEN_DIM + d];
                        else if (csig->target_effect == TARGET_ENHANCEMENT && csig->target_value > 0 && csig->target_value < 9)
                            z += te[(TOKEN_ENH_ROW + csig->target_value) * TOKEN_DIM + d];
                        else if (csig->target_effect == TARGET_SEAL && csig->target_value > 0 && csig->target_value < 5)
                            z += te[(TOKEN_SEAL_ROW + csig->target_value) * TOKEN_DIM + d];
                        else if (csig->kind == CONS_PLANET && csig->planet_hand < HAND_COUNT)
                            z += te[(TOKEN_HAND_TYPE_ROW + csig->planet_hand) * TOKEN_DIM + d];
                    } else if (kind == 1) {
                        const JokerSignature* jsig = &JOKER_SIGNATURES[info.id];
                        if (jsig->trigger < 7) z += te[(TOKEN_JOKER_TRIG_ROW + jsig->trigger) * TOKEN_DIM + d];
                        if (jsig->condition < 11) z += te[(TOKEN_JOKER_COND_ROW + jsig->condition) * TOKEN_DIM + d];
                        if (jsig->scale < 18) z += te[(TOKEN_JOKER_SCALE_ROW + jsig->scale) * TOKEN_DIM + d];
                        if (jsig->rule < 6) z += te[(TOKEN_JOKER_RULE_ROW + jsig->rule) * TOKEN_DIM + d];
                        if (jsig->condition == SIG_COND_SUIT && jsig->cond_value < 4)
                            z += te[(TOKEN_SUIT_ROW + jsig->cond_value) * TOKEN_DIM + d];
                        else if (jsig->condition == SIG_COND_RANK && jsig->cond_value >= 2 && jsig->cond_value <= 14)
                            z += te[(TOKEN_RANK_ROW + jsig->cond_value) * TOKEN_DIM + d];
                        else if (jsig->condition == SIG_COND_RANK_SET && (jsig->rank_mask & 0x1FFFu)) {
                            uint32_t rm = jsig->rank_mask & 0x1FFFu;
                            double inv_rm = 1.0 / (double)popcnt64(rm);
                            while (rm) {
                                int r = ctz32(rm);
                                rm &= rm - 1;
                                z += inv_rm * te[(TOKEN_RANK_ROW + r + 2) * TOKEN_DIM + d];
                            }
                        } else if (jsig->condition == SIG_COND_HAND_TYPE && jsig->cond_value < HAND_COUNT)
                            z += te[(TOKEN_HAND_TYPE_ROW + jsig->cond_value) * TOKEN_DIM + d];
                        else if (jsig->condition == SIG_COND_ENHANCEMENT && jsig->cond_value > 0 && jsig->cond_value < 9)
                            z += te[(TOKEN_ENH_ROW + jsig->cond_value) * TOKEN_DIM + d];
                        if (info.id == CENTER_J_TODO_LIST && info.state[0] >= 0 && info.state[0] < HAND_COUNT)
                            z += te[(TOKEN_HAND_TYPE_ROW + info.state[0]) * TOKEN_DIM + d];
                    }
                }
                if (info.enhancement > 0 && info.enhancement < 9) z += te[(TOKEN_ENH_ROW + info.enhancement) * TOKEN_DIM + d];
                if (info.edition > 0 && info.edition < 5) z += te[(TOKEN_ED_ROW + info.edition) * TOKEN_DIM + d];
                if (info.seal > 0 && info.seal < 5) z += te[(TOKEN_SEAL_ROW + info.seal) * TOKEN_DIM + d];
                for (int f = 0; f < CARD_FLAG_ROWS; ++f)
                    if ((info.flags >> f) & 1) z += te[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d];
                for (int k = 0; k < RAW_DIM; ++k) z += tw[(kind * TOKEN_DIM + d) * RAW_DIM + k] * (double)raw[k];
                double tv = z > 0.0 ? z : 0.0;
                if (tv > 0.0) rmask |= (1u << d);
                double fact = hand_fact_value(sec, info.playing, info.flags, info.enhancement, rank, suit, hc, d);
                keys[((int64_t)b * KEY_CAP + slot) * KEY_DIM + d] = tv;
                keys[((int64_t)b * KEY_CAP + slot) * KEY_DIM + 32 + d] = fact;
                if (us >= 0) pr[OFF_SLOTS + us * TOKEN_DIM + d] = tv;
                hfacts[d] += fact;
                pool_sum[sec][d] += tv;
                if (sec == ZONE_HAND && visible_rs) rank_mem[rank - 2][d] += tv;
                int ms = sec == ZONE_HAND ? 0 : sec == ZONE_JOKER ? 1 : sec == ZONE_CONSUMABLE ? 2
                         : sec == ZONE_SHOP_MAIN ? 3 : -1;
                if (ms >= 0 && tv > pool_max[ms][d]) {
                    pool_max[ms][d] = tv;
                    argmax[ms][d] = slot;
                }
            }
            relu_mask[(int64_t)b * KEY_CAP + slot] = (double)rmask;
        }

        int special_count = read_u16(obs, off, offsetof(Observation, counts) + offsetof(ObservationCounts, special_count));
        for (int sp = 0; sp < special_count; ++sp) {
            int offset = offsetof(Observation, specials) + sp * (int)sizeof(DeckCardView);
            int attr = read_u16(obs, off, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, attributes));
            int rank = attr & 15, suit = (attr >> 4) & 3, enh = (attr >> 6) & 15, ed = (attr >> 10) & 7, seal = (attr >> 13) & 7;
            int flags = read_byte(obs, off, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, flags));
            int perma = (int16_t)read_u16(obs, off, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, perma_bonus));
            int loc = read_byte(obs, off, offset + offsetof(DeckCardView, location));
            float raw[RAW_DIM] = {};
            raw[0] = (float)rank / 14.0f;
            raw[1] = (float)suit / 3.0f;
            raw[2] = (float)enh / 8.0f;
            raw[3] = (float)ed / 4.0f;
            raw[4] = (float)seal / 4.0f;
            raw[5] = (float)flags / 127.0f;
            raw[7] = 1.0f;
            raw[24] = (float)perma / (fabsf((float)perma) + 10.0f);
            raw[25] = (float)perma / 100.0f;
            for (int d = 0; d < TOKEN_DIM; ++d) {
                double rv = te[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d];
                double sv = te[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d];
                double z = tb[d] + te[(TOKEN_ZONE_ROW + SPECIAL_ZONE) * TOKEN_DIM + d] +
                           te[(TOKEN_LOCATION_ROW + loc) * TOKEN_DIM + d] + rv + sv + rv * sv;
                if (enh > 0 && enh < 9) z += te[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + d];
                if (ed > 0 && ed < 5) z += te[(TOKEN_ED_ROW + ed) * TOKEN_DIM + d];
                if (seal > 0 && seal < 5) z += te[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + d];
                for (int f = 0; f < CARD_FLAG_ROWS; ++f)
                    if ((flags >> f) & 1) z += te[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d];
                for (int k = 0; k < RAW_DIM; ++k) z += tw[d * RAW_DIM + k] * (double)raw[k];
                if (z > 0.0) special_sum[d] += z;
            }
        }

        for (int s = 0; s < MAX_POOL_SECTIONS; ++s)
            for (int d = 0; d < TOKEN_DIM; ++d) {
                pr[OFF_MAX_POOL + s * TOKEN_DIM + d] = pool_max[s][d];
                pool_argmax[(int64_t)b * MAX_POOL_FEATURES + s * TOKEN_DIM + d] = argmax[s][d];
            }
        for (int r = 0; r < 13; ++r)
            for (int d = 0; d < TOKEN_DIM; ++d) pr[OFF_RANK_MEMORY + r * TOKEN_DIM + d] = rank_mem[r][d] / 4.0;
        for (int d = 0; d < 32; ++d) pr[OFF_HAND_FACTS + d] = hfacts[d] / 8.0;
        for (int s = 0; s < POOL_SECTIONS; ++s)
            for (int d = 0; d < TOKEN_DIM; ++d)
                pr[OFF_POOLED + s * TOKEN_DIM + d] = counts[s] > 0 ? pool_sum[s][d] / (double)counts[s] : 0.0;
        for (int d = 0; d < TOKEN_DIM; ++d) {
            pr[OFF_SPECIAL + d] = special_sum[d] / 16.0;
            pr[OFF_HAND_SUM + d] = pool_sum[ZONE_HAND][d] / 8.0;
        }
    }
}

static void balatro_enc_host_bwd(const std::vector<const double*>& in, const std::vector<double*>& out, int B) {
    const double* obs_d = in[0];
    const double* tw = in[1];
    const double* tb = in[2];
    const double* te = in[3];
    const double* counts_d = in[5];
    const double* rmask_d = in[6];
    const double* argmax_d = in[7];
    const double* dp = in[8];
    const double* dk = in.size() >= 10 ? in[9] : nullptr;
    double* d_tw = out[0];
    double* d_tb = out[1];
    double* d_te = out[2];
    double* d_se = out[3];

    const int obs_size = (int)sizeof(Observation);
    std::vector<unsigned char> obs_b((size_t)B * obs_size);
    for (size_t i = 0; i < obs_b.size(); ++i) obs_b[i] = (unsigned char)lrint(obs_d[i]);
    const unsigned char* obs = obs_b.data();

    for (int b = 0; b < B; ++b) {
        int64_t off = (int64_t)b * obs_size;
        const double* dpr = dp + (int64_t)b * TOTAL;
        int base = offsetof(Observation, globals);

        int deck = read_byte(obs, off, base + offsetof(ObservationGlobals, deck_id));
        int blind = read_u16(obs, off, base + offsetof(ObservationGlobals, blind_id));
        int boss = read_u16(obs, off, base + offsetof(ObservationGlobals, next_boss_id));
        int voucher = read_u16(obs, off, base + offsetof(ObservationGlobals, next_voucher_id));
        int vi = (voucher >= CENTER_V_ANTIMATTER && voucher <= CENTER_V_WASTEFUL) ? (voucher - CENTER_V_ANTIMATTER + 1) : 0;
        int tarot = read_u16(obs, off, base + offsetof(ObservationGlobals, last_tarot_planet));
        int pending = read_u16(obs, off, base + offsetof(ObservationGlobals, pending_free_pack_id));
        int most = read_byte(obs, off, base + offsetof(ObservationGlobals, most_played_hand));
        int last = read_byte(obs, off, base + offsetof(ObservationGlobals, last_hand_type));
        int lock = read_byte(obs, off, base + offsetof(ObservationGlobals, blind_only_hand));
        uint32_t hm = read_u16(obs, off, base + offsetof(ObservationGlobals, blind_hands_mask)) & 0x0FFFu;
        uint32_t pm = read_u16(obs, off, base + offsetof(ObservationGlobals, planet_usage_mask)) & 0x0FFFu;
        int sm = read_byte(obs, off, base + offsetof(ObservationGlobals, blind_skipped_mask));
        int atag = read_byte(obs, off, base + offsetof(ObservationGlobals, active_tag));
        static constexpr int offs[5] = {
            offsetof(ObservationGlobals, ancient_suit), offsetof(ObservationGlobals, idol_rank),
            offsetof(ObservationGlobals, idol_suit),    offsetof(ObservationGlobals, mail_rank),
            offsetof(ObservationGlobals, castle_suit),
        };
        static constexpr int outs[5] = {OFF_ANCIENT_SUIT, OFF_IDOL_RANK, OFF_IDOL_SUIT, OFF_MAIL_RANK, OFF_CASTLE_SUIT};
        for (int s = 0; s < 8; ++s) {
            d_se[(STATE_DECK_ROW + (deck < DECK_EMBED_ROWS ? deck : 0)) * 8 + s] += dpr[OFF_DECK_EMBED + s];
            d_se[(STATE_BLIND_ROW + (blind < BLIND_COUNT ? blind : 0)) * 8 + s] += dpr[OFF_BLIND_EMBED + s];
            d_se[(STATE_BLIND_ROW + (boss < BLIND_COUNT ? boss : 0)) * 8 + s] += dpr[OFF_BOSS_EMBED + s];
            d_se[(STATE_VOUCHER_ROW + vi) * 8 + s] += dpr[OFF_VOUCHER_EMBED + s];
            d_se[(STATE_TAROT_ROW + (tarot < CENTER_COUNT ? tarot : 0)) * 8 + s] += dpr[OFF_TAROT_EMBED + s];
            d_se[(STATE_TAROT_ROW + (pending < CENTER_COUNT ? pending : 0)) * 8 + s] += dpr[OFF_PENDING_EMBED + s];
            d_se[(STATE_LOCK_ROW + (most < HAND_COUNT ? most : HAND_COUNT)) * 8 + s] += dpr[OFF_MOST_PLAYED + s];
            d_se[(STATE_LOCK_ROW + (last < HAND_COUNT ? last : HAND_COUNT)) * 8 + s] += dpr[OFF_LAST_HAND + s];
            d_se[(STATE_LOCK_ROW + (lock < HAND_COUNT ? lock : HAND_COUNT)) * 8 + s] += dpr[OFF_LOCK_EMBED + s];
            for (uint32_t m = hm; m; m &= m - 1)
                d_se[(STATE_PLAYED_HAND_ROW + ctz32(m)) * 8 + s] += dpr[OFF_PLAYED_HANDS + s];
            for (uint32_t m = pm; m; m &= m - 1)
                d_se[(STATE_PLANET_HAND_ROW + ctz32(m)) * 8 + s] += dpr[OFF_PLANET_USAGE + s];
            if (s < 4) {
                for (int k = 0; k < 3; ++k)
                    if ((sm >> k) & 1) d_se[(STATE_SKIP_ROW + k) * 8 + s] += dpr[OFF_SKIP_EMBED + s];
                d_se[(STATE_TAG_ROW + (atag < TAG_COUNT ? atag : 0)) * 8 + s] += dpr[OFF_TAG_EMBED + s];
                for (int bi = 0; bi < 2; ++bi) {
                    int bt = read_byte(obs, off, base + offsetof(ObservationGlobals, blind_tags) + bi);
                    d_se[(STATE_TAG_ROW + (bt < TAG_COUNT ? bt : 0)) * 8 + s] += dpr[OFF_BLIND_TAGS + bi * 4 + s];
                }
            }
            for (int t = 0; t < 5; ++t) {
                int v = read_byte(obs, off, base + offs[t]);
                bool is_s = (t == 0 || t == 2 || t == 4);
                int row = is_s ? (STATE_SUIT_ROW + (v < 4 ? v : 0)) : (STATE_RANK_ROW + (v < 15 ? v : 0));
                d_se[row * 8 + s] += dpr[outs[t] + s];
            }
            for (int item = 0; item < 3; ++item) {
                int h = read_byte(obs, off, base + offsetof(ObservationGlobals, orbital_hands) + item);
                d_se[(STATE_LOCK_ROW + (h < HAND_COUNT ? h : HAND_COUNT)) * 8 + s] += dpr[OFF_ORBITAL + item * 8 + s];
            }
        }

        int counts[POOL_SECTIONS], total = 0;
        for (int s = 0; s < POOL_SECTIONS; ++s) {
            counts[s] = (int)lrint(counts_d[b * POOL_SECTIONS + s]);
            total += counts[s];
        }
        uint8_t hc[REL_HAND_FEATURES];
        hand_features(obs, off, counts[ZONE_HAND], hc);

        for (int slot = 0; slot < total; ++slot) {
            int local = 0, sec = slot_section(counts, slot, &local);
            TokenInfo info = token_info(obs, off, counts, slot);
            float raw[RAW_DIM];
            token_features(obs, off, counts, info, raw);
            int rank = info.playing ? info.id >> 8 : 0, suit = info.playing ? info.id & 0xFF : 0;
            bool visible_rs = info.playing && !(info.flags & PUBLIC_CARD_FACEDOWN) &&
                              info.enhancement != ENHANCEMENT_STONE && rank >= 2 && rank <= 14;
            int kind = entity_kind(info.playing, info.id, CONSUMABLE_SIGNATURES);
            int us = unpooled_slot(sec, local);
            uint32_t rmask = (uint32_t)(int64_t)rmask_d[(int64_t)b * KEY_CAP + slot];
            int ms = sec == ZONE_HAND ? 0 : sec == ZONE_JOKER ? 1 : sec == ZONE_CONSUMABLE ? 2
                     : sec == ZONE_SHOP_MAIN ? 3 : -1;
            for (int d = 0; d < TOKEN_DIM; ++d) {
                double g = dpr[OFF_POOLED + sec * TOKEN_DIM + d] / (double)counts[sec];
                if (sec == ZONE_HAND) g += dpr[OFF_HAND_SUM + d] / 8.0;
                if (ms >= 0 && (int)lrint(argmax_d[(int64_t)b * MAX_POOL_FEATURES + ms * TOKEN_DIM + d]) == slot)
                    g += dpr[OFF_MAX_POOL + ms * TOKEN_DIM + d];
                if (sec == ZONE_HAND && visible_rs)
                    g += dpr[OFF_RANK_MEMORY + (rank - 2) * TOKEN_DIM + d] / 4.0;
                if (us >= 0) g += dpr[OFF_SLOTS + us * TOKEN_DIM + d];
                if (dk) g += dk[((int64_t)b * KEY_CAP + slot) * KEY_DIM + d];
                if (((rmask >> d) & 1u) == 0 || g == 0.0) continue;
                d_te[(TOKEN_ZONE_ROW + sec) * TOKEN_DIM + d] += g;
                if (info.playing) {
                    if (visible_rs) {
                        double re = te[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d];
                        double se = te[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d];
                        d_te[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d] += g * (1.0 + se);
                        d_te[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d] += g * (1.0 + re);
                    }
                } else {
                    d_te[(TOKEN_CENTER_ROW + info.id) * TOKEN_DIM + d] += g;
                }
                if (sec == ZONE_HAND) {
                    d_te[(TOKEN_HAND_POS_ROW + local) * TOKEN_DIM + d] += g;
                    if (visible_rs) {
                        int rc = std::min((int)hc[rank - 2], 5), sc = std::min((int)hc[13 + suit], 5);
                        int rl = hc[17 + rank - 2];
                        uint16_t sm = ((uint16_t)hc[30] | ((uint16_t)hc[31] << 8)) & 0xFFE0u;
                        d_te[(TOKEN_RANK_COUNT_ROW + rc) * TOKEN_DIM + d] += g;
                        d_te[(TOKEN_SUIT_COUNT_ROW + sc) * TOKEN_DIM + d] += g;
                        d_te[(TOKEN_RUN_LENGTH_ROW + rl) * TOKEN_DIM + d] += g;
                        for (int R = 5; R <= 14; ++R)
                            if ((sm & (1u << R)) && ((rank >= R - 4 && rank <= R) || (rank == 14 && R == 5)))
                                d_te[(TOKEN_STRAIGHT_ANCHOR_ROW + (R - 5)) * TOKEN_DIM + d] += g;
                    }
                } else if (sec == ZONE_JOKER) {
                    d_te[(TOKEN_JOKER_POS_ROW + local) * TOKEN_DIM + d] += g;
                } else if (sec == ZONE_CONSUMABLE) {
                    d_te[(TOKEN_CONSUMABLE_POS_ROW + local) * TOKEN_DIM + d] += g;
                }
                if (!info.playing && info.id >= 0 && info.id < CENTER_COUNT) {
                    if (kind == 2) {
                        const ConsumableSignature* csig = &CONSUMABLE_SIGNATURES[info.id];
                        d_te[(TOKEN_CONSUMABLE_CLASS_ROW + consumable_class((uint16_t)info.id)) * TOKEN_DIM + d] += g;
                        if (csig->kind < 20) d_te[(TOKEN_CONS_KIND_ROW + csig->kind) * TOKEN_DIM + d] += g;
                        if (csig->target_effect == TARGET_SUIT && csig->target_value < 4)
                            d_te[(TOKEN_SUIT_ROW + csig->target_value) * TOKEN_DIM + d] += g;
                        else if (csig->target_effect == TARGET_ENHANCEMENT && csig->target_value > 0 && csig->target_value < 9)
                            d_te[(TOKEN_ENH_ROW + csig->target_value) * TOKEN_DIM + d] += g;
                        else if (csig->target_effect == TARGET_SEAL && csig->target_value > 0 && csig->target_value < 5)
                            d_te[(TOKEN_SEAL_ROW + csig->target_value) * TOKEN_DIM + d] += g;
                        else if (csig->kind == CONS_PLANET && csig->planet_hand < HAND_COUNT)
                            d_te[(TOKEN_HAND_TYPE_ROW + csig->planet_hand) * TOKEN_DIM + d] += g;
                    } else if (kind == 1) {
                        const JokerSignature* jsig = &JOKER_SIGNATURES[info.id];
                        if (jsig->trigger < 7) d_te[(TOKEN_JOKER_TRIG_ROW + jsig->trigger) * TOKEN_DIM + d] += g;
                        if (jsig->condition < 11) d_te[(TOKEN_JOKER_COND_ROW + jsig->condition) * TOKEN_DIM + d] += g;
                        if (jsig->scale < 18) d_te[(TOKEN_JOKER_SCALE_ROW + jsig->scale) * TOKEN_DIM + d] += g;
                        if (jsig->rule < 6) d_te[(TOKEN_JOKER_RULE_ROW + jsig->rule) * TOKEN_DIM + d] += g;
                        if (jsig->condition == SIG_COND_SUIT && jsig->cond_value < 4)
                            d_te[(TOKEN_SUIT_ROW + jsig->cond_value) * TOKEN_DIM + d] += g;
                        else if (jsig->condition == SIG_COND_RANK && jsig->cond_value >= 2 && jsig->cond_value <= 14)
                            d_te[(TOKEN_RANK_ROW + jsig->cond_value) * TOKEN_DIM + d] += g;
                        else if (jsig->condition == SIG_COND_RANK_SET && (jsig->rank_mask & 0x1FFFu)) {
                            uint32_t rm = jsig->rank_mask & 0x1FFFu;
                            double gr = g / (double)popcnt64(rm);
                            while (rm) {
                                int r = ctz32(rm);
                                rm &= rm - 1;
                                d_te[(TOKEN_RANK_ROW + r + 2) * TOKEN_DIM + d] += gr;
                            }
                        } else if (jsig->condition == SIG_COND_HAND_TYPE && jsig->cond_value < HAND_COUNT)
                            d_te[(TOKEN_HAND_TYPE_ROW + jsig->cond_value) * TOKEN_DIM + d] += g;
                        else if (jsig->condition == SIG_COND_ENHANCEMENT && jsig->cond_value > 0 && jsig->cond_value < 9)
                            d_te[(TOKEN_ENH_ROW + jsig->cond_value) * TOKEN_DIM + d] += g;
                        if (info.id == CENTER_J_TODO_LIST && info.state[0] >= 0 && info.state[0] < HAND_COUNT)
                            d_te[(TOKEN_HAND_TYPE_ROW + info.state[0]) * TOKEN_DIM + d] += g;
                    }
                }
                if (info.enhancement > 0 && info.enhancement < 9) d_te[(TOKEN_ENH_ROW + info.enhancement) * TOKEN_DIM + d] += g;
                if (info.edition > 0 && info.edition < 5) d_te[(TOKEN_ED_ROW + info.edition) * TOKEN_DIM + d] += g;
                if (info.seal > 0 && info.seal < 5) d_te[(TOKEN_SEAL_ROW + info.seal) * TOKEN_DIM + d] += g;
                for (int f = 0; f < CARD_FLAG_ROWS; ++f)
                    if ((info.flags >> f) & 1) d_te[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d] += g;
                d_tb[d] += g;
                for (int k = 0; k < RAW_DIM; ++k) d_tw[(kind * TOKEN_DIM + d) * RAW_DIM + k] += g * (double)raw[k];
            }
        }

        int special_count = read_u16(obs, off, offsetof(Observation, counts) + offsetof(ObservationCounts, special_count));
        for (int sp = 0; sp < special_count; ++sp) {
            int offset = offsetof(Observation, specials) + sp * (int)sizeof(DeckCardView);
            int attr = read_u16(obs, off, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, attributes));
            int rank = attr & 15, suit = (attr >> 4) & 3, enh = (attr >> 6) & 15, ed = (attr >> 10) & 7, seal = (attr >> 13) & 7;
            int flags = read_byte(obs, off, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, flags));
            int perma = (int16_t)read_u16(obs, off, offset + offsetof(DeckCardView, card) + offsetof(PlayingCardView, perma_bonus));
            int loc = read_byte(obs, off, offset + offsetof(DeckCardView, location));
            float raw[RAW_DIM] = {};
            raw[0] = (float)rank / 14.0f;
            raw[1] = (float)suit / 3.0f;
            raw[2] = (float)enh / 8.0f;
            raw[3] = (float)ed / 4.0f;
            raw[4] = (float)seal / 4.0f;
            raw[5] = (float)flags / 127.0f;
            raw[7] = 1.0f;
            raw[24] = (float)perma / (fabsf((float)perma) + 10.0f);
            raw[25] = (float)perma / 100.0f;
            for (int d = 0; d < TOKEN_DIM; ++d) {
                double rv = te[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d];
                double sv = te[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d];
                double z = tb[d] + te[(TOKEN_ZONE_ROW + SPECIAL_ZONE) * TOKEN_DIM + d] +
                           te[(TOKEN_LOCATION_ROW + loc) * TOKEN_DIM + d] + rv + sv + rv * sv;
                if (enh > 0 && enh < 9) z += te[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + d];
                if (ed > 0 && ed < 5) z += te[(TOKEN_ED_ROW + ed) * TOKEN_DIM + d];
                if (seal > 0 && seal < 5) z += te[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + d];
                for (int f = 0; f < CARD_FLAG_ROWS; ++f)
                    if ((flags >> f) & 1) z += te[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d];
                for (int k = 0; k < RAW_DIM; ++k) z += tw[d * RAW_DIM + k] * (double)raw[k];
                double g = dpr[OFF_SPECIAL + d] / 16.0;
                if (z <= 0.0 || g == 0.0) continue;
                d_te[(TOKEN_ZONE_ROW + SPECIAL_ZONE) * TOKEN_DIM + d] += g;
                d_te[(TOKEN_LOCATION_ROW + loc) * TOKEN_DIM + d] += g;
                d_te[(TOKEN_RANK_ROW + rank) * TOKEN_DIM + d] += g * (1.0 + sv);
                d_te[(TOKEN_SUIT_ROW + suit) * TOKEN_DIM + d] += g * (1.0 + rv);
                if (enh > 0 && enh < 9) d_te[(TOKEN_ENH_ROW + enh) * TOKEN_DIM + d] += g;
                if (ed > 0 && ed < 5) d_te[(TOKEN_ED_ROW + ed) * TOKEN_DIM + d] += g;
                if (seal > 0 && seal < 5) d_te[(TOKEN_SEAL_ROW + seal) * TOKEN_DIM + d] += g;
                for (int f = 0; f < CARD_FLAG_ROWS; ++f)
                    if ((flags >> f) & 1) d_te[(TOKEN_FLAG_ROW + f) * TOKEN_DIM + d] += g;
                d_tb[d] += g;
                for (int k = 0; k < RAW_DIM; ++k) d_tw[d * RAW_DIM + k] += g * (double)raw[k];
            }
        }
    }
}

struct BalatroEncoder : Encoder {
    ad::Param token_w, token_b, token_embed, state_embed;

    BalatroEncoder(ad::Module* p, int D) : Encoder(p, "balatro_enc") {
        assert(D == (int)sizeof(Observation));
        std::call_once(g_sig_once, [] {
            GPU_CHECK(gpuMemcpyToSymbol(d_CONSUMABLE_SIGNATURES, CONSUMABLE_SIGNATURES, sizeof(CONSUMABLE_SIGNATURES)));
            GPU_CHECK(gpuMemcpyToSymbol(d_JOKER_SIGNATURES, JOKER_SIGNATURES, sizeof(JOKER_SIGNATURES)));
        });
        token_w = param("token_w", TOKEN_KINDS * TOKEN_DIM, RAW_DIM, ad::Role::InputMatrix, ad::Init{ad::Init::Kaiming, 1.0f});
        token_b = param("token_b", 1, TOKEN_DIM, ad::Role::Vector, ad::Init{ad::Init::Normal, 0.01f});
        token_embed = param("token_embed", TOKEN_EMBED_ROWS, TOKEN_DIM, ad::Role::Vector, ad::Init{ad::Init::Normal, 0.02f});
        state_embed = param("state_embed", STATE_EMBED_ROWS, STATE_EMBED_DIM, ad::Role::Vector, ad::Init{ad::Init::Normal, 0.02f});
    }
    int out_dim() const override { return TOTAL; }
    ad::DType input_dtype() const override { return ad::DType::U8; }

    EncOut encode(ad::Tensor obs) const override {
        ad::Graph& g = obs.graph();
        int B = obs.shape()[0];
        assert(obs.shape()[1] == (int)sizeof(Observation));
        ad::Tensor tw = use(g, token_w), tb = use(g, token_b), te = use(g, token_embed), se = use(g, state_embed);
        ad::ExternOp op;
        op.name = "balatro_enc";
        op.act_mask = 0x1Eu;
        op.outputs = {{{B, TOTAL}, ad::DType::Act},
                      {{B, KEY_CAP, KEY_DIM}, ad::DType::Act},
                      {{B, POOL_SECTIONS}, ad::DType::I32},
                      {{B, KEY_CAP}, ad::DType::I32},
                      {{B, MAX_POOL_SECTIONS, TOKEN_DIM}, ad::DType::I32}};
        op.grid = B;
        op.launch = [B](const ad::LaunchCtx& ctx) {
            gpuStream_t st = (gpuStream_t)ctx.stream;
            const auto* obs_p = (const unsigned char*)ctx.in[0];
            const auto* tw_p = (const act_t*)ctx.in[1];
            const auto* tb_p = (const act_t*)ctx.in[2];
            const auto* te_p = (const act_t*)ctx.in[3];
            const auto* se_p = (const act_t*)ctx.in[4];
            auto* pooled_p = (act_t*)ctx.out[0];
            auto* keys_p = (act_t*)ctx.out[1];
            auto* counts_p = (int*)ctx.out[2];
            auto* rmask_p = (int*)ctx.out[3];
            auto* argmax_p = (int*)ctx.out[4];
            encode_globals_kernel<<<B, 256, 0, st>>>(pooled_p, se_p, obs_p, B, (int)sizeof(Observation));
            encode_tokens_kernel<64><<<B, 64, 0, st>>>(pooled_p, keys_p, counts_p, rmask_p, argmax_p, tw_p, tb_p, te_p,
                                                       obs_p, B, (int)sizeof(Observation));
        };
        op.host = [B](const std::vector<ad::HostTensor>& in, std::vector<ad::HostTensor>& out) {
            run_host_op(in, out, [B](const auto& ip, auto& op) { balatro_enc_host_fwd(ip, op, B); });
        };
        op.vjp = [B](const std::vector<ad::Tensor>& fwd_in, const std::vector<ad::Tensor>& fwd_out,
                     const std::vector<ad::Tensor>& go) -> std::vector<ad::Tensor> {
            assert(go[0].g_);
            bool has_dk = go[1].g_ != nullptr;
            std::vector<ad::Tensor> bin = {fwd_in[0], fwd_in[1], fwd_in[2], fwd_in[3], fwd_in[4],
                                           fwd_out[2], fwd_out[3], fwd_out[4], go[0]};
            if (has_dk) bin.push_back(go[1]);
            long sc_bytes = (long)ENCODER_STRIPES * ENC_ACC_TOTAL * (long)sizeof(long);
            ad::ExternOp bop;
            bop.name = "balatro_enc_bwd";
            bop.act_mask = 0x1Eu;
            bop.outputs = {{{TOKEN_KINDS * TOKEN_DIM, RAW_DIM}, ad::DType::F32},
                           {{TOKEN_DIM}, ad::DType::F32},
                           {{TOKEN_EMBED_ROWS * TOKEN_DIM}, ad::DType::F32},
                           {{STATE_EMBED_ROWS * STATE_EMBED_DIM}, ad::DType::F32}};
            bop.grid = B;
            bop.scratch_bytes = sc_bytes;
            bop.launch = [B, has_dk, sc_bytes](const ad::LaunchCtx& ctx) {
                gpuStream_t st = (gpuStream_t)ctx.stream;
                long* acc = (long*)ctx.scratch;
                GPU_CHECK(gpuMemsetAsync(acc, 0, (size_t)sc_bytes, st));
                long* tw_acc = acc;
                long* tb_acc = tw_acc + (long)ENCODER_STRIPES * ENC_TW_N;
                long* te_acc = tb_acc + (long)ENCODER_STRIPES * ENC_TB_N;
                long* se_acc = te_acc + (long)ENCODER_STRIPES * ENC_TE_N;
                const float* dk = has_dk ? (const float*)ctx.in[9] : nullptr;
                ba_token_backward_kernel<ENCODER_STRIPES, 64><<<B, 64, 0, st>>>(
                    (const float*)ctx.in[8], dk, (const int*)ctx.in[5], (const int*)ctx.in[6], (const int*)ctx.in[7],
                    tw_acc, tb_acc, te_acc, se_acc, (const act_t*)ctx.in[1], (const act_t*)ctx.in[2],
                    (const act_t*)ctx.in[3], (const unsigned char*)ctx.in[0], (int)sizeof(Observation), B);
                ba_fxp_to_f32_kernel<ENCODER_STRIPES><<<(ENC_ACC_TOTAL + 255) / 256, 256, 0, st>>>(
                    (float*)ctx.out[0], (float*)ctx.out[1], (float*)ctx.out[2], (float*)ctx.out[3], acc);
            };
            bop.host = [B](const std::vector<ad::HostTensor>& in, std::vector<ad::HostTensor>& out) {
                run_host_op(in, out, [B](const auto& ip, auto& op) { balatro_enc_host_bwd(ip, op, B); });
            };
            auto grads = ad::extern_op(bop, bin);
            return {ad::Tensor(), grads[0], grads[1], grads[2], grads[3]};
        };
        auto outs = ad::extern_op(op, {obs, tw, tb, te, se});
        return {outs[0], {{"keys", outs[1]}, {"counts", outs[2]}}};
    }
};

// ------------------------------------------------------------------ decoder shared grammar helpers
__host__ __device__ __forceinline__ int command_head(int step, int type) {
    if (step == 0) return 0;
    if (step == 1) {
        switch (type) {
        case ACTION_BUY_CARD: return 1;
        case ACTION_BUY_AND_USE: return 2;
        case ACTION_SELL_JOKER: return 3;
        case ACTION_SELL_CONSUMABLE: return 4;
        case ACTION_USE_CONSUMABLE: return 5;
        case ACTION_REDEEM_VOUCHER: return 6;
        case ACTION_OPEN_BOOSTER: return 7;
        case ACTION_PICK_PACK_CARD: return 8;
        default: return 1;
        }
    }
    if (step >= BASE_ACTION_HEADS) return step < ORDER_JOKER_OFFSET ? 9 : 10;
    int bank = type == ACTION_PLAY_HAND ? 0 : type == ACTION_DISCARD ? 1 : 2;
    return 11 + bank * 6 + step - 2;
}

struct SubstepInfo {
    bool active;
    bool is_cat;    // true -> category key in cond[key_base + o], false -> encoder key in keys[key_base + o]
    bool has_fact;  // true -> step in 3..7 (uses keys[..., 32..63])
    int options;
    int key_base;
    uint64_t legal;
};

__host__ __device__ __forceinline__ SubstepInfo substep_info(const unsigned char* mask, const int* counts,
                                                             const int* actions, int step) {
    SubstepInfo s = {};
    if (step == 0) {
        s.active = true;
        s.is_cat = true;
        s.options = ACTION_TYPE_COUNT;
        s.key_base = 0;
        uint64_t leg = 0;
        for (int o = 0; o < ACTION_TYPE_COUNT; ++o)
            if (mask[o]) leg |= (UINT64_C(1) << o);
        assert(leg != 0);
        s.legal = leg;
        return s;
    }
    if (step >= BASE_ACTION_HEADS) {
        if (!mask[POLICY_ORDER_ENABLED_OFFSET]) return s;
        int type = actions[0];
        bool is_hand = step < ORDER_JOKER_OFFSET;
        if (is_hand) {
            bool active_hand = type == ACTION_PLAY_HAND ||
                               ((type == ACTION_USE_CONSUMABLE || type == ACTION_PICK_PACK_CARD ||
                                 type == ACTION_BUY_AND_USE) &&
                                actions[2] >= 2);
            if (!active_hand) return s;
        } else {
            if (type != ACTION_PLAY_HAND && type != ACTION_DISCARD && type != ACTION_SELECT_BLIND) return s;
        }
        int pos = is_hand ? (step - BASE_ACTION_HEADS) : (step - ORDER_JOKER_OFFSET);
        int cnt = mask[is_hand ? POLICY_ORDER_HAND_COUNT_OFFSET : POLICY_ORDER_JOKER_COUNT_OFFSET];
        if (cnt <= 1 || pos >= cnt) return s;
        s.active = true;
        s.options = cnt;
        s.key_base = token_start(counts, is_hand ? ZONE_HAND : ZONE_JOKER);
        uint64_t leg = mask_below(cnt);
        int base_off = is_hand ? BASE_ACTION_HEADS : ORDER_JOKER_OFFSET;
        for (int j = 0; j < pos; ++j) leg &= ~(UINT64_C(1) << actions[base_off + j]);
        assert(leg != 0);
        s.legal = leg;
        return s;
    }
    int type = actions[0];
    assert(type >= 0 && type < ACTION_TYPE_COUNT);
    bool has_primary = (type >= ACTION_BUY_CARD && type <= ACTION_SWAP_HAND_RIGHT) || type == ACTION_BUY_AND_USE;
    int primary = has_primary ? actions[1] : 0;
    uint64_t primary_bits = has_primary ? read_u64(mask, 0, POLICY_PRIMARY_OFFSET + type * POLICY_PRIMARY_BYTES) : 0;
    int entry = policy_selection_entry(type, primary);
    int off = POLICY_SELECTION_OFFSET + entry * POLICY_SELECTION_BYTES;
    int sb = (entry >= 0 && mask[off + 1] != 0) ? off : -1;
    int count = sb >= 0 ? actions[2] : 0;
    if (step == 1) {
        if (!has_primary) return s;
        int zone = ba_primary_zone(type);
        s.active = true;
        s.options = counts[zone];
        s.key_base = token_start(counts, zone);
        s.legal = primary_bits & mask_below(s.options);
        assert(s.legal != 0);
        return s;
    }
    if (sb < 0) return s;
    int min_c = mask[sb], max_c = mask[sb + 1];
    uint64_t allowed = read_u64(mask, 0, sb + 2);
    uint64_t required = read_u64(mask, 0, sb + 10);
    if (step == 2) {
        s.active = true;
        s.is_cat = true;
        s.options = 6;
        s.key_base = ACTION_TYPE_COUNT;
        int req_n = popcnt64(required), allow_n = popcnt64(allowed);
        int lo = min_c > req_n ? min_c : req_n;
        int hi = max_c < allow_n ? max_c : allow_n;
        uint64_t leg = 0;
        if (lo > hi) leg = 1ULL;
        else
            for (int o = lo; o <= hi && o < 6; ++o) leg |= (UINT64_C(1) << o);
        assert(leg != 0);
        s.legal = leg;
        return s;
    }
    int pos = step - 3;
    if (pos >= count) return s;
    s.active = true;
    s.has_fact = true;
    s.options = counts[ZONE_HAND];
    s.key_base = token_start(counts, ZONE_HAND);
    uint64_t selected = 0;
    for (int j = 3; j < step; ++j) selected |= (UINT64_C(1) << actions[j]);
    uint64_t pending = required & ~selected;
    int left = count - pos - 1;
    uint64_t leg = allowed & ~selected & mask_below(s.options);
    if (popcnt64(pending) > left) leg &= pending;
    assert(leg != 0);
    s.legal = leg;
    return s;
}

__device__ __forceinline__ float warp_sum32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += SHFL_DOWN(x, o);
    return SHFL_IDX(x, 0);
}

__device__ __forceinline__ float warp_max32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, SHFL_DOWN(x, o));
    return SHFL_IDX(x, 0);
}

// ------------------------------------------------------------------ decoder training GPU kernels
// Stage 1 Forward: pointer scalar scores per substep + per-substep loss weights (respecting expl cut).
__global__ void __launch_bounds__(128) balatro_dec_scores_fwd_kernel(
    const float* __restrict__ state, const act_t* __restrict__ keys, const int* __restrict__ counts,
    const float* __restrict__ cond, const float* __restrict__ base_w, const int* __restrict__ actions,
    const unsigned char* __restrict__ mask, const unsigned char* __restrict__ expl, float* __restrict__ scores_out,
    float* __restrict__ step_w_out, int M) {
    constexpr int W = 4;
    __shared__ float s_vec[W][3][32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * W + warp;
    if (row >= M) return;

    float* sc_row = scores_out + (int64_t)row * ACTION_STORAGE_SIZE;
    float* sw_row = step_w_out + (int64_t)row * ACTION_STORAGE_SIZE;
    for (int i = lane; i < ACTION_STORAGE_SIZE; i += 32) {
        sc_row[i] = 0.0f;
        sw_row[i] = 0.0f;
    }
    SYNC_WARP();

    const float* st = state + (int64_t)row * DECODER_STATE;
    const act_t* kr = keys + (int64_t)row * KEY_CAP * KEY_DIM;
    const int* cr = counts + (int64_t)row * POOL_SECTIONS;
    const int* ar = actions + (int64_t)row * ACTION_STORAGE_SIZE;
    const unsigned char* mr = mask + (int64_t)row * POLICY_MASK_SIZE;
    int expl_step = (int)expl[row] - 1;

    int type = ar[0];
    int bank = type == ACTION_PLAY_HAND ? 0 : type == ACTION_DISCARD ? 1 : 2;
    bool has_primary = (type >= ACTION_BUY_CARD && type <= ACTION_SWAP_HAND_RIGHT) || type == ACTION_BUY_AND_USE;
    int choice = has_primary ? ar[1] : 0;
    int pzone = has_primary ? ba_primary_zone(type) : -1;
    bool valid_choice = has_primary && pzone >= 0 && choice >= 0 && choice < cr[pzone];
    int entry = policy_selection_entry(type, choice);
    bool has_sel = entry >= 0 && mr[POLICY_SELECTION_OFFSET + entry * POLICY_SELECTION_BYTES + 1] != 0;
    int sel_count = has_sel ? ar[2] : 0;
    bool valid_count = has_sel && sel_count >= 0 && sel_count <= 5;
    bool ordering = mr[POLICY_ORDER_ENABLED_OFFSET] != 0;
    int hand_n = ordering ? mr[POLICY_ORDER_HAND_COUNT_OFFSET] : 0;
    int joker_n = ordering ? mr[POLICY_ORDER_JOKER_COUNT_OFFSET] : 0;

    s_vec[warp][0][lane] = cond[type * 32 + lane];
    if (valid_choice) s_vec[warp][1][lane] = act2f(kr[(token_start(cr, pzone) + choice) * KEY_DIM + lane]);
    if (valid_count) s_vec[warp][2][lane] = cond[(ACTION_TYPE_COUNT + sel_count) * 32 + lane];
    SYNC_WARP();

    float a_val = 0.0f, c_val = 0.0f, cnt_val = 0.0f;
#pragma unroll
    for (int a = 0; a < 32; ++a) {
        float w = cond[ACTION_OFFSET + a * 32 + lane];
        a_val += w * s_vec[warp][0][a];
        if (valid_choice) c_val += w * s_vec[warp][1][a];
        if (valid_count) cnt_val += w * s_vec[warp][2][a];
    }

    float card_sum = 0.0f, fact_sum = 0.0f;
    int n_game = 0, n_reo = 0;
    int hand_start = token_start(cr, ZONE_HAND);

    for (int idx = 0; idx < BASE_ACTION_HEADS + hand_n + joker_n; ++idx) {
        int step = idx < BASE_ACTION_HEADS + hand_n ? idx : (ORDER_JOKER_OFFSET + idx - BASE_ACTION_HEADS - hand_n);
        if ((step == 1 && !has_primary) || (step == 2 && !has_sel) ||
            (step >= 3 && step < BASE_ACTION_HEADS && step - 3 >= sel_count))
            continue;
        SubstepInfo s = substep_info(mr, cr, ar, step);
        if (!s.active) continue;
        int n_leg = popcnt64(s.legal);
        bool scored = (step == 0) || (n_leg > 1);
        if (scored) {
            float role = cond[ROLE_OFFSET + step * 32 + lane];
            float act_val = step == 0 ? 0.0f : step == 1 ? a_val : step == 2 ? (a_val + c_val)
                            : step < BASE_ACTION_HEADS ? (a_val + c_val + cnt_val) : a_val;
            float acc_val = 0.0f;
            bool is_card_acc = (step >= 4 && step < BASE_ACTION_HEADS && step - 3 < sel_count);
            bool is_reo_acc = (step > BASE_ACTION_HEADS && step < ORDER_JOKER_OFFSET) || (step > ORDER_JOKER_OFFSET);
            if (is_card_acc || is_reo_acc) {
                s_vec[warp][0][lane] = is_card_acc ? (card_sum / (float)(step - 3))
                                                   : act2f(kr[(s.key_base + ar[step - 1]) * KEY_DIM + lane]);
                SYNC_WARP();
#pragma unroll
                for (int a = 0; a < 32; ++a) acc_val += cond[ACC_OFFSET + a * 32 + lane] * s_vec[warp][0][a];
            }
            float u = role + act_val + acc_val;
            float gate = 4.0f / (1.0f + __expf(-u)) - 1.0f;
            float q = st[command_head(step, type) * 32 + lane] * gate;
            float fq = s.has_fact
                           ? (st[COMMAND_CHANNELS + (bank * 5 + step - 3) * 32 + lane] * gate +
                              st[FMOD_OFFSET + bank * 32 + lane] * fact_sum)
                           : 0.0f;

            float k_bar = 0.0f, f_bar = 0.0f;
            for (uint64_t m = s.legal; m; m &= m - 1) {
                int o = ctz64(m);
                k_bar += s.is_cat ? cond[(s.key_base + o) * 32 + lane] : act2f(kr[(s.key_base + o) * KEY_DIM + lane]);
                if (s.has_fact) f_bar += act2f(kr[(s.key_base + o) * KEY_DIM + 32 + lane]);
            }
            float inv_n = 1.0f / (float)n_leg;
            k_bar *= inv_n;
            f_bar *= inv_n;
            int chosen = ar[step];
            assert(chosen >= 0 && chosen < s.options && ((s.legal >> chosen) & 1ULL));
            float k_ch = s.is_cat ? cond[(s.key_base + chosen) * 32 + lane] : act2f(kr[(s.key_base + chosen) * KEY_DIM + lane]);
            float f_ch = s.has_fact ? act2f(kr[(s.key_base + chosen) * KEY_DIM + 32 + lane]) : 0.0f;
            float h_d = (step >= 1 ? gate * base_w[step * 32 + lane] : 0.0f) + q * (k_ch - k_bar) + fq * (f_ch - f_bar);
            float s_val = warp_sum32(h_d) * INV_SQRT32;
            if (lane == 0) {
                sc_row[step] = s_val;
                if (expl_step < 0 || step >= expl_step) {
                    sw_row[step] = 1.0f;
                    if (step < BASE_ACTION_HEADS) n_game++;
                    else n_reo++;
                }
            }
        }
        if (step >= 3 && step < BASE_ACTION_HEADS && step - 3 < sel_count) {
            card_sum += act2f(kr[(hand_start + ar[step]) * KEY_DIM + lane]);
            fact_sum += act2f(kr[(hand_start + ar[step]) * KEY_DIM + 32 + lane]);
        }
    }
    n_game = SHFL_IDX(n_game, 0);
    n_reo = SHFL_IDX(n_reo, 0);
    assert(n_game > 0 || n_reo > 0);
    float w_total = (float)n_game + (n_reo > 0 ? REORDER_LOSS_WEIGHT : 0.0f);
    float game_w = 1.0f / w_total;
    float reo_w = n_reo > 0 ? (REORDER_LOSS_WEIGHT / (float)n_reo) / w_total : 0.0f;
    for (int i = lane; i < ACTION_STORAGE_SIZE; i += 32) {
        if (sw_row[i] > 0.0f) sw_row[i] = i < BASE_ACTION_HEADS ? game_w : reo_w;
    }
}

// Stage 1 Backward: persistent grid-stride (G = min(240, M) blocks, 1 warp/block).
__global__ void __launch_bounds__(32) balatro_dec_scores_bwd_kernel(
    const float* __restrict__ state, const act_t* __restrict__ keys, const int* __restrict__ counts,
    const float* __restrict__ cond, const float* __restrict__ base_w, const int* __restrict__ actions,
    const unsigned char* __restrict__ mask, const float* __restrict__ d_scores, float* __restrict__ d_state,
    float* __restrict__ d_keys, long* __restrict__ cond_parts, long* __restrict__ base_parts, int M) {
    __shared__ float s_vec[3][32];
    __shared__ float s_du[32];

    int lane = threadIdx.x;
    long* c_parts = cond_parts + (long)(blockIdx.x % DECODER_STRIPES) * AR_CONDITION_SIZE;
    long* b_parts = base_parts + (long)(blockIdx.x % DECODER_STRIPES) * (ACTION_STORAGE_SIZE * 32);

    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const float* st = state + (int64_t)row * DECODER_STATE;
        const act_t* kr = keys + (int64_t)row * KEY_CAP * KEY_DIM;
        const int* cr = counts + (int64_t)row * POOL_SECTIONS;
        const int* ar = actions + (int64_t)row * ACTION_STORAGE_SIZE;
        const unsigned char* mr = mask + (int64_t)row * POLICY_MASK_SIZE;
        const float* dsc = d_scores + (int64_t)row * ACTION_STORAGE_SIZE;
        float* ds = d_state + (int64_t)row * DECODER_STATE;
        float* dk = d_keys + (int64_t)row * KEY_CAP * KEY_DIM;

        int live_tokens = token_start(cr, POOL_SECTIONS);
        for (int slot = 0; slot < live_tokens; ++slot) dk[slot * KEY_DIM + lane] = 0.0f;

        bool any_g = false;
        for (int i = lane; i < ACTION_STORAGE_SIZE; i += 32)
            if (dsc[i] != 0.0f) any_g = true;
        if (!ANY_32(any_g)) {
            for (int h = 0; h < DECODER_STATE / 32; ++h) ds[h * 32 + lane] = 0.0f;
            continue;
        }

        int type = ar[0];
        int bank = type == ACTION_PLAY_HAND ? 0 : type == ACTION_DISCARD ? 1 : 2;
        bool has_primary = (type >= ACTION_BUY_CARD && type <= ACTION_SWAP_HAND_RIGHT) || type == ACTION_BUY_AND_USE;
        int choice = has_primary ? ar[1] : 0;
        int pzone = has_primary ? ba_primary_zone(type) : -1;
        bool valid_choice = has_primary && pzone >= 0 && choice >= 0 && choice < cr[pzone];
        int entry = policy_selection_entry(type, choice);
        bool has_sel = entry >= 0 && mr[POLICY_SELECTION_OFFSET + entry * POLICY_SELECTION_BYTES + 1] != 0;
        int sel_count = has_sel ? ar[2] : 0;
        bool valid_count = has_sel && sel_count >= 0 && sel_count <= 5;
        bool ordering = mr[POLICY_ORDER_ENABLED_OFFSET] != 0;
        int hand_n = ordering ? mr[POLICY_ORDER_HAND_COUNT_OFFSET] : 0;
        int joker_n = ordering ? mr[POLICY_ORDER_JOKER_COUNT_OFFSET] : 0;

        s_vec[0][lane] = cond[type * 32 + lane];
        if (valid_choice) s_vec[1][lane] = act2f(kr[(token_start(cr, pzone) + choice) * KEY_DIM + lane]);
        if (valid_count) s_vec[2][lane] = cond[(ACTION_TYPE_COUNT + sel_count) * 32 + lane];
        SYNC_WARP();
        float a_val = 0.0f, c_val = 0.0f, cnt_val = 0.0f;
#pragma unroll
        for (int a = 0; a < 32; ++a) {
            float w = cond[ACTION_OFFSET + a * 32 + lane];
            a_val += w * s_vec[0][a];
            if (valid_choice) c_val += w * s_vec[1][a];
            if (valid_count) cnt_val += w * s_vec[2][a];
        }

        float d_state_global[DECODER_HEADS] = {};
        float d_facts[5] = {};
        float d_fmod = 0.0f;
        float d_acc[32] = {};
        float d_card[4] = {};
        float d_action_type = 0.0f, d_action_choice = 0.0f, d_action_count = 0.0f;
        float card_sum = 0.0f, fact_sum = 0.0f;
        int hand_start = token_start(cr, ZONE_HAND);

        for (int idx = 0; idx < BASE_ACTION_HEADS + hand_n + joker_n; ++idx) {
            int step = idx < BASE_ACTION_HEADS + hand_n ? idx : (ORDER_JOKER_OFFSET + idx - BASE_ACTION_HEADS - hand_n);
            if ((step == 1 && !has_primary) || (step == 2 && !has_sel) ||
                (step >= 3 && step < BASE_ACTION_HEADS && step - 3 >= sel_count))
                continue;
            SubstepInfo s = substep_info(mr, cr, ar, step);
            if (!s.active) continue;
            int n_leg = popcnt64(s.legal);
            float g_s = dsc[step];
            if ((step == 0 || n_leg > 1) && g_s != 0.0f) {
                float g_h = g_s * INV_SQRT32;
                float role = cond[ROLE_OFFSET + step * 32 + lane];
                float act_val = step == 0 ? 0.0f : step == 1 ? a_val : step == 2 ? (a_val + c_val)
                                : step < BASE_ACTION_HEADS ? (a_val + c_val + cnt_val) : a_val;
                float acc_val = 0.0f;
                bool is_card_acc = (step >= 4 && step < BASE_ACTION_HEADS && step - 3 < sel_count);
                bool is_reo_acc = (step > BASE_ACTION_HEADS && step < ORDER_JOKER_OFFSET) || (step > ORDER_JOKER_OFFSET);
                if (is_card_acc || is_reo_acc) {
                    s_vec[0][lane] = is_card_acc ? (card_sum / (float)(step - 3))
                                                 : act2f(kr[(s.key_base + ar[step - 1]) * KEY_DIM + lane]);
                    SYNC_WARP();
#pragma unroll
                    for (int a = 0; a < 32; ++a) acc_val += cond[ACC_OFFSET + a * 32 + lane] * s_vec[0][a];
                }
                float u = role + act_val + acc_val;
                float gate = 4.0f / (1.0f + __expf(-u)) - 1.0f;
                int head = command_head(step, type);
                float glb = st[head * 32 + lane];
                float fglb = s.has_fact ? st[COMMAND_CHANNELS + (bank * 5 + step - 3) * 32 + lane] : 0.0f;
                float q = glb * gate;

                float k_bar = 0.0f, f_bar = 0.0f;
                for (uint64_t m = s.legal; m; m &= m - 1) {
                    int o = ctz64(m);
                    k_bar += s.is_cat ? cond[(s.key_base + o) * 32 + lane] : act2f(kr[(s.key_base + o) * KEY_DIM + lane]);
                    if (s.has_fact) f_bar += act2f(kr[(s.key_base + o) * KEY_DIM + 32 + lane]);
                }
                float inv_n = 1.0f / (float)n_leg;
                k_bar *= inv_n;
                f_bar *= inv_n;
                int chosen = ar[step];
                float k_ch = s.is_cat ? cond[(s.key_base + chosen) * 32 + lane]
                                      : act2f(kr[(s.key_base + chosen) * KEY_DIM + lane]);
                float f_ch = s.has_fact ? act2f(kr[(s.key_base + chosen) * KEY_DIM + 32 + lane]) : 0.0f;
                float bw = step >= 1 ? base_w[step * 32 + lane] : 0.0f;

                float dq = g_h * (k_ch - k_bar);
                float dfq = g_h * (f_ch - f_bar);
                float dgate = (step >= 1 ? g_h * bw : 0.0f) + dq * glb + dfq * fglb;
                float du = dgate * 0.25f * (gate + 1.0f) * (3.0f - gate);
                if (step >= 1) {
                    float dbw = g_h * gate;
                    if (dbw != 0.0f) ba_fxp_atomic_add(b_parts + step * 32 + lane, dbw);
                }
                d_state_global[head] += dq * gate;
                if (s.has_fact) {
                    d_facts[step - 3] += dfq * gate;
                    d_fmod += dfq * fact_sum;
                }
                if (du != 0.0f) ba_fxp_atomic_add(c_parts + ROLE_OFFSET + step * 32 + lane, du);

                float gk_scale = g_h * q;
                if (gk_scale != 0.0f && n_leg > 1) {
                    float g_other = -gk_scale * inv_n;
                    float g_chosen = gk_scale * (1.0f - inv_n);
                    for (uint64_t m = s.legal; m; m &= m - 1) {
                        int o = ctz64(m);
                        float g_o = (o == chosen) ? g_chosen : g_other;
                        if (s.is_cat) ba_fxp_atomic_add(c_parts + (s.key_base + o) * 32 + lane, g_o);
                        else dk[(s.key_base + o) * KEY_DIM + lane] += g_o;
                    }
                }

                if (step == 1) d_action_type += du;
                else if (step == 2) {
                    d_action_type += du;
                    if (valid_choice) d_action_choice += du;
                } else if (step >= 3 && step < BASE_ACTION_HEADS) {
                    d_action_type += du;
                    if (valid_choice) d_action_choice += du;
                    if (valid_count) d_action_count += du;
                } else if (step >= BASE_ACTION_HEADS) {
                    d_action_type += du;
                }
                if (is_card_acc || is_reo_acc) {
                    s_du[lane] = du;
                    SYNC_WARP();
#pragma unroll
                    for (int a = 0; a < 32; ++a) d_acc[a] += s_vec[0][a] * du;
                    float dc = 0.0f;
#pragma unroll
                    for (int b = 0; b < 32; ++b) dc += cond[ACC_OFFSET + lane * 32 + b] * s_du[b];
                    if (is_card_acc) {
                        int pos = step - 3;
                        float cg = dc / (float)pos;
                        for (int j = 0; j < pos; ++j) d_card[j] += cg;
                    } else {
                        dk[(s.key_base + ar[step - 1]) * KEY_DIM + lane] += dc;
                    }
                }
            }
            if (step >= 3 && step < BASE_ACTION_HEADS && step - 3 < sel_count) {
                card_sum += act2f(kr[(hand_start + ar[step]) * KEY_DIM + lane]);
                fact_sum += act2f(kr[(hand_start + ar[step]) * KEY_DIM + 32 + lane]);
            }
        }

        if (sel_count > 1) {
            int n_cards = sel_count - 1 < 4 ? sel_count - 1 : 4;
            for (int j = 0; j < n_cards; ++j) dk[(hand_start + ar[3 + j]) * KEY_DIM + lane] += d_card[j];
        }
        for (int h = 0; h < DECODER_HEADS; ++h) ds[h * 32 + lane] = d_state_global[h];
        for (int h = 0; h < 15; ++h) ds[COMMAND_CHANNELS + h * 32 + lane] = (h / 5 == bank) ? d_facts[h % 5] : 0.0f;
        for (int b_i = 0; b_i < 3; ++b_i) ds[FMOD_OFFSET + b_i * 32 + lane] = (b_i == bank) ? d_fmod : 0.0f;

        if (ANY_32(d_action_type != 0.0f)) {
            s_vec[0][lane] = cond[type * 32 + lane];
            s_du[lane] = d_action_type;
            SYNC_WARP();
            float da = 0.0f;
#pragma unroll
            for (int b = 0; b < 32; ++b) da += cond[ACTION_OFFSET + lane * 32 + b] * s_du[b];
            if (da != 0.0f) ba_fxp_atomic_add(c_parts + type * 32 + lane, da);
            if (d_action_type != 0.0f) {
#pragma unroll
                for (int a = 0; a < 32; ++a) {
                    float v = s_vec[0][a] * d_action_type;
                    if (v != 0.0f) ba_fxp_atomic_add(c_parts + ACTION_OFFSET + a * 32 + lane, v);
                }
            }
        }
        if (valid_choice && ANY_32(d_action_choice != 0.0f)) {
            int ce = token_start(cr, pzone) + choice;
            s_vec[0][lane] = act2f(kr[ce * KEY_DIM + lane]);
            s_du[lane] = d_action_choice;
            SYNC_WARP();
            float dc = 0.0f;
#pragma unroll
            for (int b = 0; b < 32; ++b) dc += cond[ACTION_OFFSET + lane * 32 + b] * s_du[b];
            dk[ce * KEY_DIM + lane] += dc;
            if (d_action_choice != 0.0f) {
#pragma unroll
                for (int a = 0; a < 32; ++a) {
                    float v = s_vec[0][a] * d_action_choice;
                    if (v != 0.0f) ba_fxp_atomic_add(c_parts + ACTION_OFFSET + a * 32 + lane, v);
                }
            }
        }
        if (valid_count && ANY_32(d_action_count != 0.0f)) {
            int cnt_off = (ACTION_TYPE_COUNT + sel_count) * 32;
            s_vec[0][lane] = cond[cnt_off + lane];
            s_du[lane] = d_action_count;
            SYNC_WARP();
            float dc = 0.0f;
#pragma unroll
            for (int b = 0; b < 32; ++b) dc += cond[ACTION_OFFSET + lane * 32 + b] * s_du[b];
            if (dc != 0.0f) ba_fxp_atomic_add(c_parts + cnt_off + lane, dc);
            if (d_action_count != 0.0f) {
#pragma unroll
                for (int a = 0; a < 32; ++a) {
                    float v = s_vec[0][a] * d_action_count;
                    if (v != 0.0f) ba_fxp_atomic_add(c_parts + ACTION_OFFSET + a * 32 + lane, v);
                }
            }
        }
#pragma unroll
        for (int a = 0; a < 32; ++a)
            if (d_acc[a] != 0.0f) ba_fxp_atomic_add(c_parts + ACC_OFFSET + a * 32 + lane, d_acc[a]);
    }
}

__global__ void balatro_dec_reduce_grads_kernel(float* __restrict__ d_cond, float* __restrict__ d_base_w,
                                                const long* __restrict__ cond_parts,
                                                const long* __restrict__ base_parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_cond = AR_CONDITION_SIZE;
    int n_base = ACTION_STORAGE_SIZE * 32;
    if (i < n_cond) {
        if (!d_cond) return;
        long sum = 0;
        for (int s = 0; s < DECODER_STRIPES; ++s) sum += cond_parts[(long)s * n_cond + i];
        d_cond[i] = (float)((double)sum * FXP_INV);
    } else if (i < n_cond + n_base) {
        if (!d_base_w) return;
        int j = i - n_cond;
        long sum = 0;
        for (int s = 0; s < DECODER_STRIPES; ++s) sum += base_parts[(long)s * n_base + j];
        d_base_w[j] = (float)((double)sum * FXP_INV);
    }
}

// Stage 2 Forward: telescopic HL-Gauss CE using detached v_logits & detached prefix scores for step >= 1.
__global__ void __launch_bounds__(128) balatro_dec_ce_fwd_kernel(
    const float* __restrict__ v_logits, const float* __restrict__ v_det, const float* __restrict__ scores,
    const float* __restrict__ s_det, const float* __restrict__ step_w, const float* __restrict__ target_p,
    const float* __restrict__ bin_vals, float* __restrict__ ce_out, float* __restrict__ q_out, int M, int K, float R) {
    constexpr int W = 4;
    __shared__ float s_bc[MAX_DEC_BINS];
    __shared__ float s_bv[MAX_DEC_BINS];
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        s_bc[k] = -R + (float)k * (2.0f * R / (float)(K - 1));
        s_bv[k] = bin_vals[k];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * W + warp;
    if (row >= M) return;

    const float* vr = v_logits + (int64_t)row * K;
    const float* vd = v_det + (int64_t)row * K;
    const float* sc = scores + (int64_t)row * ACTION_STORAGE_SIZE;
    const float* sd = s_det + (int64_t)row * ACTION_STORAGE_SIZE;
    const float* sw = step_w + (int64_t)row * ACTION_STORAGE_SIZE;
    const float* pr = target_p + (int64_t)row * K;

    float s0 = sc[0];
    float mx = -INFINITY;
    for (int k = lane; k < K; k += 32) mx = fmaxf(mx, vr[k] + s0 * s_bc[k]);
    mx = warp_max32(mx);
    float zsum = 0.0f, pl = 0.0f, qnum = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float L = vr[k] + s0 * s_bc[k];
        float e = __expf(L - mx);
        zsum += e;
        pl += pr[k] * L;
        qnum += e * s_bv[k];
    }
    zsum = warp_sum32(zsum);
    pl = warp_sum32(pl);
    float q0_val = warp_sum32(qnum) / zsum;
    float ce_tot = 0.0f;
    float w0 = sw[0];
    if (w0 > 0.0f) ce_tot += w0 * (mx + __logf(zsum) - pl);

    float prefix = sd[0];
    for (int step = 1; step < ACTION_STORAGE_SIZE; ++step) {
        float w = sw[step];
        float sd_s = sd[step];
        if (w > 0.0f) {
            float val = prefix + sc[step];
            float mx_s = -INFINITY;
            for (int k = lane; k < K; k += 32) mx_s = fmaxf(mx_s, vd[k] + val * s_bc[k]);
            mx_s = warp_max32(mx_s);
            float zs = 0.0f, pls = 0.0f;
            for (int k = lane; k < K; k += 32) {
                float L = vd[k] + val * s_bc[k];
                zs += __expf(L - mx_s);
                pls += pr[k] * L;
            }
            zs = warp_sum32(zs);
            pls = warp_sum32(pls);
            ce_tot += w * (mx_s + __logf(zs) - pls);
        }
        prefix += sd_s;
    }
    if (lane == 0) {
        ce_out[row] = ce_tot;
        q_out[row] = q0_val;
    }
}

// Stage 2 Backward: exact d_v (from step 0 only) and d_scores (per trained substep).
__global__ void __launch_bounds__(128) balatro_dec_ce_bwd_kernel(
    const float* __restrict__ v_logits, const float* __restrict__ v_det, const float* __restrict__ scores,
    const float* __restrict__ s_det, const float* __restrict__ step_w, const float* __restrict__ target_p,
    const float* __restrict__ d_ce, float* __restrict__ d_v, float* __restrict__ d_scores, int M, int K, float R) {
    constexpr int W = 4;
    __shared__ float s_bc[MAX_DEC_BINS];
    for (int k = threadIdx.x; k < K; k += blockDim.x)
        s_bc[k] = -R + (float)k * (2.0f * R / (float)(K - 1));
    __syncthreads();

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * W + warp;
    if (row >= M) return;

    float* dv = d_v + (int64_t)row * K;
    float* dsc = d_scores + (int64_t)row * ACTION_STORAGE_SIZE;
    for (int k = lane; k < K; k += 32) dv[k] = 0.0f;
    for (int i = lane; i < ACTION_STORAGE_SIZE; i += 32) dsc[i] = 0.0f;

    float g_row = d_ce[row];
    if (g_row == 0.0f) return;

    const float* vr = v_logits + (int64_t)row * K;
    const float* vd = v_det + (int64_t)row * K;
    const float* sc = scores + (int64_t)row * ACTION_STORAGE_SIZE;
    const float* sd = s_det + (int64_t)row * ACTION_STORAGE_SIZE;
    const float* sw = step_w + (int64_t)row * ACTION_STORAGE_SIZE;
    const float* pr = target_p + (int64_t)row * K;

    float w0 = sw[0];
    if (w0 > 0.0f) {
        float s0 = sc[0];
        float mx = -INFINITY;
        for (int k = lane; k < K; k += 32) mx = fmaxf(mx, vr[k] + s0 * s_bc[k]);
        mx = warp_max32(mx);
        float zsum = 0.0f;
        for (int k = lane; k < K; k += 32) zsum += __expf(vr[k] + s0 * s_bc[k] - mx);
        float inv_z = 1.0f / warp_sum32(zsum);
        float scale = g_row * w0;
        float gs0 = 0.0f;
        for (int k = lane; k < K; k += 32) {
            float p = __expf(vr[k] + s0 * s_bc[k] - mx) * inv_z;
            float dl = (p - pr[k]) * scale;
            dv[k] = dl;
            gs0 += dl * s_bc[k];
        }
        gs0 = warp_sum32(gs0);
        if (lane == 0) dsc[0] = gs0;
    }

    float prefix = sd[0];
    for (int step = 1; step < ACTION_STORAGE_SIZE; ++step) {
        float w = sw[step];
        float sd_s = sd[step];
        if (w > 0.0f) {
            float val = prefix + sc[step];
            float mx_s = -INFINITY;
            for (int k = lane; k < K; k += 32) mx_s = fmaxf(mx_s, vd[k] + val * s_bc[k]);
            mx_s = warp_max32(mx_s);
            float zs = 0.0f;
            for (int k = lane; k < K; k += 32) zs += __expf(vd[k] + val * s_bc[k] - mx_s);
            float inv_z = 1.0f / warp_sum32(zs);
            float gs = 0.0f;
            for (int k = lane; k < K; k += 32) {
                float p = __expf(vd[k] + val * s_bc[k] - mx_s) * inv_z;
                gs += (p - pr[k]) * s_bc[k];
            }
            gs = warp_sum32(gs) * (g_row * w);
            if (lane == 0) dsc[step] = gs;
        }
        prefix += sd_s;
    }
}

// ------------------------------------------------------------------ decoder acting & value refresh kernels
__device__ __forceinline__ float decode_tilt_q(const float* vr, float s_val, const float* s_bc, const float* s_bv,
                                               int K, int lane) {
    float mx = -INFINITY;
    for (int k = lane; k < K; k += 32) mx = fmaxf(mx, vr[k] + s_val * s_bc[k]);
    mx = warp_max32(mx);
    float z = 0.0f, num = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float e = __expf(vr[k] + s_val * s_bc[k] - mx);
        z += e;
        num += e * s_bv[k];
    }
    return warp_sum32(num) / warp_sum32(z);
}

__global__ void __launch_bounds__(128) k_balatro_ar_act(
    const float* __restrict__ state, const act_t* __restrict__ keys, const int* __restrict__ counts,
    const float* __restrict__ cond, const unsigned char* __restrict__ mask, int B, ExploreParams ep,
    int* __restrict__ act_dev, int* __restrict__ act_host, unsigned char* __restrict__ expl_out) {
    constexpr int W = 4;
    __shared__ float s_vec[W][32];
    __shared__ int s_act[W][ACTION_STORAGE_SIZE];

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * W + warp;
    if (row >= B) return;

    int* ar = s_act[warp];
    for (int i = lane; i < ACTION_STORAGE_SIZE; i += 32) ar[i] = 0;
    const unsigned char* mr = mask + (int64_t)row * POLICY_MASK_SIZE;
    bool ordering = mr[POLICY_ORDER_ENABLED_OFFSET] != 0;
    int hand_n = ordering ? mr[POLICY_ORDER_HAND_COUNT_OFFSET] : 0;
    int joker_n = ordering ? mr[POLICY_ORDER_JOKER_COUNT_OFFSET] : 0;
    if (ordering) {
        for (int i = lane; i < hand_n; i += 32) ar[ORDER_HAND_OFFSET + i] = i;
        for (int i = lane; i < joker_n; i += 32) ar[ORDER_JOKER_OFFSET + i] = i;
    }
    SYNC_WARP();

    const float* st = state + (int64_t)row * DECODER_STATE;
    const act_t* kr = keys + (int64_t)row * KEY_CAP * KEY_DIM;
    const int* cr = counts + (int64_t)row * POOL_SECTIONS;

    bool explore_row = false, target_reorder = false, explore_cards = false;
    int target_reo_idx = -1, reo_seen = 0;
    int first_dev = -1;
    bool tried_explore = false;
    if (lane == 0) {
        assert(ep.eps_max >= 0.0f && ep.eps_max <= 1.0f);
        assert(ep.eps_ratio > 0.0f && ep.eps_ratio <= 1.0f);
        float e = ep.eps_max;
        if (ep.eps_ratio < 1.0f && B > 1) e *= powf(ep.eps_ratio, (float)row / (float)(B - 1));
        if (ep.depth_w) e = fminf(e * ep.depth_w[depth_bin(ep.ep_step[row], ep.depth_bins)], 1.0f);
        if (e > 0.0f && uniform01(ep.seed, ep.step, (uint32_t)row) < e) explore_row = true;
    }

    float a_val = 0.0f, c_val = 0.0f, cnt_val = 0.0f, card_sum = 0.0f, fact_sum = 0.0f;
    int sampled_type = 0, sel_count = 0;
    int hand_start = token_start(cr, ZONE_HAND);

    for (int idx = 0; idx < BASE_ACTION_HEADS + hand_n + joker_n; ++idx) {
        int step = idx < BASE_ACTION_HEADS + hand_n ? idx : (ORDER_JOKER_OFFSET + idx - BASE_ACTION_HEADS - hand_n);
        if (step >= 3 && step < BASE_ACTION_HEADS && step - 3 >= sel_count) continue;
        SubstepInfo s = substep_info(mr, cr, ar, step);
        if (!s.active) continue;

        int n_leg = popcnt64(s.legal);
        int chosen = 0;
        if (n_leg == 1) {
            chosen = ctz64(s.legal);
            if (step == 0 && lane == 0 && explore_row && ordering) {
                int n_reo = ((chosen == ACTION_PLAY_HAND && hand_n > 1) ? hand_n - 1 : 0) +
                            (((chosen == ACTION_PLAY_HAND || chosen == ACTION_DISCARD || chosen == ACTION_SELECT_BLIND) &&
                              joker_n > 1) ? joker_n - 1 : 0);
                if (n_reo > 0 && uniform01(ep.seed, ep.step, (uint32_t)row ^ 0x13579BDFu) < 0.05f) {
                    target_reorder = true;
                    target_reo_idx = (int)(pcg_hash(ep.seed ^ (ep.step * 0x9E3779B9u) ^ ((uint32_t)row * 0x85EBCA6Bu)) %
                                           (uint32_t)n_reo);
                }
            }
        } else {
            float role = cond[ROLE_OFFSET + step * 32 + lane];
            float act_val = step == 0 ? 0.0f : step == 1 ? a_val : step == 2 ? (a_val + c_val)
                            : step < BASE_ACTION_HEADS ? (a_val + c_val + cnt_val) : a_val;
            float acc_val = 0.0f;
            bool is_card_acc = (step >= 4 && step < BASE_ACTION_HEADS && step - 3 < sel_count);
            bool is_reo_acc = (step > BASE_ACTION_HEADS && step < ORDER_JOKER_OFFSET) || (step > ORDER_JOKER_OFFSET);
            if (is_card_acc || is_reo_acc) {
                s_vec[warp][lane] = is_card_acc ? (card_sum / (float)(step - 3))
                                                : act2f(kr[(s.key_base + ar[step - 1]) * KEY_DIM + lane]);
                SYNC_WARP();
#pragma unroll
                for (int a = 0; a < 32; ++a) acc_val += cond[ACC_OFFSET + a * 32 + lane] * s_vec[warp][a];
            }
            int bank = sampled_type == ACTION_PLAY_HAND ? 0 : sampled_type == ACTION_DISCARD ? 1 : 2;
            float u = role + act_val + acc_val;
            float gate = 4.0f / (1.0f + __expf(-u)) - 1.0f;
            float q = st[command_head(step, sampled_type) * 32 + lane] * gate;
            float fq = s.has_fact
                           ? (st[COMMAND_CHANNELS + (bank * 5 + step - 3) * 32 + lane] * gate +
                              st[FMOD_OFFSET + bank * 32 + lane] * fact_sum)
                           : 0.0f;

            // Monotonic tilt: argmax_o Q(o) == argmax_o (dot(q, k_o) + dot(fq, f_o)).
            int best_o = -1;
            float best_s = -INFINITY;
            for (uint64_t m = s.legal; m; m &= m - 1) {
                int o = ctz64(m);
                float ko = s.is_cat ? cond[(s.key_base + o) * 32 + lane] : act2f(kr[(s.key_base + o) * KEY_DIM + lane]);
                float fo = s.has_fact ? act2f(kr[(s.key_base + o) * KEY_DIM + 32 + lane]) : 0.0f;
                float sv = warp_sum32(q * ko + fq * fo);
                if (lane == 0 && (best_o < 0 || sv > best_s)) {
                    best_s = sv;
                    best_o = o;
                }
            }
            if (lane == 0) {
                chosen = best_o;
                if (step == 0 && explore_row && ordering) {
                    int n_reo = ((best_o == ACTION_PLAY_HAND && hand_n > 1) ? hand_n - 1 : 0) +
                                (((best_o == ACTION_PLAY_HAND || best_o == ACTION_DISCARD ||
                                   best_o == ACTION_SELECT_BLIND) &&
                                  joker_n > 1) ? joker_n - 1 : 0);
                    if (n_reo > 0 && uniform01(ep.seed, ep.step, (uint32_t)row ^ 0x13579BDFu) < 0.05f) {
                        target_reorder = true;
                        target_reo_idx = (int)(pcg_hash(ep.seed ^ (ep.step * 0x9E3779B9u) ^
                                                        ((uint32_t)row * 0x85EBCA6Bu)) %
                                               (uint32_t)n_reo);
                    }
                }
                bool do_rand = false;
                if (explore_row) {
                    if (step >= BASE_ACTION_HEADS) {
                        if (!tried_explore && target_reorder && reo_seen == target_reo_idx) do_rand = true;
                    } else if (!target_reorder) {
                        if (explore_cards && step >= 3) {
                            // Joint multi-card exploration: perturb each card with prob 0.6 to discover flushes/straights/full houses.
                            if (uniform01(ep.seed ^ 0x5A5Au, ep.step, ((uint32_t)row << 7) | (uint32_t)step) < 0.6f)
                                do_rand = true;
                        } else if (!tried_explore) {
                            float prob = 1.0f;
                            if (step == 0) {
                                bool bp = (best_o >= ACTION_BUY_CARD && best_o <= ACTION_SWAP_HAND_RIGHT) || best_o == ACTION_BUY_AND_USE;
                                int be = policy_selection_entry(best_o, 0);
                                bool bs = be >= 0 && mr[POLICY_SELECTION_OFFSET + be * POLICY_SELECTION_BYTES + 1] != 0;
                                prob = (bp || bs) ? 0.4f : 1.0f;
                            } else if (step == 1) {
                                int be = policy_selection_entry(sampled_type, best_o);
                                bool bs = be >= 0 && mr[POLICY_SELECTION_OFFSET + be * POLICY_SELECTION_BYTES + 1] != 0;
                                prob = bs ? 0.5f : 1.0f;
                            } else if (step == 2) {
                                prob = best_o > 0 ? 0.4f : 1.0f;
                            } else {
                                int rem = sel_count - (step - 3);
                                prob = rem > 1 ? 0.5f : 1.0f;
                            }
                            if (prob >= 1.0f || uniform01(ep.seed ^ 0xA5A5u, ep.step, ((uint32_t)row << 7) | (uint32_t)step) < prob) {
                                do_rand = true;
                                if (step >= 2) explore_cards = true;
                            }
                        }
                    }
                }
                if (step >= BASE_ACTION_HEADS) reo_seen++;
                if (do_rand) {
                    tried_explore = true;
                    uint32_t h = pcg_hash(ep.seed ^ (ep.step * 0x27D4EB2Du) ^ ((uint32_t)row * 0x165667B1u) ^ (uint32_t)(step * 7919));
                    uint64_t m = s.legal;
                    int rem = (int)(h % (uint32_t)n_leg);
                    while (rem-- > 0) m &= m - 1;
                    chosen = ctz64(m);
                    if (chosen != best_o && first_dev < 0) first_dev = step;
                }
            }
            chosen = SHFL_IDX(chosen, 0);
        }

        if (lane == 0) ar[step] = chosen;
        SYNC_WARP();

        if (step == 0) {
            sampled_type = chosen;
            s_vec[warp][lane] = cond[chosen * 32 + lane];
            SYNC_WARP();
            a_val = 0.0f;
#pragma unroll
            for (int a = 0; a < 32; ++a) a_val += cond[ACTION_OFFSET + a * 32 + lane] * s_vec[warp][a];
        } else if (step == 1) {
            int pzone = ba_primary_zone(sampled_type);
            if (pzone >= 0 && chosen >= 0 && chosen < cr[pzone]) {
                s_vec[warp][lane] = act2f(kr[(token_start(cr, pzone) + chosen) * KEY_DIM + lane]);
                SYNC_WARP();
                c_val = 0.0f;
#pragma unroll
                for (int a = 0; a < 32; ++a) c_val += cond[ACTION_OFFSET + a * 32 + lane] * s_vec[warp][a];
            }
        } else if (step == 2) {
            sel_count = chosen;
            s_vec[warp][lane] = cond[(ACTION_TYPE_COUNT + chosen) * 32 + lane];
            SYNC_WARP();
            cnt_val = 0.0f;
#pragma unroll
            for (int a = 0; a < 32; ++a) cnt_val += cond[ACTION_OFFSET + a * 32 + lane] * s_vec[warp][a];
        } else if (step >= 3 && step < BASE_ACTION_HEADS && step - 3 < sel_count) {
            card_sum += act2f(kr[(hand_start + chosen) * KEY_DIM + lane]);
            fact_sum += act2f(kr[(hand_start + chosen) * KEY_DIM + 32 + lane]);
        }
    }

    int* dst_dev = act_dev + (int64_t)row * ACTION_STORAGE_SIZE;
    int* dst_host = act_host ? act_host + (int64_t)row * ACTION_STORAGE_SIZE : nullptr;
    for (int i = lane; i < ACTION_STORAGE_SIZE; i += 32) {
        int v = ar[i];
        dst_dev[i] = v;
        if (dst_host) dst_host[i] = v;
    }
    if (expl_out && lane == 0) expl_out[row] = (unsigned char)(first_dev >= 0 ? 1 + first_dev : 0);
}

// Value refresh: evaluates step 0 via monotonic tilt (only 1 or 2 bin decodes per row).
__global__ void __launch_bounds__(128) k_balatro_ar_value(
    const float* __restrict__ state, const float* __restrict__ v_logits, const float* __restrict__ cond,
    const unsigned char* __restrict__ mask, const int* __restrict__ act_dev, float* __restrict__ V_out,
    float* __restrict__ gap_out, int B, int K, float R) {
    constexpr int W = 4;
    __shared__ float s_bc[MAX_DEC_BINS];
    __shared__ float s_bv[MAX_DEC_BINS];

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float c = -R + (float)k * (2.0f * R / (float)(K - 1));
        s_bc[k] = c;
        s_bv[k] = c < 0.0f ? -expm1f(-c) : expm1f(c);
    }
    __syncthreads();

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * W + warp;
    if (row >= B) return;

    const float* st = state + (int64_t)row * DECODER_STATE;
    const float* vr = v_logits + (int64_t)row * K;
    const unsigned char* mr = mask + (int64_t)row * POLICY_MASK_SIZE;

    uint64_t leg = 0;
    for (int o = 0; o < ACTION_TYPE_COUNT; ++o)
        if (mr[o]) leg |= (UINT64_C(1) << o);
    assert(leg != 0);
    int n_leg = popcnt64(leg);
    int taken = act_dev ? act_dev[(int64_t)row * ACTION_STORAGE_SIZE] : -1;

    float max_q = -INFINITY, taken_q = 0.0f;
    if (n_leg == 1) {
        max_q = decode_tilt_q(vr, 0.0f, s_bc, s_bv, K, lane);
        taken_q = max_q;
    } else {
        float u = cond[ROLE_OFFSET + lane];
        float gate = 4.0f / (1.0f + __expf(-u)) - 1.0f;
        float q = st[lane] * gate;
        float k_bar = 0.0f;
        for (uint64_t m = leg; m; m &= m - 1) k_bar += cond[ctz64(m) * 32 + lane];
        k_bar /= (float)n_leg;
        float max_s = -INFINITY, taken_s = 0.0f;
        int best_o = -1;
        for (uint64_t m = leg; m; m &= m - 1) {
            int o = ctz64(m);
            float sv = warp_sum32(q * (cond[o * 32 + lane] - k_bar)) * INV_SQRT32;
            if (sv > max_s || best_o < 0) {
                max_s = sv;
                best_o = o;
            }
            if (o == taken) taken_s = sv;
        }
        max_q = decode_tilt_q(vr, max_s, s_bc, s_bv, K, lane);
        if (act_dev && gap_out)
            taken_q = (taken == best_o) ? max_q : decode_tilt_q(vr, taken_s, s_bc, s_bv, K, lane);
    }
    if (lane == 0) {
        V_out[row] = max_q;
        if (gap_out && act_dev) gap_out[row] = max_q - taken_q;
    }
}

// ------------------------------------------------------------------ decoder host reference (for ad::gradcheck)
static void balatro_dec_scores_host_fwd(const std::vector<const double*>& in, const std::vector<double*>& out, int M) {
    const double* state = in[0];
    const double* keys = in[1];
    const double* counts_d = in[2];
    const double* cond = in[3];
    const double* base_w = in[4];
    const double* act_d = in[5];
    const double* mask_d = in[6];
    const double* expl_d = in[7];
    double* scores_out = out[0];
    double* step_w_out = out[1];

    std::fill(scores_out, scores_out + (size_t)M * ACTION_STORAGE_SIZE, 0.0);
    std::fill(step_w_out, step_w_out + (size_t)M * ACTION_STORAGE_SIZE, 0.0);

    for (int row = 0; row < M; ++row) {
        const double* st = state + (int64_t)row * DECODER_STATE;
        const double* kr = keys + (int64_t)row * KEY_CAP * KEY_DIM;
        double* sc_row = scores_out + (int64_t)row * ACTION_STORAGE_SIZE;
        double* sw_row = step_w_out + (int64_t)row * ACTION_STORAGE_SIZE;
        int cr[POOL_SECTIONS];
        for (int s = 0; s < POOL_SECTIONS; ++s) cr[s] = (int)lrint(counts_d[row * POOL_SECTIONS + s]);
        int ar[ACTION_STORAGE_SIZE];
        for (int s = 0; s < ACTION_STORAGE_SIZE; ++s) ar[s] = (int)lrint(act_d[row * ACTION_STORAGE_SIZE + s]);
        unsigned char mr[POLICY_MASK_SIZE];
        for (int i = 0; i < POLICY_MASK_SIZE; ++i) mr[i] = (unsigned char)lrint(mask_d[row * POLICY_MASK_SIZE + i]);
        int expl_step = (int)lrint(expl_d[row]) - 1;

        int type = ar[0];
        int bank = type == ACTION_PLAY_HAND ? 0 : type == ACTION_DISCARD ? 1 : 2;
        bool has_primary = (type >= ACTION_BUY_CARD && type <= ACTION_SWAP_HAND_RIGHT) || type == ACTION_BUY_AND_USE;
        int choice = has_primary ? ar[1] : 0;
        int pzone = has_primary ? ba_primary_zone(type) : -1;
        bool valid_choice = has_primary && pzone >= 0 && choice >= 0 && choice < cr[pzone];
        int entry = policy_selection_entry(type, choice);
        bool has_sel = entry >= 0 && mr[POLICY_SELECTION_OFFSET + entry * POLICY_SELECTION_BYTES + 1] != 0;
        int sel_count = has_sel ? ar[2] : 0;
        bool valid_count = has_sel && sel_count >= 0 && sel_count <= 5;
        bool ordering = mr[POLICY_ORDER_ENABLED_OFFSET] != 0;
        int hand_n = ordering ? mr[POLICY_ORDER_HAND_COUNT_OFFSET] : 0;
        int joker_n = ordering ? mr[POLICY_ORDER_JOKER_COUNT_OFFSET] : 0;

        double a_val[32] = {}, c_val[32] = {}, cnt_val[32] = {};
        for (int d = 0; d < 32; ++d) {
            for (int a = 0; a < 32; ++a) {
                double w = cond[ACTION_OFFSET + a * 32 + d];
                a_val[d] += w * cond[type * 32 + a];
                if (valid_choice) c_val[d] += w * kr[(token_start(cr, pzone) + choice) * KEY_DIM + a];
                if (valid_count) cnt_val[d] += w * cond[(ACTION_TYPE_COUNT + sel_count) * 32 + a];
            }
        }

        double card_sum[32] = {}, fact_sum[32] = {};
        int n_game = 0, n_reo = 0, hand_start = token_start(cr, ZONE_HAND);
        for (int idx = 0; idx < BASE_ACTION_HEADS + hand_n + joker_n; ++idx) {
            int step = idx < BASE_ACTION_HEADS + hand_n ? idx : (ORDER_JOKER_OFFSET + idx - BASE_ACTION_HEADS - hand_n);
            if ((step == 1 && !has_primary) || (step == 2 && !has_sel) ||
                (step >= 3 && step < BASE_ACTION_HEADS && step - 3 >= sel_count))
                continue;
            SubstepInfo s = substep_info(mr, cr, ar, step);
            if (!s.active) continue;
            int n_leg = popcnt64(s.legal);
            if (step == 0 || n_leg > 1) {
                double acc_val[32] = {};
                bool is_card_acc = (step >= 4 && step < BASE_ACTION_HEADS && step - 3 < sel_count);
                bool is_reo_acc = (step > BASE_ACTION_HEADS && step < ORDER_JOKER_OFFSET) || (step > ORDER_JOKER_OFFSET);
                if (is_card_acc || is_reo_acc) {
                    for (int d = 0; d < 32; ++d)
                        for (int a = 0; a < 32; ++a) {
                            double src_a = is_card_acc ? (card_sum[a] / (double)(step - 3))
                                                       : kr[(s.key_base + ar[step - 1]) * KEY_DIM + a];
                            acc_val[d] += cond[ACC_OFFSET + a * 32 + d] * src_a;
                        }
                }
                int head = command_head(step, type), chosen = ar[step];
                double s_sum = 0.0;
                for (int d = 0; d < 32; ++d) {
                    double role = cond[ROLE_OFFSET + step * 32 + d];
                    double av = step == 0 ? 0.0 : step == 1 ? a_val[d] : step == 2 ? (a_val[d] + c_val[d])
                                : step < BASE_ACTION_HEADS ? (a_val[d] + c_val[d] + cnt_val[d]) : a_val[d];
                    double gate = 4.0 / (1.0 + exp(-(role + av + acc_val[d]))) - 1.0;
                    double q = st[head * 32 + d] * gate;
                    double fq = s.has_fact
                                    ? (st[COMMAND_CHANNELS + (bank * 5 + step - 3) * 32 + d] * gate +
                                       st[FMOD_OFFSET + bank * 32 + d] * fact_sum[d])
                                    : 0.0;
                    double kb = 0.0, fb = 0.0;
                    for (uint64_t m = s.legal; m; m &= m - 1) {
                        int o = ctz64(m);
                        kb += s.is_cat ? cond[(s.key_base + o) * 32 + d] : kr[(s.key_base + o) * KEY_DIM + d];
                        if (s.has_fact) fb += kr[(s.key_base + o) * KEY_DIM + 32 + d];
                    }
                    kb /= (double)n_leg;
                    fb /= (double)n_leg;
                    double kc = s.is_cat ? cond[(s.key_base + chosen) * 32 + d] : kr[(s.key_base + chosen) * KEY_DIM + d];
                    double fc = s.has_fact ? kr[(s.key_base + chosen) * KEY_DIM + 32 + d] : 0.0;
                    s_sum += (step >= 1 ? gate * base_w[step * 32 + d] : 0.0) + q * (kc - kb) + fq * (fc - fb);
                }
                sc_row[step] = s_sum * INV_SQRT32_D;
                if (expl_step < 0 || step >= expl_step) {
                    sw_row[step] = 1.0;
                    if (step < BASE_ACTION_HEADS) n_game++;
                    else n_reo++;
                }
            }
            if (step >= 3 && step < BASE_ACTION_HEADS && step - 3 < sel_count)
                for (int d = 0; d < 32; ++d) {
                    card_sum[d] += kr[(hand_start + ar[step]) * KEY_DIM + d];
                    fact_sum[d] += kr[(hand_start + ar[step]) * KEY_DIM + 32 + d];
                }
        }
        assert(n_game > 0 || n_reo > 0);
        double w_total = (double)n_game + (n_reo > 0 ? (double)REORDER_LOSS_WEIGHT : 0.0);
        double game_w = 1.0 / w_total;
        double reo_w = n_reo > 0 ? ((double)REORDER_LOSS_WEIGHT / (double)n_reo) / w_total : 0.0;
        for (int i = 0; i < ACTION_STORAGE_SIZE; ++i)
            if (sw_row[i] > 0.0) sw_row[i] = i < BASE_ACTION_HEADS ? game_w : reo_w;
    }
}

static void balatro_dec_scores_host_bwd(const std::vector<const double*>& in, const std::vector<double*>& out, int M) {
    const double* state = in[0];
    const double* keys = in[1];
    const double* counts_d = in[2];
    const double* cond = in[3];
    const double* base_w = in[4];
    const double* act_d = in[5];
    const double* mask_d = in[6];
    const double* d_scores = in[7];
    double* d_state = out[0];
    double* d_keys = out[1];
    double* d_cond = out[2];
    double* d_base_w = out[3];

    for (int row = 0; row < M; ++row) {
        const double* st = state + (int64_t)row * DECODER_STATE;
        const double* kr = keys + (int64_t)row * KEY_CAP * KEY_DIM;
        const double* dsc = d_scores + (int64_t)row * ACTION_STORAGE_SIZE;
        double* ds = d_state + (int64_t)row * DECODER_STATE;
        double* dk = d_keys + (int64_t)row * KEY_CAP * KEY_DIM;

        bool any_g = false;
        for (int i = 0; i < ACTION_STORAGE_SIZE; ++i)
            if (dsc[i] != 0.0) { any_g = true; break; }
        if (!any_g) continue;

        int cr[POOL_SECTIONS];
        for (int s = 0; s < POOL_SECTIONS; ++s) cr[s] = (int)lrint(counts_d[row * POOL_SECTIONS + s]);
        int ar[ACTION_STORAGE_SIZE];
        for (int s = 0; s < ACTION_STORAGE_SIZE; ++s) ar[s] = (int)lrint(act_d[row * ACTION_STORAGE_SIZE + s]);
        unsigned char mr[POLICY_MASK_SIZE];
        for (int i = 0; i < POLICY_MASK_SIZE; ++i) mr[i] = (unsigned char)lrint(mask_d[row * POLICY_MASK_SIZE + i]);

        int type = ar[0];
        int bank = type == ACTION_PLAY_HAND ? 0 : type == ACTION_DISCARD ? 1 : 2;
        bool has_primary = (type >= ACTION_BUY_CARD && type <= ACTION_SWAP_HAND_RIGHT) || type == ACTION_BUY_AND_USE;
        int choice = has_primary ? ar[1] : 0;
        int pzone = has_primary ? ba_primary_zone(type) : -1;
        bool valid_choice = has_primary && pzone >= 0 && choice >= 0 && choice < cr[pzone];
        int entry = policy_selection_entry(type, choice);
        bool has_sel = entry >= 0 && mr[POLICY_SELECTION_OFFSET + entry * POLICY_SELECTION_BYTES + 1] != 0;
        int sel_count = has_sel ? ar[2] : 0;
        bool valid_count = has_sel && sel_count >= 0 && sel_count <= 5;
        bool ordering = mr[POLICY_ORDER_ENABLED_OFFSET] != 0;
        int hand_n = ordering ? mr[POLICY_ORDER_HAND_COUNT_OFFSET] : 0;
        int joker_n = ordering ? mr[POLICY_ORDER_JOKER_COUNT_OFFSET] : 0;

        double a_val[32] = {}, c_val[32] = {}, cnt_val[32] = {};
        for (int d = 0; d < 32; ++d) {
            for (int a = 0; a < 32; ++a) {
                double w = cond[ACTION_OFFSET + a * 32 + d];
                a_val[d] += w * cond[type * 32 + a];
                if (valid_choice) c_val[d] += w * kr[(token_start(cr, pzone) + choice) * KEY_DIM + a];
                if (valid_count) cnt_val[d] += w * cond[(ACTION_TYPE_COUNT + sel_count) * 32 + a];
            }
        }

        double d_action_type[32] = {}, d_action_choice[32] = {}, d_action_count[32] = {};
        double d_card[4][32] = {};
        double card_sum[32] = {}, fact_sum[32] = {};
        int hand_start = token_start(cr, ZONE_HAND);

        for (int idx = 0; idx < BASE_ACTION_HEADS + hand_n + joker_n; ++idx) {
            int step = idx < BASE_ACTION_HEADS + hand_n ? idx : (ORDER_JOKER_OFFSET + idx - BASE_ACTION_HEADS - hand_n);
            if ((step == 1 && !has_primary) || (step == 2 && !has_sel) ||
                (step >= 3 && step < BASE_ACTION_HEADS && step - 3 >= sel_count))
                continue;
            SubstepInfo s = substep_info(mr, cr, ar, step);
            if (!s.active) continue;
            int n_leg = popcnt64(s.legal);
            double g_s = dsc[step];
            if ((step == 0 || n_leg > 1) && g_s != 0.0) {
                double gh = g_s * INV_SQRT32_D;
                double acc_val[32] = {}, acc_src[32] = {};
                bool is_card_acc = (step >= 4 && step < BASE_ACTION_HEADS && step - 3 < sel_count);
                bool is_reo_acc = (step > BASE_ACTION_HEADS && step < ORDER_JOKER_OFFSET) || (step > ORDER_JOKER_OFFSET);
                if (is_card_acc || is_reo_acc) {
                    for (int a = 0; a < 32; ++a)
                        acc_src[a] = is_card_acc ? (card_sum[a] / (double)(step - 3))
                                                 : kr[(s.key_base + ar[step - 1]) * KEY_DIM + a];
                    for (int d = 0; d < 32; ++d)
                        for (int a = 0; a < 32; ++a) acc_val[d] += cond[ACC_OFFSET + a * 32 + d] * acc_src[a];
                }
                int head = command_head(step, type), chosen = ar[step];
                double du[32];
                for (int d = 0; d < 32; ++d) {
                    double role = cond[ROLE_OFFSET + step * 32 + d];
                    double av = step == 0 ? 0.0 : step == 1 ? a_val[d] : step == 2 ? (a_val[d] + c_val[d])
                                : step < BASE_ACTION_HEADS ? (a_val[d] + c_val[d] + cnt_val[d]) : a_val[d];
                    double gate = 4.0 / (1.0 + exp(-(role + av + acc_val[d]))) - 1.0;
                    double glb = st[head * 32 + d];
                    double fglb = s.has_fact ? st[COMMAND_CHANNELS + (bank * 5 + step - 3) * 32 + d] : 0.0;
                    double q = glb * gate;
                    double kb = 0.0, fb = 0.0;
                    for (uint64_t m = s.legal; m; m &= m - 1) {
                        int o = ctz64(m);
                        kb += s.is_cat ? cond[(s.key_base + o) * 32 + d] : kr[(s.key_base + o) * KEY_DIM + d];
                        if (s.has_fact) fb += kr[(s.key_base + o) * KEY_DIM + 32 + d];
                    }
                    kb /= (double)n_leg;
                    fb /= (double)n_leg;
                    double kc = s.is_cat ? cond[(s.key_base + chosen) * 32 + d] : kr[(s.key_base + chosen) * KEY_DIM + d];
                    double fc = s.has_fact ? kr[(s.key_base + chosen) * KEY_DIM + 32 + d] : 0.0;
                    double bw = step >= 1 ? base_w[step * 32 + d] : 0.0;

                    double dq = gh * (kc - kb);
                    double dfq = gh * (fc - fb);
                    double dgate = (step >= 1 ? gh * bw : 0.0) + dq * glb + dfq * fglb;
                    du[d] = dgate * 0.25 * (gate + 1.0) * (3.0 - gate);
                    if (step >= 1) d_base_w[step * 32 + d] += gh * gate;
                    ds[head * 32 + d] += dq * gate;
                    if (s.has_fact) {
                        ds[COMMAND_CHANNELS + (bank * 5 + step - 3) * 32 + d] += dfq * gate;
                        ds[FMOD_OFFSET + bank * 32 + d] += dfq * fact_sum[d];
                    }
                    d_cond[ROLE_OFFSET + step * 32 + d] += du[d];
                    if (n_leg > 1) {
                        double inv_n = 1.0 / (double)n_leg;
                        for (uint64_t m = s.legal; m; m &= m - 1) {
                            int o = ctz64(m);
                            double go = gh * q * ((o == chosen ? 1.0 : 0.0) - inv_n);
                            if (s.is_cat) d_cond[(s.key_base + o) * 32 + d] += go;
                            else dk[(s.key_base + o) * KEY_DIM + d] += go;
                        }
                    }
                    if (step == 1) d_action_type[d] += du[d];
                    else if (step == 2) {
                        d_action_type[d] += du[d];
                        if (valid_choice) d_action_choice[d] += du[d];
                    } else if (step >= 3 && step < BASE_ACTION_HEADS) {
                        d_action_type[d] += du[d];
                        if (valid_choice) d_action_choice[d] += du[d];
                        if (valid_count) d_action_count[d] += du[d];
                    } else if (step >= BASE_ACTION_HEADS) {
                        d_action_type[d] += du[d];
                    }
                }
                if (is_card_acc || is_reo_acc) {
                    for (int a = 0; a < 32; ++a) {
                        double dc = 0.0;
                        for (int d = 0; d < 32; ++d) {
                            d_cond[ACC_OFFSET + a * 32 + d] += acc_src[a] * du[d];
                            dc += cond[ACC_OFFSET + a * 32 + d] * du[d];
                        }
                        if (is_card_acc) {
                            int pos = step - 3;
                            for (int j = 0; j < pos; ++j) d_card[j][a] += dc / (double)pos;
                        } else {
                            dk[(s.key_base + ar[step - 1]) * KEY_DIM + a] += dc;
                        }
                    }
                }
            }
            if (step >= 3 && step < BASE_ACTION_HEADS && step - 3 < sel_count)
                for (int d = 0; d < 32; ++d) {
                    card_sum[d] += kr[(hand_start + ar[step]) * KEY_DIM + d];
                    fact_sum[d] += kr[(hand_start + ar[step]) * KEY_DIM + 32 + d];
                }
        }

        if (sel_count > 1) {
            int nc = sel_count - 1 < 4 ? sel_count - 1 : 4;
            for (int j = 0; j < nc; ++j)
                for (int d = 0; d < 32; ++d) dk[(hand_start + ar[3 + j]) * KEY_DIM + d] += d_card[j][d];
        }
        for (int a = 0; a < 32; ++a) {
            double dat = 0.0, dac = 0.0, dcnt = 0.0;
            for (int d = 0; d < 32; ++d) {
                double w = cond[ACTION_OFFSET + a * 32 + d];
                dat += w * d_action_type[d];
                d_cond[ACTION_OFFSET + a * 32 + d] += cond[type * 32 + a] * d_action_type[d];
                if (valid_choice) {
                    dac += w * d_action_choice[d];
                    d_cond[ACTION_OFFSET + a * 32 + d] +=
                        kr[(token_start(cr, pzone) + choice) * KEY_DIM + a] * d_action_choice[d];
                }
                if (valid_count) {
                    dcnt += w * d_action_count[d];
                    d_cond[ACTION_OFFSET + a * 32 + d] +=
                        cond[(ACTION_TYPE_COUNT + sel_count) * 32 + a] * d_action_count[d];
                }
            }
            d_cond[type * 32 + a] += dat;
            if (valid_choice) dk[(token_start(cr, pzone) + choice) * KEY_DIM + a] += dac;
            if (valid_count) d_cond[(ACTION_TYPE_COUNT + sel_count) * 32 + a] += dcnt;
        }
    }
}

static void balatro_dec_ce_host_fwd(const std::vector<const double*>& in, const std::vector<double*>& out, int M, int K,
                                    float R) {
    const double* v_logits = in[0];
    const double* v_det = in[1];
    const double* scores = in[2];
    const double* s_det = in[3];
    const double* step_w = in[4];
    const double* target_p = in[5];
    const double* bin_vals = in[6];
    double* ce_out = out[0];
    double* q_out = out[1];

    std::vector<double> bc(K), L(K);
    for (int k = 0; k < K; ++k) bc[k] = -(double)R + (double)k * (2.0 * (double)R / (double)(K - 1));

    for (int row = 0; row < M; ++row) {
        const double* vr = v_logits + (int64_t)row * K;
        const double* vd = v_det + (int64_t)row * K;
        const double* sc = scores + (int64_t)row * ACTION_STORAGE_SIZE;
        const double* sd = s_det + (int64_t)row * ACTION_STORAGE_SIZE;
        const double* sw = step_w + (int64_t)row * ACTION_STORAGE_SIZE;
        const double* pr = target_p + (int64_t)row * K;

        double mx = -1e300;
        for (int k = 0; k < K; ++k) {
            L[k] = vr[k] + sc[0] * bc[k];
            if (L[k] > mx) mx = L[k];
        }
        double z = 0.0, pl = 0.0, qnum = 0.0;
        for (int k = 0; k < K; ++k) {
            double e = exp(L[k] - mx);
            z += e;
            pl += pr[k] * L[k];
            qnum += e * bin_vals[k];
        }
        q_out[row] = qnum / z;
        double ce_tot = sw[0] > 0.0 ? sw[0] * (mx + log(z) - pl) : 0.0;

        double prefix = sd[0];
        for (int step = 1; step < ACTION_STORAGE_SIZE; ++step) {
            if (sw[step] > 0.0) {
                double val = prefix + sc[step];
                double mxs = -1e300;
                for (int k = 0; k < K; ++k) {
                    L[k] = vd[k] + val * bc[k];
                    if (L[k] > mxs) mxs = L[k];
                }
                double zs = 0.0, pls = 0.0;
                for (int k = 0; k < K; ++k) {
                    zs += exp(L[k] - mxs);
                    pls += pr[k] * L[k];
                }
                ce_tot += sw[step] * (mxs + log(zs) - pls);
            }
            prefix += sd[step];
        }
        ce_out[row] = ce_tot;
    }
}

static void balatro_dec_ce_host_bwd(const std::vector<const double*>& in, const std::vector<double*>& out, int M, int K,
                                    float R) {
    const double* v_logits = in[0];
    const double* v_det = in[1];
    const double* scores = in[2];
    const double* s_det = in[3];
    const double* step_w = in[4];
    const double* target_p = in[5];
    const double* d_ce = in[6];
    double* d_v = out[0];
    double* d_scores = out[1];

    std::vector<double> bc(K), L(K);
    for (int k = 0; k < K; ++k) bc[k] = -(double)R + (double)k * (2.0 * (double)R / (double)(K - 1));

    for (int row = 0; row < M; ++row) {
        double g_row = d_ce[row];
        if (g_row == 0.0) continue;
        const double* vr = v_logits + (int64_t)row * K;
        const double* vd = v_det + (int64_t)row * K;
        const double* sc = scores + (int64_t)row * ACTION_STORAGE_SIZE;
        const double* sd = s_det + (int64_t)row * ACTION_STORAGE_SIZE;
        const double* sw = step_w + (int64_t)row * ACTION_STORAGE_SIZE;
        const double* pr = target_p + (int64_t)row * K;
        double* dv = d_v + (int64_t)row * K;
        double* dsc = d_scores + (int64_t)row * ACTION_STORAGE_SIZE;

        if (sw[0] > 0.0) {
            double mx = -1e300;
            for (int k = 0; k < K; ++k) {
                L[k] = vr[k] + sc[0] * bc[k];
                if (L[k] > mx) mx = L[k];
            }
            double z = 0.0;
            for (int k = 0; k < K; ++k) z += exp(L[k] - mx);
            double scale = g_row * sw[0], gs0 = 0.0;
            for (int k = 0; k < K; ++k) {
                double dl = (exp(L[k] - mx) / z - pr[k]) * scale;
                dv[k] += dl;
                gs0 += dl * bc[k];
            }
            dsc[0] += gs0;
        }
        double prefix = sd[0];
        for (int step = 1; step < ACTION_STORAGE_SIZE; ++step) {
            if (sw[step] > 0.0) {
                double val = prefix + sc[step];
                double mxs = -1e300;
                for (int k = 0; k < K; ++k) {
                    L[k] = vd[k] + val * bc[k];
                    if (L[k] > mxs) mxs = L[k];
                }
                double zs = 0.0;
                for (int k = 0; k < K; ++k) zs += exp(L[k] - mxs);
                double gs = 0.0;
                for (int k = 0; k < K; ++k) gs += (exp(L[k] - mxs) / zs - pr[k]) * bc[k];
                dsc[step] += gs * (g_row * sw[step]);
            }
            prefix += sd[step];
        }
    }
}

struct BalatroDecoder : Decoder {
    PqnDims dm;
    ad::Bins bins;
    std::unique_ptr<ad::Linear> proj, val;
    ad::Param condition, base_w;

    BalatroDecoder(ad::Module* p, const PqnDims& m) : Decoder(p, "balatro_dec"), dm(m), bins{m.K, m.R} {
        assert(m.action_dim == ACTION_STORAGE_SIZE);
        assert(m.mask_bytes == POLICY_MASK_SIZE);
        assert(m.K >= 2 && m.K <= MAX_DEC_BINS);
        proj = std::make_unique<ad::Linear>(this, "proj", m.H, DECODER_STATE, ad::Role::OutputMatrix,
                                            ad::Init{}, ad::LrMult::Output);
        val = std::make_unique<ad::Linear>(this, "val", m.H, m.K, ad::Role::OutputMatrix, ad::Init{ad::Init::Zeros},
                                           ad::LrMult::Output);
        condition = param("condition", 1, AR_CONDITION_SIZE, ad::Role::Vector, ad::Init{ad::Init::Normal, 0.1f});
        base_w = param("base_w", ACTION_STORAGE_SIZE, AR_EMBED_DIM, ad::Role::Vector, ad::Init{ad::Init::Zeros});
    }

    bool needs_expl_in_loss() const override { return true; }

    ad::Tensor loss(ad::Graph& g, ad::Tensor z, const EncOut& enc, const Batch& b) const override {
        assert(b.mask.g_ && b.expl.g_);
        int M = z.shape()[0], K = bins.K;
        float R = bins.R;
        ad::Tensor state = (*proj)(z);
        ad::Tensor v_logits = (*val)(z);
        ad::Tensor keys = enc.aux.at("keys");
        ad::Tensor counts = enc.aux.at("counts");
        ad::Tensor y = table_lookup_monotone(b.enc_tab, b.ret, -bins.R, bins.R);
        ad::Tensor target_p = hl_gauss(y, bins, dm.sigma_ratio);
        ad::Tensor bv = bins.values(g);
        ad::Tensor t_cond = use(g, condition), t_base = use(g, base_w);

        ad::ExternOp sop;
        sop.name = "balatro_dec_scores";
        sop.act_mask = 1u << 1;
        sop.outputs = {{{M, ACTION_STORAGE_SIZE}, ad::DType::F32}, {{M, ACTION_STORAGE_SIZE}, ad::DType::F32}};
        sop.grid = (M + 3) / 4;
        sop.launch = [M](const ad::LaunchCtx& ctx) {
            balatro_dec_scores_fwd_kernel<<<(M + 3) / 4, 128, 0, (gpuStream_t)ctx.stream>>>(
                (const float*)ctx.in[0], (const act_t*)ctx.in[1], (const int*)ctx.in[2], (const float*)ctx.in[3],
                (const float*)ctx.in[4], (const int*)ctx.in[5], (const unsigned char*)ctx.in[6],
                (const unsigned char*)ctx.in[7], (float*)ctx.out[0], (float*)ctx.out[1], M);
        };
        sop.host = [M](const std::vector<ad::HostTensor>& in, std::vector<ad::HostTensor>& out) {
            run_host_op(in, out, [M](const auto& ip, auto& op) { balatro_dec_scores_host_fwd(ip, op, M); });
        };
        sop.vjp = [M](const std::vector<ad::Tensor>& fi, const std::vector<ad::Tensor>&,
                      const std::vector<ad::Tensor>& go) -> std::vector<ad::Tensor> {
            assert(go[0].g_);
            int G = std::min(240, M);
            long n_cond = AR_CONDITION_SIZE, n_base = ACTION_STORAGE_SIZE * 32;
            long cond_bytes = (long)DECODER_STRIPES * n_cond * (long)sizeof(long);
            long base_bytes = (long)DECODER_STRIPES * n_base * (long)sizeof(long);
            ad::ExternOp bop;
            bop.name = "balatro_dec_scores_bwd";
            bop.act_mask = 1u << 1;
            bop.outputs = {{{M, DECODER_STATE}, ad::DType::F32},
                           {{M, KEY_CAP, KEY_DIM}, ad::DType::F32},
                           {{AR_CONDITION_SIZE}, ad::DType::F32},
                           {{ACTION_STORAGE_SIZE * 32}, ad::DType::F32}};
            bop.grid = G;
            bop.scratch_bytes = cond_bytes + base_bytes;
            bop.launch = [M, G, cond_bytes, base_bytes, n_cond, n_base](const ad::LaunchCtx& ctx) {
                gpuStream_t st = (gpuStream_t)ctx.stream;
                char* sc = (char*)ctx.scratch;
                long* cond_parts = (long*)sc;
                long* base_parts = (long*)(sc + cond_bytes);
                GPU_CHECK(gpuMemsetAsync(sc, 0, (size_t)(cond_bytes + base_bytes), st));
                balatro_dec_scores_bwd_kernel<<<G, 32, 0, st>>>(
                    (const float*)ctx.in[0], (const act_t*)ctx.in[1], (const int*)ctx.in[2], (const float*)ctx.in[3],
                    (const float*)ctx.in[4], (const int*)ctx.in[5], (const unsigned char*)ctx.in[6],
                    (const float*)ctx.in[7], (float*)ctx.out[0], (float*)ctx.out[1], cond_parts, base_parts, M);
                int tot = (int)(n_cond + n_base);
                balatro_dec_reduce_grads_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
                    (float*)ctx.out[2], (float*)ctx.out[3], cond_parts, base_parts);
            };
            bop.host = [M](const std::vector<ad::HostTensor>& in, std::vector<ad::HostTensor>& out) {
                run_host_op(in, out, [M](const auto& ip, auto& op) { balatro_dec_scores_host_bwd(ip, op, M); });
            };
            auto gr = ad::extern_op(bop, {fi[0], fi[1], fi[2], fi[3], fi[4], fi[5], fi[6], go[0]});
            return {gr[0], gr[1], ad::Tensor(), gr[2], gr[3], ad::Tensor(), ad::Tensor(), ad::Tensor()};
        };
        auto s_outs = ad::extern_op(sop, {state, keys, counts, t_cond, t_base, b.act, b.mask, b.expl});
        ad::Tensor scores = s_outs[0], step_w = s_outs[1];
        ad::Tensor v_det = detach(v_logits), s_det = detach(scores);

        ad::ExternOp cop;
        cop.name = "balatro_dec_ce";
        cop.outputs = {{{M, 1}, ad::DType::F32}, {{M, 1}, ad::DType::F32}};
        cop.grid = (M + 3) / 4;
        cop.launch = [M, K, R](const ad::LaunchCtx& ctx) {
            balatro_dec_ce_fwd_kernel<<<(M + 3) / 4, 128, 0, (gpuStream_t)ctx.stream>>>(
                (const float*)ctx.in[0], (const float*)ctx.in[1], (const float*)ctx.in[2], (const float*)ctx.in[3],
                (const float*)ctx.in[4], (const float*)ctx.in[5], (const float*)ctx.in[6], (float*)ctx.out[0],
                (float*)ctx.out[1], M, K, R);
        };
        cop.host = [M, K, R](const std::vector<ad::HostTensor>& in, std::vector<ad::HostTensor>& out) {
            run_host_op(in, out, [M, K, R](const auto& ip, auto& op) { balatro_dec_ce_host_fwd(ip, op, M, K, R); });
        };
        cop.vjp = [M, K, R](const std::vector<ad::Tensor>& fi, const std::vector<ad::Tensor>&,
                            const std::vector<ad::Tensor>& go) -> std::vector<ad::Tensor> {
            assert(go[0].g_);
            ad::ExternOp bop;
            bop.name = "balatro_dec_ce_bwd";
            bop.outputs = {{{M, K}, ad::DType::F32}, {{M, ACTION_STORAGE_SIZE}, ad::DType::F32}};
            bop.grid = (M + 3) / 4;
            bop.launch = [M, K, R](const ad::LaunchCtx& ctx) {
                balatro_dec_ce_bwd_kernel<<<(M + 3) / 4, 128, 0, (gpuStream_t)ctx.stream>>>(
                    (const float*)ctx.in[0], (const float*)ctx.in[1], (const float*)ctx.in[2], (const float*)ctx.in[3],
                    (const float*)ctx.in[4], (const float*)ctx.in[5], (const float*)ctx.in[6], (float*)ctx.out[0],
                    (float*)ctx.out[1], M, K, R);
            };
            bop.host = [M, K, R](const std::vector<ad::HostTensor>& in, std::vector<ad::HostTensor>& out) {
                run_host_op(in, out, [M, K, R](const auto& ip, auto& op) { balatro_dec_ce_host_bwd(ip, op, M, K, R); });
            };
            auto gr = ad::extern_op(bop, {fi[0], fi[1], fi[2], fi[3], fi[4], fi[5], go[0]});
            return {gr[0], ad::Tensor(), gr[1], ad::Tensor(), ad::Tensor(), ad::Tensor(), ad::Tensor()};
        };

        auto outs = ad::extern_op(cop, {v_logits, v_det, scores, s_det, step_w, target_p, bv});
        ad::Tensor live = 1.0 - b.trunc;
        g.log("ce", g.stat("ce", live * outs[0]));
        g.log("vmse", g.stat("vmse", live * sq(outs[1] - b.ret)));
        g.log("q", g.stat("q", live * outs[1]));
        return mean_rows(live * outs[0]);
    }

    void wire_infer(ad::Graph& g, ad::Tensor z, const EncOut& enc, ad::Tensor, bool) const override {
        g.output("dec_state", (*proj)(z));
        g.output("dec_v", (*val)(z));
        g.output("enc_keys", enc.aux.at("keys"));
        g.output("enc_counts", enc.aux.at("counts"));
    }

    void act(const void* prog_p, const unsigned char* mask_dev, int B, const void* explore_p, int* act_dev,
             int* act_host, unsigned char* expl, void* stream) const override {
        assert(mask_dev != NULL);
        const ad::Program& prog = *(const ad::Program*)prog_p;
        const ExploreParams& ep = *(const ExploreParams*)explore_p;
        const float* cond_p = condition.group->dev_w + condition.group->specs[condition.id].offset;
        k_balatro_ar_act<<<(B + 3) / 4, 128, 0, (gpuStream_t)stream>>>(
            (const float*)prog.output("dec_state"), (const act_t*)prog.output("enc_keys"),
            (const int*)prog.output("enc_counts"), cond_p, mask_dev, B, ep, act_dev, act_host, expl);
    }

    void value(const void* prog_p, const unsigned char* mask_dev, int B, const int* act_dev, float* V_dev,
               float* gap_dev, void* stream) const override {
        assert(mask_dev != NULL);
        const ad::Program& prog = *(const ad::Program*)prog_p;
        const float* cond_p = condition.group->dev_w + condition.group->specs[condition.id].offset;
        k_balatro_ar_value<<<(B + 3) / 4, 128, 0, (gpuStream_t)stream>>>(
            (const float*)prog.output("dec_state"), (const float*)prog.output("dec_v"), cond_p, mask_dev, act_dev,
            V_dev, gap_dev, B, bins.K, bins.R);
    }
};

}

std::unique_ptr<Encoder> make_balatro_encoder(ad::Module* parent, const PqnDims& m) {
    return std::make_unique<BalatroEncoder>(parent, m.D);
}

std::unique_ptr<Decoder> make_balatro_decoder(ad::Module* parent, const PqnDims& m) {
    return std::make_unique<BalatroDecoder>(parent, m);
}
