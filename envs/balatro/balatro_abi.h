// balatro_abi.h — shared observation/mask/action layout constants and helpers
// between envs/balatro/balatro.h (CPU plugin) and src/codecs/balatro.cu (GPU codec).
#pragma once

#include "balatro_core.h"

#define POLICY_PRIMARY_COUNT 64
#define POLICY_PRIMARY_BYTES 8
#define POLICY_SELECTION_ENTRIES (2 + MAX_CONSUMABLES + MAX_PACK_CARDS + MAX_SHOP_MAIN)
#define POLICY_SELECTION_BYTES 18
#define POLICY_PRIMARY_OFFSET ACTION_TYPE_COUNT
#define POLICY_SELECTION_OFFSET (POLICY_PRIMARY_OFFSET + POLICY_PRIMARY_BYTES * ACTION_TYPE_COUNT)
#define POLICY_SELECTION_SIZE (POLICY_SELECTION_OFFSET + POLICY_SELECTION_ENTRIES * POLICY_SELECTION_BYTES)
#define POLICY_ORDER_META_OFFSET POLICY_SELECTION_SIZE
#define POLICY_ORDER_META_BYTES 4
#define POLICY_ORDER_HAND_COUNT_OFFSET POLICY_ORDER_META_OFFSET
#define POLICY_ORDER_JOKER_COUNT_OFFSET (POLICY_ORDER_META_OFFSET + 1)
#define POLICY_ORDER_ENABLED_OFFSET (POLICY_ORDER_META_OFFSET + 2)
#define POLICY_MASK_SIZE (POLICY_ORDER_META_OFFSET + POLICY_ORDER_META_BYTES)

#define BASE_ACTION_HEADS 8
#define ORDER_HAND_OFFSET BASE_ACTION_HEADS
#define ORDER_JOKER_OFFSET (ORDER_HAND_OFFSET + MAX_HAND)
#define ACTION_STORAGE_SIZE (ORDER_JOKER_OFFSET + MAX_JOKERS)

#define AR_EMBED_DIM 32
#define DECODER_HEADS 29
#define COMMAND_CHANNELS (DECODER_HEADS * AR_EMBED_DIM)
#define FMOD_OFFSET (COMMAND_CHANNELS + 15 * AR_EMBED_DIM)
#define DECODER_STATE (FMOD_OFFSET + 3 * AR_EMBED_DIM)
#define DECODER_CATEGORIES (ACTION_TYPE_COUNT + 6)
#define ROLE_OFFSET (DECODER_CATEGORIES * AR_EMBED_DIM)
#define ROLE_SIZE (ACTION_STORAGE_SIZE * AR_EMBED_DIM)
#define ACC_OFFSET (ROLE_OFFSET + ROLE_SIZE)
#define ACC_SIZE (AR_EMBED_DIM * AR_EMBED_DIM)
#define ACTION_OFFSET (ACC_OFFSET + ACC_SIZE)
#define ACTION_SIZE (AR_EMBED_DIM * AR_EMBED_DIM)
#define AR_CONDITION_SIZE (ACTION_OFFSET + ACTION_SIZE)

#define BA_KEY_CAP \
    (MAX_HAND + MAX_JOKERS + MAX_CONSUMABLES + MAX_SHOP_MAIN + MAX_SHOP_VOUCHERS + MAX_SHOP_BOOSTERS + MAX_PACK_CARDS)
#define BA_POOL_SECTIONS 7
#define BA_TOKEN_DIM 32
#define BA_KEY_DIM 64
#define BA_RAW_DIM 32
#define BA_ENC_TOTAL 2211

#if defined(__HIPCC__) || defined(__CUDACC__)
#define BA_INLINE __host__ __device__ __forceinline__
#else
#define BA_INLINE static inline
#endif

BA_INLINE int consumable_class(uint16_t center_id) {
    if (center_id == CENTER_C_HERMIT || center_id == CENTER_C_TEMPERANCE) return 1;
    if (center_id == CENTER_C_EMPEROR || center_id == CENTER_C_FOOL || center_id == CENTER_C_JUDGEMENT ||
        center_id == CENTER_C_HIGH_PRIESTESS || center_id == CENTER_C_WHEEL_OF_FORTUNE)
        return 2;
    if (center_id == CENTER_C_BLACK_HOLE || (center_id >= CENTER_C_MERCURY && center_id <= CENTER_C_PLUTO) ||
        center_id == CENTER_C_PLANET_X || center_id == CENTER_C_CERES || center_id == CENTER_C_ERIS)
        return 3;
    return 0;
}

BA_INLINE int policy_selection_entry(int type, int primary) {
    if (type == ACTION_PLAY_HAND) return primary == 0 ? 0 : -1;
    if (type == ACTION_DISCARD) return primary == 0 ? 1 : -1;
    if (type == ACTION_USE_CONSUMABLE) return primary >= 0 && primary < MAX_CONSUMABLES ? 2 + primary : -1;
    if (type == ACTION_PICK_PACK_CARD)
        return primary >= 0 && primary < MAX_PACK_CARDS ? 2 + MAX_CONSUMABLES + primary : -1;
    if (type == ACTION_BUY_AND_USE)
        return primary >= 0 && primary < MAX_SHOP_MAIN ? 2 + MAX_CONSUMABLES + MAX_PACK_CARDS + primary : -1;
    return -1;
}

BA_INLINE int ba_primary_zone(int type) {
    switch (type) {
    case ACTION_BUY_CARD:
    case ACTION_BUY_AND_USE: return ZONE_SHOP_MAIN;
    case ACTION_SELL_JOKER:
    case ACTION_SWAP_JOKERS_LEFT:
    case ACTION_SWAP_JOKERS_RIGHT: return ZONE_JOKER;
    case ACTION_SELL_CONSUMABLE:
    case ACTION_USE_CONSUMABLE: return ZONE_CONSUMABLE;
    case ACTION_REDEEM_VOUCHER: return ZONE_SHOP_VOUCHER;
    case ACTION_OPEN_BOOSTER: return ZONE_SHOP_BOOSTER;
    case ACTION_PICK_PACK_CARD: return ZONE_PACK_CARD;
    case ACTION_SWAP_HAND_LEFT:
    case ACTION_SWAP_HAND_RIGHT: return ZONE_HAND;
    default: return -1;
    }
}

#undef BA_INLINE
