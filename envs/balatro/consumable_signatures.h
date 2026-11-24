#ifndef CONSUMABLE_SIGNATURES_H
#define CONSUMABLE_SIGNATURES_H

#include <stdint.h>

#include "balatro_core.h"

typedef enum ConsumableKind {
    CONS_NONE,
    CONS_PLANET,
    CONS_BLACK_HOLE,
    CONS_TARGET,
    CONS_SPAWN_POOL,
    CONS_FOOL,
    CONS_HERMIT,
    CONS_TEMPERANCE,
    CONS_JOKER_EDITION,
    CONS_AURA,
    CONS_HANGED_MAN,
    CONS_DEATH,
    CONS_JUDGEMENT,
    CONS_JOKER_RARITY,
    CONS_SIGIL,
    CONS_OUIJA,
    CONS_IMMOLATE,
    CONS_ANKH,
    CONS_SPECTRAL_SPAWN,
    CONS_CRYPTID,
} ConsumableKind;

typedef enum ConsumableUseRule {
    CONSUMABLE_USE_ALWAYS,
    CONSUMABLE_USE_HAND_GT_ONE,
    CONSUMABLE_USE_JOKER_ROOM,
    CONSUMABLE_USE_JOKER_PRESENT_AND_ROOM,
    CONSUMABLE_USE_EDITIONLESS_JOKER,
    CONSUMABLE_USE_ACTIVE_EDITIONLESS_JOKER,
    CONSUMABLE_USE_LAST_TAROT,
} ConsumableUseRule;

typedef enum ConsumableTargetFilter {
    CONSUMABLE_TARGET_ALL_HAND,
    CONSUMABLE_TARGET_EDITIONLESS,
} ConsumableTargetFilter;

typedef enum ConsumableJokerEffect {
    JOKER_ROLL_EDITION,
    JOKER_NEGATIVE_SHRINK_HAND,
    JOKER_POLYCHROME_DESTROY,
} ConsumableJokerEffect;

typedef struct ConsumableSignature {
    uint8_t kind;
    uint8_t use_rule;
    uint8_t target_effect;
    uint8_t target_value;
    uint8_t target_min;
    uint8_t target_max;
    uint8_t target_filter;
    uint8_t planet_hand;
    uint8_t spawn_set;
    uint8_t spawn_count;
    uint8_t spectral_ranks;
    uint8_t joker_effect;
    uint8_t chance_percent;
    uint8_t rarity;
    uint8_t legendary;
    uint8_t reset_dollars;
    const char *stream;
} ConsumableSignature;

static ConsumableSignature CONSUMABLE_SIGNATURES[CENTER_COUNT];
static const int consumable_signatures_filled = [] {
    ConsumableSignature* t = CONSUMABLE_SIGNATURES;
    t[CENTER_C_MERCURY] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = PAIR,
    };
    t[CENTER_C_VENUS] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = THREE_OF_A_KIND,
    };
    t[CENTER_C_EARTH] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = FULL_HOUSE,
    };
    t[CENTER_C_MARS] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = FOUR_OF_A_KIND,
    };
    t[CENTER_C_JUPITER] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = FLUSH,
    };
    t[CENTER_C_SATURN] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = STRAIGHT,
    };
    t[CENTER_C_URANUS] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = TWO_PAIR,
    };
    t[CENTER_C_NEPTUNE] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = STRAIGHT_FLUSH,
    };
    t[CENTER_C_PLUTO] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = HIGH_CARD,
    };
    t[CENTER_C_PLANET_X] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = FIVE_OF_A_KIND,
    };
    t[CENTER_C_CERES] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = FLUSH_HOUSE,
    };
    t[CENTER_C_ERIS] = ConsumableSignature{
        .kind = CONS_PLANET,
        .planet_hand = FLUSH_FIVE,
    };
    t[CENTER_C_BLACK_HOLE] = ConsumableSignature{
        .kind = CONS_BLACK_HOLE,
    };

    t[CENTER_C_FOOL] = ConsumableSignature{
        .kind = CONS_FOOL,
        .use_rule = CONSUMABLE_USE_LAST_TAROT,
    };
    t[CENTER_C_MAGICIAN] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_LUCKY,
        .target_min = 1,
        .target_max = 2,
    };
    t[CENTER_C_HIGH_PRIESTESS] = ConsumableSignature{
        .kind = CONS_SPAWN_POOL,
        .spawn_set = SET_PLANET,
        .spawn_count = 2,
        .stream = "pri",
    };
    t[CENTER_C_EMPRESS] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_MULT,
        .target_min = 1,
        .target_max = 2,
    };
    t[CENTER_C_EMPEROR] = ConsumableSignature{
        .kind = CONS_SPAWN_POOL,
        .spawn_set = SET_TAROT,
        .spawn_count = 2,
        .stream = "emp",
    };
    t[CENTER_C_HEIROPHANT] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_BONUS,
        .target_min = 1,
        .target_max = 2,
    };
    t[CENTER_C_LOVERS] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_WILD,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_CHARIOT] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_STEEL,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_JUSTICE] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_GLASS,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_HERMIT] = ConsumableSignature{
        .kind = CONS_HERMIT,
    };
    t[CENTER_C_WHEEL_OF_FORTUNE] = ConsumableSignature{
        .kind = CONS_JOKER_EDITION,
        .use_rule = CONSUMABLE_USE_ACTIVE_EDITIONLESS_JOKER,
        .joker_effect = JOKER_ROLL_EDITION,
        .chance_percent = 25,
        .stream = "wheel_of_fortune",
    };
    t[CENTER_C_STRENGTH] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_RANK_UP,
        .target_min = 1,
        .target_max = 2,
    };
    t[CENTER_C_HANGED_MAN] = ConsumableSignature{
        .kind = CONS_HANGED_MAN,
        .target_min = 1,
        .target_max = 2,
    };
    t[CENTER_C_DEATH] = ConsumableSignature{
        .kind = CONS_DEATH,
        .target_min = 2,
        .target_max = 2,
    };
    t[CENTER_C_TEMPERANCE] = ConsumableSignature{
        .kind = CONS_TEMPERANCE,
    };
    t[CENTER_C_DEVIL] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_GOLD,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_TOWER] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_ENHANCEMENT,
        .target_value = ENHANCEMENT_STONE,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_STAR] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SUIT,
        .target_value = DIAMONDS,
        .target_min = 1,
        .target_max = 3,
    };
    t[CENTER_C_MOON] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SUIT,
        .target_value = CLUBS,
        .target_min = 1,
        .target_max = 3,
    };
    t[CENTER_C_SUN] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SUIT,
        .target_value = HEARTS,
        .target_min = 1,
        .target_max = 3,
    };
    t[CENTER_C_JUDGEMENT] = ConsumableSignature{
        .kind = CONS_JUDGEMENT,
        .use_rule = CONSUMABLE_USE_JOKER_ROOM,
        .stream = "jud",
    };
    t[CENTER_C_WORLD] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SUIT,
        .target_value = SPADES,
        .target_min = 1,
        .target_max = 3,
    };

    t[CENTER_C_FAMILIAR] = ConsumableSignature{
        .kind = CONS_SPECTRAL_SPAWN,
        .use_rule = CONSUMABLE_USE_HAND_GT_ONE,
        .spawn_count = 3,
        .spectral_ranks = 1,
        .stream = "familiar_create",
    };
    t[CENTER_C_GRIM] = ConsumableSignature{
        .kind = CONS_SPECTRAL_SPAWN,
        .use_rule = CONSUMABLE_USE_HAND_GT_ONE,
        .spawn_count = 2,
        .spectral_ranks = 2,
        .stream = "grim_create",
    };
    t[CENTER_C_INCANTATION] = ConsumableSignature{
        .kind = CONS_SPECTRAL_SPAWN,
        .use_rule = CONSUMABLE_USE_HAND_GT_ONE,
        .spawn_count = 4,
        .spectral_ranks = 3,
        .stream = "incantation_create",
    };
    t[CENTER_C_TALISMAN] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SEAL,
        .target_value = SEAL_GOLD,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_AURA] = ConsumableSignature{
        .kind = CONS_AURA,
        .target_min = 1,
        .target_max = 1,
        .target_filter = CONSUMABLE_TARGET_EDITIONLESS,
        .stream = "aura",
    };
    t[CENTER_C_WRAITH] = ConsumableSignature{
        .kind = CONS_JOKER_RARITY,
        .use_rule = CONSUMABLE_USE_JOKER_ROOM,
        .rarity = 3,
        .reset_dollars = 1,
        .stream = "wra",
    };
    t[CENTER_C_SIGIL] = ConsumableSignature{
        .kind = CONS_SIGIL,
        .use_rule = CONSUMABLE_USE_HAND_GT_ONE,
        .stream = "sigil",
    };
    t[CENTER_C_OUIJA] = ConsumableSignature{
        .kind = CONS_OUIJA,
        .use_rule = CONSUMABLE_USE_HAND_GT_ONE,
        .stream = "ouija",
    };
    t[CENTER_C_ECTOPLASM] = ConsumableSignature{
        .kind = CONS_JOKER_EDITION,
        .use_rule = CONSUMABLE_USE_EDITIONLESS_JOKER,
        .joker_effect = JOKER_NEGATIVE_SHRINK_HAND,
        .stream = "ectoplasm",
    };
    t[CENTER_C_IMMOLATE] = ConsumableSignature{
        .kind = CONS_IMMOLATE,
        .use_rule = CONSUMABLE_USE_HAND_GT_ONE,
        .stream = "immolate",
    };
    t[CENTER_C_ANKH] = ConsumableSignature{
        .kind = CONS_ANKH,
        .use_rule = CONSUMABLE_USE_JOKER_PRESENT_AND_ROOM,
        .stream = "ankh_choice",
    };
    t[CENTER_C_DEJA_VU] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SEAL,
        .target_value = SEAL_RED,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_HEX] = ConsumableSignature{
        .kind = CONS_JOKER_EDITION,
        .use_rule = CONSUMABLE_USE_EDITIONLESS_JOKER,
        .joker_effect = JOKER_POLYCHROME_DESTROY,
        .stream = "hex",
    };
    t[CENTER_C_TRANCE] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SEAL,
        .target_value = SEAL_BLUE,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_MEDIUM] = ConsumableSignature{
        .kind = CONS_TARGET,
        .target_effect = TARGET_SEAL,
        .target_value = SEAL_PURPLE,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_CRYPTID] = ConsumableSignature{
        .kind = CONS_CRYPTID,
        .target_min = 1,
        .target_max = 1,
    };
    t[CENTER_C_SOUL] = ConsumableSignature{
        .kind = CONS_JOKER_RARITY,
        .use_rule = CONSUMABLE_USE_JOKER_ROOM,
        .rarity = 4,
        .legendary = 1,
        .stream = "sou",
    };
    return 1;
}();

#endif
