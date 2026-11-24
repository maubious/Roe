#ifndef JOKER_SIGNATURES_H
#define JOKER_SIGNATURES_H

#include <stdint.h>
#include "balatro_core.h"

typedef enum SigTrigger {
    SIG_TRIG_SCORED_CARD = 0, /* per scoring card */
    SIG_TRIG_HAND_PLAYED,     /* once per played hand */
    SIG_TRIG_HELD_CARD,       /* per held card */
    SIG_TRIG_ROUND_END,       /* economy phase */
    SIG_TRIG_DISCARD,         /* per discard action */
    SIG_TRIG_REROLL,          /* per shop reroll */
    SIG_TRIG_SKIP_PACK,       /* per skipped booster pack */
} SigTrigger;

typedef enum SigCond {
    SIG_COND_NONE = 0,
    SIG_COND_SUIT,        /* cond_value = suit (HEARTS=0..SPADES=3) */
    SIG_COND_RANK,        /* cond_value = rank 2..14 */
    SIG_COND_RANK_SET,    /* rank_mask bits */
    SIG_COND_HAND_TYPE,   /* cond_value = HandType */
    SIG_COND_ENHANCEMENT, /* cond_value = Enhancement */
    SIG_COND_FACE,        /* rank 11-13 */
    SIG_COND_LAST_HAND,   /* final hand of the blind */
    SIG_COND_NO_DISCARDS, /* 0 discards remaining */
    SIG_COND_MAX3,        /* <=3 cards played */
    SIG_COND_REPEAT_HAND, /* hand type already played this round */
} SigCond;

typedef enum SigScale {
    SIG_SCALE_NONE = 0,
    SIG_SCALE_JOKERS,      /* per owned joker */
    SIG_SCALE_UNCOMMON,    /* per uncommon-rarity joker */
    SIG_SCALE_DECK,        /* per card in deck+hand+discard */
    SIG_SCALE_DECK_LOST,   /* per card below starting count (40/52) */
    SIG_SCALE_DISCARD_LEFT,
    SIG_SCALE_DOLLARS,
    SIG_SCALE_DOLLARS_5,   /* per $5 held */
    SIG_SCALE_STONES,
    SIG_SCALE_STEELS,
    SIG_SCALE_NINES,       /* per 9 in deck+hand+discard */
    SIG_SCALE_SELL_TOTAL,  /* per $1 of other jokers' sell value */
    SIG_SCALE_PLANETS,     /* per planet used */
    SIG_SCALE_TAROTS,      /* per tarot used */
    SIG_SCALE_HAND_PLAYS,  /* per total plays of the current hand type */
    SIG_SCALE_SKIPS,       /* per skipped blind */
    SIG_SCALE_INTEREST,    /* per interest bracket */
    SIG_SCALE_FREE_SLOTS,  /* per empty joker slot */
} SigScale;

typedef enum SigRule {
    SIG_RULE_NONE = 0,
    SIG_RULE_FOUR_FINGERS, /* flushes/straights with 4 cards */
    SIG_RULE_SHORTCUT,     /* straights may skip ranks */
    SIG_RULE_SMEARED,      /* suits count as same color */
    SIG_RULE_PAREIDOLIA,   /* all cards count as face */
    SIG_RULE_SPLASH,       /* every played card scores */
} SigRule;

typedef struct JokerSignature {
    uint8_t trigger;
    uint8_t condition;
    uint8_t cond_value;   /* suit / rank / hand type / enhancement */
    uint16_t rank_mask;   /* SIG_COND_RANK_SET */
    int16_t chips;
    int16_t mult;
    uint16_t xmult_pct;   /* 100 = x1.0 */
    int16_t dollars;
    uint8_t scale;
    int8_t growth;
    uint8_t chance_pct;
    uint8_t retriggers;
    int8_t levels;
    int8_t hand_size;
    int8_t discards;
    int8_t hands;
    int8_t sell_growth;
    uint8_t rule;
    uint8_t opaque;
    uint8_t nondeterministic;
} JokerSignature;

static JokerSignature JOKER_SIGNATURES[CENTER_COUNT];
static const int joker_signatures_filled = [] {
    JokerSignature* t = JOKER_SIGNATURES;
    /* Per-scored-card, suit-conditioned */
    t[CENTER_J_GREEDY_JOKER]    = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=DIAMONDS, .mult=3};
    t[CENTER_J_LUSTY_JOKER]     = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=HEARTS, .mult=3};
    t[CENTER_J_WRATHFUL_JOKER]  = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=SPADES, .mult=3};
    t[CENTER_J_GLUTTENOUS_JOKER]= JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=CLUBS, .mult=3};
    t[CENTER_J_ARROWHEAD]       = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=SPADES, .chips=50};
    t[CENTER_J_ONYX_AGATE]      = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=CLUBS, .mult=7};
    t[CENTER_J_ROUGH_GEM]       = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=DIAMONDS, .dollars=1};
    t[CENTER_J_BLOODSTONE]      = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_SUIT, .cond_value=HEARTS, .xmult_pct=150, .chance_pct=50, .nondeterministic=1};

    /* Per-scored-card, rank-conditioned */
    t[CENTER_J_SCHOLAR]         = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK, .cond_value=14, .chips=20, .mult=4};
    t[CENTER_J_WALKIE_TALKIE]   = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK_SET, .rank_mask=(1u<<2)|(1u<<8), .chips=10, .mult=4}; /* 10,4 */
    t[CENTER_J_EVEN_STEVEN]     = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK_SET, .rank_mask=0x155, .mult=4}; /* 2,4,6,8,10 */
    t[CENTER_J_ODD_TODD]        = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK_SET, .rank_mask=0x10AA, .chips=31}; /* 3,5,7,9,A */
    t[CENTER_J_FIBONACCI]       = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK_SET, .rank_mask=0x104B, .mult=8}; /* 2,3,5,8,A */
    t[CENTER_J_TRIBOULET]       = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK_SET, .rank_mask=0xC00, .xmult_pct=200}; /* K,Q */
    t[CENTER_J_WEE]             = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK, .cond_value=2, .chips=8, .growth=8};
    t[CENTER_J_HACK]            = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_RANK_SET, .rank_mask=0xF, .retriggers=1}; /* 2-5 */
    t[CENTER_J_SCARY_FACE]      = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_FACE, .chips=30};
    t[CENTER_J_SMILEY]          = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_FACE, .mult=5};
    t[CENTER_J_SOCK_AND_BUSKIN] = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_FACE, .retriggers=1};
    t[CENTER_J_BUSINESS]        = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_FACE, .dollars=2, .chance_pct=50, .nondeterministic=1};
    t[CENTER_J_HIKER]           = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .chips=5}; /* permanent perma_bonus */
    t[CENTER_J_TICKET]          = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_ENHANCEMENT, .cond_value=ENHANCEMENT_GOLD, .dollars=4};

    /* Retriggers */
    t[CENTER_J_HANGING_CHAD]    = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .retriggers=2}; /* first card only */
    t[CENTER_J_DUSK]            = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .condition=SIG_COND_LAST_HAND, .retriggers=1};
    t[CENTER_J_SELZER]          = JokerSignature{.trigger=SIG_TRIG_SCORED_CARD, .retriggers=1};

    /* Held card */
    t[CENTER_J_BARON]           = JokerSignature{.trigger=SIG_TRIG_HELD_CARD, .condition=SIG_COND_RANK, .cond_value=13, .xmult_pct=150};
    t[CENTER_J_SHOOT_THE_MOON]  = JokerSignature{.trigger=SIG_TRIG_HELD_CARD, .condition=SIG_COND_RANK, .cond_value=12, .mult=13};
    t[CENTER_J_RESERVED_PARKING]= JokerSignature{.trigger=SIG_TRIG_HELD_CARD, .condition=SIG_COND_FACE, .dollars=1, .chance_pct=50, .nondeterministic=1};
    t[CENTER_J_RAISED_FIST]     = JokerSignature{.trigger=SIG_TRIG_HELD_CARD, .mult=11}; /* 2x lowest held rank, 4..22 */
    t[CENTER_J_MIME]            = JokerSignature{.trigger=SIG_TRIG_HELD_CARD, .retriggers=1};

    /* Flat / per-hand */
    t[CENTER_J_JOKER]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=4};
    t[CENTER_J_STUNTMAN]        = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chips=250, .hand_size=-2};
    t[CENTER_J_GROS_MICHEL]     = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=15}; /* 1/6 destroy */
    t[CENTER_J_CAVENDISH]       = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .xmult_pct=300}; /* 1/1000 destroy */
    t[CENTER_J_HALF]            = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_MAX3, .mult=20};
    t[CENTER_J_MYSTIC_SUMMIT]   = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_NO_DISCARDS, .mult=15};
    t[CENTER_J_ACROBAT]         = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_LAST_HAND, .xmult_pct=300};
    t[CENTER_J_CARD_SHARP]      = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_REPEAT_HAND, .xmult_pct=300};
    t[CENTER_J_PHOTOGRAPH]      = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_FACE, .xmult_pct=200}; /* first face only */
    t[CENTER_J_SPACE]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chance_pct=25, .levels=1, .nondeterministic=1};

    /* Hand-type-conditioned */
    t[CENTER_J_JOLLY]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=PAIR, .mult=8};
    t[CENTER_J_ZANY]            = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=THREE_OF_A_KIND, .mult=12};
    t[CENTER_J_MAD]             = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=TWO_PAIR, .mult=10};
    t[CENTER_J_CRAZY]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=STRAIGHT, .mult=12};
    t[CENTER_J_DROLL]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=FLUSH, .mult=10};
    t[CENTER_J_SLY]             = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=PAIR, .chips=50};
    t[CENTER_J_WILY]            = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=THREE_OF_A_KIND, .chips=100};
    t[CENTER_J_CLEVER]          = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=TWO_PAIR, .chips=80};
    t[CENTER_J_DEVIOUS]         = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=STRAIGHT, .chips=100};
    t[CENTER_J_CRAFTY]          = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=FLUSH, .chips=80};
    t[CENTER_J_DUO]             = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=PAIR, .xmult_pct=200};
    t[CENTER_J_TRIO]            = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=THREE_OF_A_KIND, .xmult_pct=300};
    t[CENTER_J_FAMILY]          = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=FOUR_OF_A_KIND, .xmult_pct=400};
    t[CENTER_J_ORDER]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=STRAIGHT, .xmult_pct=300};
    t[CENTER_J_TRIBE]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=FLUSH, .xmult_pct=200};

    /* State-scaled (flat trigger, magnitude per state unit) */
    t[CENTER_J_ABSTRACT]        = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=3, .scale=SIG_SCALE_JOKERS};
    t[CENTER_J_BANNER]          = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chips=30, .scale=SIG_SCALE_DISCARD_LEFT};
    t[CENTER_J_BLUE_JOKER]      = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chips=2, .scale=SIG_SCALE_DECK};
    t[CENTER_J_BULL]            = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chips=2, .scale=SIG_SCALE_DOLLARS};
    t[CENTER_J_BOOTSTRAPS]      = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=2, .scale=SIG_SCALE_DOLLARS_5};
    t[CENTER_J_EROSION]         = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=4, .scale=SIG_SCALE_DECK_LOST};
    t[CENTER_J_STONE]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chips=25, .scale=SIG_SCALE_STONES};
    t[CENTER_J_STEEL_JOKER]     = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .xmult_pct=120, .scale=SIG_SCALE_STEELS};
    t[CENTER_J_SUPERNOVA]       = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=1, .scale=SIG_SCALE_HAND_PLAYS};
    t[CENTER_J_FORTUNE_TELLER]  = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=1, .scale=SIG_SCALE_TAROTS};
    t[CENTER_J_SWASHBUCKLER]    = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=1, .scale=SIG_SCALE_SELL_TOTAL};
    t[CENTER_J_THROWBACK]       = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .xmult_pct=125, .scale=SIG_SCALE_SKIPS};
    t[CENTER_J_STENCIL]         = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .xmult_pct=200, .scale=SIG_SCALE_FREE_SLOTS};

    /* Stateful growth (magnitude in state[0], listed = start, growth = per trigger) */
    t[CENTER_J_GREEN_JOKER]     = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=1, .growth=1}; /* -1 per discard */
    t[CENTER_J_RIDE_THE_BUS]    = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=1, .growth=1}; /* reset on face */
    t[CENTER_J_TROUSERS]        = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=TWO_PAIR, .mult=2, .growth=2};
    t[CENTER_J_SQUARE]          = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chips=4, .growth=4}; /* 4-card hands */
    t[CENTER_J_RUNNER]          = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .condition=SIG_COND_HAND_TYPE, .cond_value=STRAIGHT, .chips=15, .growth=15};
    t[CENTER_J_FLASH]           = JokerSignature{.trigger=SIG_TRIG_REROLL, .mult=2, .growth=2};
    t[CENTER_J_RED_CARD]        = JokerSignature{.trigger=SIG_TRIG_SKIP_PACK, .mult=3, .growth=3};
    t[CENTER_J_POPCORN]         = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .mult=20, .growth=-4};
    t[CENTER_J_ICE_CREAM]       = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .chips=100, .growth=-5};
    t[CENTER_J_RAMEN]           = JokerSignature{.trigger=SIG_TRIG_HAND_PLAYED, .xmult_pct=200, .growth=-1}; /* decays per discard */

    /* Economy (round end) */
    t[CENTER_J_GOLDEN]          = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .dollars=4};
    t[CENTER_J_ROCKET]          = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .dollars=1, .growth=2};
    t[CENTER_J_CLOUD_9]         = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .dollars=1, .scale=SIG_SCALE_NINES};
    t[CENTER_J_DELAYED_GRAT]    = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .dollars=2, .scale=SIG_SCALE_DISCARD_LEFT}; /* only if none used */
    t[CENTER_J_SATELLITE]       = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .dollars=1, .scale=SIG_SCALE_PLANETS};
    t[CENTER_J_TO_THE_MOON]     = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .dollars=1, .scale=SIG_SCALE_INTEREST};
    t[CENTER_J_EGG]             = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .sell_growth=3};
    t[CENTER_J_GIFT]            = JokerSignature{.trigger=SIG_TRIG_ROUND_END, .sell_growth=1}; /* all cards */

    /* Discard-triggered */
    t[CENTER_J_BURNT]           = JokerSignature{.trigger=SIG_TRIG_DISCARD, .levels=1}; /* first discard only */
    t[CENTER_J_TRADING]         = JokerSignature{.trigger=SIG_TRIG_DISCARD, .dollars=3}; /* first single discard, destroys card */
    t[CENTER_J_FACELESS]        = JokerSignature{.trigger=SIG_TRIG_DISCARD, .condition=SIG_COND_FACE, .dollars=5}; /* >=3 faces */
    t[CENTER_J_HIT_THE_ROAD]    = JokerSignature{.trigger=SIG_TRIG_DISCARD, .condition=SIG_COND_RANK, .cond_value=11, .xmult_pct=150}; /* +0.5x per J */

    /* Logistics */
    t[CENTER_J_JUGGLER]         = JokerSignature{.hand_size=1};
    t[CENTER_J_MERRY_ANDY]      = JokerSignature{.hand_size=-1, .discards=3};
    t[CENTER_J_DRUNKARD]        = JokerSignature{.discards=1};
    t[CENTER_J_TROUBADOUR]      = JokerSignature{.hand_size=2, .hands=-1};
    t[CENTER_J_BURGLAR]         = JokerSignature{.hands=3};
    t[CENTER_J_TURTLE_BEAN]     = JokerSignature{.growth=-1, .hand_size=5};

    /* Hand rules */
    t[CENTER_J_FOUR_FINGERS]    = JokerSignature{.rule=SIG_RULE_FOUR_FINGERS};
    t[CENTER_J_SHORTCUT]        = JokerSignature{.rule=SIG_RULE_SHORTCUT};
    t[CENTER_J_SMEARED]         = JokerSignature{.rule=SIG_RULE_SMEARED};
    t[CENTER_J_PAREIDOLIA]      = JokerSignature{.rule=SIG_RULE_PAREIDOLIA};
    t[CENTER_J_SPLASH]          = JokerSignature{.rule=SIG_RULE_SPLASH};

    /* Opaque: build-dependent or complex */
    t[CENTER_J_8_BALL]          = JokerSignature{.opaque=1}; /* 25% tarot on 8 */
    t[CENTER_J_ANCIENT]         = JokerSignature{.opaque=1}; /* x1.5 rotating suit */
    t[CENTER_J_ASTRONOMER]      = JokerSignature{.opaque=1}; /* free planets */
    t[CENTER_J_BASEBALL]        = JokerSignature{.opaque=1}; /* x1.5 per uncommon */
    t[CENTER_J_BLACKBOARD]      = JokerSignature{.opaque=1}; /* x3 all held black */
    t[CENTER_J_BLUEPRINT]       = JokerSignature{.opaque=1}; /* copies right joker */
    t[CENTER_J_BRAINSTORM]      = JokerSignature{.opaque=1}; /* copies leftmost joker */
    t[CENTER_J_CAINO]           = JokerSignature{.opaque=1}; /* +1x per face destroyed */
    t[CENTER_J_CAMPFIRE]        = JokerSignature{.opaque=1}; /* +0.5x per sold, resets at boss */
    t[CENTER_J_CARTOMANCER]     = JokerSignature{.opaque=1}; /* tarot per round */
    t[CENTER_J_CASTLE]          = JokerSignature{.opaque=1}; /* +3 chips per suited discard */
    t[CENTER_J_CEREMONIAL]      = JokerSignature{.opaque=1}; /* destroys right joker */
    t[CENTER_J_CERTIFICATE]     = JokerSignature{.opaque=1}; /* card per round */
    t[CENTER_J_CHAOS]           = JokerSignature{.opaque=1}; /* free rerolls */
    t[CENTER_J_CHICOT]          = JokerSignature{.opaque=1}; /* disables boss */
    t[CENTER_J_CONSTELLATION]   = JokerSignature{.opaque=1}; /* +0.1x per planet */
    t[CENTER_J_CREDIT_CARD]     = JokerSignature{.opaque=1}; /* -$20 floor */
    t[CENTER_J_DIET_COLA]       = JokerSignature{.opaque=1}; /* sell: double tag */
    t[CENTER_J_DNA]             = JokerSignature{.opaque=1}; /* copy first single card */
    t[CENTER_J_DRIVERS_LICENSE] = JokerSignature{.opaque=1}; /* x3 at 16 enhanced */
    t[CENTER_J_FLOWER_POT]      = JokerSignature{.opaque=1}; /* x3 all suits */
    t[CENTER_J_GLASS]           = JokerSignature{.opaque=1}; /* +0.75x per glass */
    t[CENTER_J_HALLUCINATION]   = JokerSignature{.opaque=1}; /* tarot on pack open */
    t[CENTER_J_HOLOGRAM]        = JokerSignature{.opaque=1}; /* +0.25x per card added */
    t[CENTER_J_IDOL]            = JokerSignature{.opaque=1}; /* copies another idol */
    t[CENTER_J_INVISIBLE]       = JokerSignature{.opaque=1}; /* sell: duplicate */
    t[CENTER_J_LOYALTY_CARD]    = JokerSignature{.opaque=1}; /* x4 every 5th hand */
    t[CENTER_J_LUCHADOR]        = JokerSignature{.opaque=1}; /* sell: disable boss */
    t[CENTER_J_LUCKY_CAT]       = JokerSignature{.opaque=1}; /* +0.25x per lucky proc */
    t[CENTER_J_MADNESS]         = JokerSignature{.opaque=1}; /* +0.5x per blind, destroys */
    t[CENTER_J_MAIL]            = JokerSignature{.opaque=1}; /* $5 per rank discard */
    t[CENTER_J_MARBLE]          = JokerSignature{.opaque=1}; /* stone per round */
    t[CENTER_J_MATADOR]         = JokerSignature{.opaque=1}; /* $8 per boss debuff */
    t[CENTER_J_MIDAS_MASK]      = JokerSignature{.opaque=1}; /* faces become gold */
    t[CENTER_J_MISPRINT]        = JokerSignature{.opaque=1}; /* random +0..23 mult */
    t[CENTER_J_MR_BONES]        = JokerSignature{.opaque=1}; /* survive at 25% */
    t[CENTER_J_OBELISK]         = JokerSignature{.opaque=1}; /* +0.2x per other hand */
    t[CENTER_J_OOPS]            = JokerSignature{.opaque=1}; /* 2x probabilities */
    t[CENTER_J_PERKEO]          = JokerSignature{.opaque=1}; /* negative consumable copy */
    t[CENTER_J_RIFF_RAFF]       = JokerSignature{.opaque=1}; /* 2 commons per round */
    t[CENTER_J_RING_MASTER]     = JokerSignature{.opaque=1}; /* showman rerolls */
    t[CENTER_J_SEANCE]          = JokerSignature{.opaque=1}; /* spectral per straight flush */
    t[CENTER_J_SEEING_DOUBLE]   = JokerSignature{.opaque=1}; /* x2 club+other */
    t[CENTER_J_SIXTH_SENSE]     = JokerSignature{.opaque=1}; /* spectral per 6 */
    t[CENTER_J_SUPERPOSITION]   = JokerSignature{.opaque=1}; /* tarot per A+straight */
    t[CENTER_J_TODO_LIST]       = JokerSignature{.opaque=1}; /* $4 per target hand */
    t[CENTER_J_VAGABOND]        = JokerSignature{.opaque=1}; /* tarot when <=$4 */
    t[CENTER_J_VAMPIRE]         = JokerSignature{.opaque=1}; /* eats enhancements */
    t[CENTER_J_YORICK]          = JokerSignature{.opaque=1}; /* +1x per 23 discards */
    return 1;
}();

#endif
