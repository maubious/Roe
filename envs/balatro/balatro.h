// Balatro — packed-byte observation and autoregressive action space.
#pragma once

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "env.h"
#include "balatro_abi.h"
#include "balatro_core.c"

#define ENV_OBS_RAW 1
#define ENV_OBS_SIZE ((int)sizeof(Observation))
#define ENV_NUM_ACTIONS ACTION_TYPE_COUNT
#define ENV_ACTION_DIM ACTION_STORAGE_SIZE
#define ENV_MASK_BYTES POLICY_MASK_SIZE
#define ENV_STOCHASTIC 1

#define BA_MAX_DECKS 64

#ifdef ROE_RAYLIB
typedef struct Client Client;
#endif

typedef struct Env {
    EnvIO io;
    EpisodeLog log;
    State state;
    LegalMasks legal;
    BalConfig bal;
    uint8_t decks[BA_MAX_DECKS], stakes[BA_MAX_DECKS];
    int num_decks, num_stakes;
    int max_steps;
    float invalid_reward;
    uint8_t reorder_actions;
    int steps, invalid;
    double ret;
    float peak_hand_log10;
    int ep_tarot_used, ep_planet_used, ep_spectral_used, ep_celestial_packs;
    int ep_reorder_hand, ep_reorder_joker;
    int ep_hands[HAND_COUNT];
#ifdef BA_DIAG
    double dg[16];
    double dg_natural;
    uint64_t dg_best_sub;
    int dg_kill;
#endif
    unsigned int rng;
#ifdef ROE_RAYLIB
    Client* client;
#endif
} Env;

// ------------------------------------------------------------- config

static const uint8_t BA_ALL_DECKS[15] = {
    CENTER_B_RED,    CENTER_B_BLUE,      CENTER_B_YELLOW,  CENTER_B_GREEN,    CENTER_B_BLACK,
    CENTER_B_MAGIC,  CENTER_B_NEBULA,    CENTER_B_GHOST,   CENTER_B_ABANDONED, CENTER_B_CHECKERED,
    CENTER_B_ZODIAC, CENTER_B_PAINTED,   CENTER_B_ANAGLYPH, CENTER_B_PLASMA,  CENTER_B_ERRATIC};

static const struct {
    const char* name;
    uint8_t id;
} BA_DECK_NAMES[16] = {
    {"red", CENTER_B_RED},         {"blue", CENTER_B_BLUE},           {"yellow", CENTER_B_YELLOW},
    {"green", CENTER_B_GREEN},     {"black", CENTER_B_BLACK},         {"magic", CENTER_B_MAGIC},
    {"nebula", CENTER_B_NEBULA},   {"ghost", CENTER_B_GHOST},         {"abandoned", CENTER_B_ABANDONED},
    {"checkered", CENTER_B_CHECKERED}, {"zodiac", CENTER_B_ZODIAC},   {"painted", CENTER_B_PAINTED},
    {"anaglyph", CENTER_B_ANAGLYPH}, {"plasma", CENTER_B_PLASMA},     {"erratic", CENTER_B_ERRATIC},
    {"challenge", CENTER_B_CHALLENGE},
};

static const char* const BA_STAKE_NAMES[8] = {"white", "red",    "green",  "black",
                                              "blue",  "purple", "orange", "gold"};

static void ba_die(const char* key, const char* tok) {
    fprintf(stderr, "balatro: bad %s entry '%s'\n", key, tok);
    exit(1);
}

static int ba_parse_list(const char* s, int stakes, uint8_t* out, const char* key) {
    int n = 0;
    char buf[CFG_VAL];
    snprintf(buf, sizeof(buf), "%s", s);
    for (char* tok = strtok(buf, ", \t'\""); tok; tok = strtok(NULL, ", \t'\"")) {
        int len = (int)strlen(tok);
        const char* suffix = stakes ? "_stake" : "_deck";
        int sl = (int)strlen(suffix);
        if (len > sl && strcasecmp(tok + len - sl, suffix) == 0) tok[len - sl] = 0;
        int all = !strcasecmp(tok, "all") || !strcasecmp(tok, "random") || !strcasecmp(tok, "any") ||
                  !strcmp(tok, "-1") || !strcmp(tok, "255");
        if (all) {
            if (stakes)
                for (int k = 1; k <= 8 && n < BA_MAX_DECKS; k++) out[n++] = (uint8_t)k;
            else
                for (int k = 0; k < 15 && n < BA_MAX_DECKS; k++) out[n++] = BA_ALL_DECKS[k];
            continue;
        }
        int id = -1;
        if (stakes) {
            for (int k = 0; k < 8; k++)
                if (!strcasecmp(tok, BA_STAKE_NAMES[k])) id = k + 1;
        } else {
            for (int k = 0; k < 16; k++)
                if (!strcasecmp(tok, BA_DECK_NAMES[k].name)) id = BA_DECK_NAMES[k].id;
        }
        if (id < 0) {
            char* end;
            long v = strtol(tok, &end, 10);
            if (end == tok || *end) ba_die(key, tok);
            id = (int)v;
            if (stakes ? (id < 1 || id > 8) : (id < 0 || id > 16)) ba_die(key, tok);
        }
        if (n < BA_MAX_DECKS) out[n++] = (uint8_t)id;
    }
    if (!n) ba_die(key, s);
    return n;
}

// ------------------------------------------------------------- observation & grammar mask

static inline void ba_store_selection(unsigned char* mask, int entry, const SelectionContract* sel) {
    assert(sel && entry >= 0);
    if (!sel->valid) return;
    unsigned char* out = mask + POLICY_SELECTION_OFFSET + entry * POLICY_SELECTION_BYTES;
    out[0] = sel->minimum;
    out[1] = sel->maximum;
    memcpy(out + 2, &sel->allowed_hand, sizeof(uint64_t));
    memcpy(out + 10, &sel->required_hand, sizeof(uint64_t));
}

static void ba_observe(Env* e) {
    assert(e->io.obs_u8 != NULL);
    int err = observe(&e->state, (Observation*)e->io.obs_u8, &e->legal);
    assert(err == OK);
    (void)err;
    if (e->io.mask) {
        unsigned char* m = e->io.mask;
        memset(m, 0, POLICY_MASK_SIZE);
        for (int type = 0; type < ACTION_TYPE_COUNT; ++type) {
            if (type >= ACTION_SWAP_JOKERS_LEFT && type <= ACTION_SORT_HAND_SUIT) continue;
            uint64_t primaries = e->legal.primary[type];
            if (!primaries) continue;
            m[type] = 1;
            memcpy(m + POLICY_PRIMARY_OFFSET + type * POLICY_PRIMARY_BYTES, &primaries, sizeof(uint64_t));
        }
        int choices = 0;
        for (int type = 0; type < ACTION_TYPE_COUNT; ++type) choices += m[type];
        assert(choices > 0);
        ba_store_selection(m, policy_selection_entry(ACTION_PLAY_HAND, 0), &e->legal.play);
        ba_store_selection(m, policy_selection_entry(ACTION_DISCARD, 0), &e->legal.discard);
        for (int i = 0; i < MAX_CONSUMABLES; ++i)
            ba_store_selection(m, policy_selection_entry(ACTION_USE_CONSUMABLE, i), &e->legal.consumable[i]);
        for (int i = 0; i < MAX_SHOP_MAIN; ++i)
            ba_store_selection(m, policy_selection_entry(ACTION_BUY_AND_USE, i), &e->legal.shop[i]);
        for (int i = 0; i < MAX_PACK_CARDS; ++i)
            ba_store_selection(m, policy_selection_entry(ACTION_PICK_PACK_CARD, i), &e->legal.pack[i]);
        m[POLICY_ORDER_HAND_COUNT_OFFSET] = e->state.hand_count;
        m[POLICY_ORDER_JOKER_COUNT_OFFSET] = e->state.joker_count;
        m[POLICY_ORDER_ENABLED_OFFSET] =
            (unsigned char)(e->reorder_actions != 0 && e->state.phase != PHASE_ROUND_EVAL &&
                            e->state.phase != PHASE_GAME_OVER);
    }
}

// ------------------------------------------------------------- episode

static float ba_progress(const Env* e) {
    const State* s = &e->state;
    double done = s->ante > 0 ? s->ante - 1.0 : 0.0;
    double frac = 0.0;
    if ((s->phase == PHASE_SELECTING_HAND || s->phase == PHASE_GAME_OVER) && s->blind_chips > 0.0) {
        frac = s->chips / s->blind_chips;
        if (!(frac >= 0.0)) frac = 0.0;
        if (frac > 1.0) frac = 1.0;
    }
    double blind = s->blind_on_deck < 3 ? s->blind_on_deck : 3.0;
    return (float)(done + (blind + frac) / 3.0);
}

#ifdef BA_DIAG
#define BA_DIAG_N 12
#define ENV_STATS_N (25 + BA_DIAG_N)
#else
#define ENV_STATS_N 25
#endif
static const char* env_stat_names[ENV_STATS_N] = {
    "ante",          "win",           "ante8",          "hand_log10",      "invalid_frac",
    "trunc",         "dollars_end",   "jokers_end",     "hand_levels",     "deck_end",
    "cards/tarot",   "cards/planet",  "cards/spectral", "cards/celestial",
    "reord/hand",    "reord/joker",
    "hands/high",    "hands/pair",    "hands/2pair",    "hands/3kind",     "hands/str",
    "hands/flush",   "hands/full",    "hands/4kind",    "hands/rare",
#ifdef BA_DIAG
    "dg/plays",      "dg/best",       "dg/log10gap",    "dg/kill_avail",   "dg/kill_miss",
    "dg/last_miss",  "dg/reord_gain", "dg/steps",       "dg/scored",       "dg/scored_reord",
    "dg/disc_kill",  "dg/skipped",
#endif
};

#ifdef BA_DIAG
// Per-step decoder and play-subset diagnostics (eval only with -DBA_DIAG).
static int ba_diag_play(const Env* e, uint64_t chosen, double* score, int* cleared) {
    static thread_local State tmp;
    tmp = e->state;
    Action a;
    memset(&a, 0, sizeof(a));
    a.type = ACTION_PLAY_HAND;
    int n = 0;
    for (uint64_t m = chosen; m; m &= m - 1) a.selection[n++] = (uint8_t)__builtin_ctzll(m);
    a.selection_count = (uint8_t)n;
    StepResult r;
    memset(&r, 0, sizeof(r));
    if (apply_step(&tmp, &a, &e->legal, &r) != OK) return 0;
    *score = tmp.last_hand_score;
    *cleared = r.won || tmp.phase == PHASE_ROUND_EVAL;
    return 1;
}

static void ba_diag_step(Env* e, const Action* p) {
    const unsigned char* m = e->io.mask;
    e->dg[7] += 1;
    int type = p->type, scored = 1, reord = 0;
    int has_primary = (type >= ACTION_BUY_CARD && type <= ACTION_SWAP_HAND_RIGHT) || type == ACTION_BUY_AND_USE;
    if (has_primary && __builtin_popcountll(e->legal.primary[type]) > 1) scored++;
    const SelectionContract* sel = cached_selection(&e->legal, type, p->primary);
    if (sel && sel->valid) {
        int req_n = __builtin_popcountll(sel->required_hand), allow_n = __builtin_popcountll(sel->allowed_hand);
        int lo = sel->minimum > req_n ? sel->minimum : req_n, hi = sel->maximum < allow_n ? sel->maximum : allow_n;
        if (hi > 5) hi = 5;
        if (hi - lo + 1 > 1) scored++;
        uint64_t selected = 0, hand_bits = e->state.hand_count >= 64 ? ~0ULL : ((1ULL << e->state.hand_count) - 1);
        for (int pos = 0; pos < p->selection_count; ++pos) {
            uint64_t leg = sel->allowed_hand & ~selected & hand_bits, pending = sel->required_hand & ~selected;
            if (__builtin_popcountll(pending) > p->selection_count - pos - 1) leg &= pending;
            if (__builtin_popcountll(leg) > 1) scored++;
            selected |= 1ULL << p->selection[pos];
        }
    }
    if (m[POLICY_ORDER_ENABLED_OFFSET]) {
        int hn = m[POLICY_ORDER_HAND_COUNT_OFFSET], jn = m[POLICY_ORDER_JOKER_COUNT_OFFSET];
        reord = (hn > 1 ? hn - 1 : 0) + (jn > 1 ? jn - 1 : 0);
    }
    e->dg[8] += scored + reord;
    e->dg[9] += reord;

    e->dg_natural = -1.0;
    e->dg_best_sub = 0;
    e->dg_kill = 0;
    if (!e->legal.primary[ACTION_PLAY_HAND]) return;
    const SelectionContract* ps = cached_selection(&e->legal, ACTION_PLAY_HAND, 0);
    if (!ps || !ps->valid) return;
    uint64_t allowed = ps->allowed_hand, req = ps->required_hand;
    int na = __builtin_popcountll(allowed);
    if (na > 16) {
        e->dg[11] += 1;
        return;
    }
    int req_n = __builtin_popcountll(req);
    int lo = ps->minimum > req_n ? ps->minimum : req_n, hi = ps->maximum < 5 ? ps->maximum : 5;
    int bits[16], k = 0;
    for (uint64_t a = allowed; a; a &= a - 1) bits[k++] = __builtin_ctzll(a);
    double best = 0.0;
    int kill = 0;
    e->dg_best_sub = 0;
    e->dg_kill = 0;
    for (uint32_t s = 1; s < (1u << na); ++s) {
        int c = __builtin_popcount(s);
        if (c < lo || c > hi) continue;
        uint64_t sub = 0;
        for (int i = 0; i < na; ++i)
            if (s >> i & 1u) sub |= 1ULL << bits[i];
        if ((sub & req) != req) continue;
        double sc;
        int cl;
        if (!ba_diag_play(e, sub, &sc, &cl)) continue;
        if (sc > best || !e->dg_best_sub) best = sc, e->dg_best_sub = sub;
        kill |= cl;
    }
    e->dg_kill = kill;
    if (type == ACTION_DISCARD) {
        e->dg[10] += kill;
        return;
    }
    if (type != ACTION_PLAY_HAND) return;
    uint64_t chosen = 0;
    for (int i = 0; i < p->selection_count; ++i) chosen |= 1ULL << p->selection[i];
    double mine = 0.0;
    int mine_cl = 0;
    if (!ba_diag_play(e, chosen, &mine, &mine_cl)) return;
    e->dg[0] += 1;
    e->dg[1] += mine >= best * (1.0 - 1e-9);
    e->dg[2] += log10((best > 1.0 ? best : 1.0) / (mine > 1.0 ? mine : 1.0));
    e->dg[3] += kill;
    e->dg[4] += kill && !mine_cl;
    e->dg[5] += kill && !mine_cl && e->state.hands_left == 1;
    e->dg_natural = mine;
}
#endif

static void ba_end_episode(Env* e, int won, int trunc) {
    const State* s = &e->state;
    env_episode_end(&e->log, e->ret, e->steps, ba_progress(e));
    double hand_levels = 0.0;
    for (int i = 0; i < HAND_COUNT; ++i) hand_levels += (double)s->hand_levels[i];
    double deck_end = (double)(s->deck_count + s->hand_count + s->discard_count);
    double rare_hands = (double)(e->ep_hands[FLUSH_FIVE] + e->ep_hands[FLUSH_HOUSE] +
                                 e->ep_hands[FIVE_OF_A_KIND] + e->ep_hands[STRAIGHT_FLUSH]);
    double st[ENV_STATS_N] = {
        (double)s->ante,
        (double)won,
        (double)s->cleared_ante_8,
        (double)e->peak_hand_log10,
        e->steps ? e->invalid / (double)e->steps : 0.0,
        (double)trunc,
        (double)s->dollars,
        (double)s->joker_count,
        hand_levels,
        deck_end,
        (double)e->ep_tarot_used,
        (double)e->ep_planet_used,
        (double)e->ep_spectral_used,
        (double)e->ep_celestial_packs,
        (double)e->ep_reorder_hand,
        (double)e->ep_reorder_joker,
        (double)e->ep_hands[HIGH_CARD],
        (double)e->ep_hands[PAIR],
        (double)e->ep_hands[TWO_PAIR],
        (double)e->ep_hands[THREE_OF_A_KIND],
        (double)e->ep_hands[STRAIGHT],
        (double)e->ep_hands[FLUSH],
        (double)e->ep_hands[FULL_HOUSE],
        (double)e->ep_hands[FOUR_OF_A_KIND],
        rare_hands,
#ifdef BA_DIAG
        e->dg[0], e->dg[1], e->dg[2], e->dg[3], e->dg[4], e->dg[5],
        e->dg[6], e->dg[7], e->dg[8], e->dg[9], e->dg[10], e->dg[11],
#endif
    };
    env_episode_stats(&e->log, st, ENV_STATS_N);
}

void env_init(Env* e, const Config* cfg, uint32_t seed) {
    e->rng = seed ? seed : 1;
    default_config(&e->bal);
    e->num_decks = ba_parse_list(cfg_str(cfg, "env.deck"), 0, e->decks, "env.deck");
    e->num_stakes = ba_parse_list(cfg_str(cfg, "env.stake"), 1, e->stakes, "env.stake");
    int win_ante = cfg_int(cfg, "env.win_ante");
    e->bal.win_ante = (uint8_t)(win_ante < 1 ? 1 : win_ante > 255 ? 255 : win_ante);
    e->bal.fast_rng = cfg_num(cfg, "env.fast_rng") != 0;
    e->bal.shaped_reward = cfg_num(cfg, "env.shaped_reward") != 0;
    e->bal.joker_pct = cfg_float(cfg, "env.joker_pct");
    e->bal.progress_reward = cfg_float(cfg, "env.progress_reward");
    e->bal.blind_bonus = cfg_float(cfg, "env.blind_bonus");
    e->bal.ante_bonus = cfg_float(cfg, "env.ante_bonus");
    e->bal.ante_escalation = cfg_float(cfg, "env.ante_escalation");
    const BalConfig* b = &e->bal;
    assert(b->joker_pct >= 0 && b->progress_reward >= 0 && b->progress_reward <= 0.5f &&
           b->blind_bonus >= 0 && b->blind_bonus <= 0.5f && b->ante_bonus > 0 && b->ante_bonus <= 2.0f &&
           b->ante_escalation >= 1.0f && b->ante_escalation <= 2.0f);
    e->max_steps = cfg_int(cfg, "env.max_episode_steps");
    e->invalid_reward = cfg_float(cfg, "env.invalid_action_reward");
    e->reorder_actions = cfg_int(cfg, "env.reorder_actions") != 0;
}

void env_reset(Env* e) {
    e->bal.deck = e->decks[e->num_decks > 1 ? rand_r(&e->rng) % e->num_decks : 0];
    e->bal.stake = e->stakes[e->num_stakes > 1 ? rand_r(&e->rng) % e->num_stakes : 0];
    uint64_t seed = ((uint64_t)rand_r(&e->rng) << 32) | (uint64_t)rand_r(&e->rng);
    int err = init(&e->state, &e->bal, seed);
    assert(err == OK);
    (void)err;
    e->steps = e->invalid = 0;
    e->ret = 0.0;
    e->peak_hand_log10 = 0.0f;
    e->ep_tarot_used = e->ep_planet_used = e->ep_spectral_used = e->ep_celestial_packs = 0;
    e->ep_reorder_hand = e->ep_reorder_joker = 0;
    memset(e->ep_hands, 0, sizeof(e->ep_hands));
#ifdef BA_DIAG
    memset(e->dg, 0, sizeof(e->dg));
#endif
    ba_observe(e);
}

#ifdef ROE_RAYLIB
static void ba_score_anim_capture(Client* client, const State* state, const Action* action);
static void ba_score_anim_start(Client* client, const State* state);
static void ba_capture_consumable(Client* client, const State* state, const Action* action);
static void ba_start_consumable(Client* client, const State* state);
static void ba_client_stepped(Client* client);
#endif

void env_step(Env* e) {
    *e->io.done = 0;
    *e->io.trunc = 0;
    const int* act_in = e->io.action;
    Action policy;
    memset(&policy, 0, sizeof(policy));
    policy.type = (uint8_t)act_in[0];
    policy.primary = (uint8_t)act_in[1];
    policy.selection_count = (uint8_t)act_in[2];
    for (int i = 0; i < MAX_SELECTION; ++i) policy.selection[i] = (uint8_t)act_in[3 + i];

    const LegalMasks* legal = &e->legal;
    int legal_ok = 1;
    if (policy.type >= ACTION_TYPE_COUNT || policy.selection_count > MAX_SELECTION || !legal->primary[policy.type]) {
        legal_ok = 0;
    } else {
        int has_primary = (policy.type >= ACTION_BUY_CARD && policy.type <= ACTION_SWAP_HAND_RIGHT) ||
                          policy.type == ACTION_BUY_AND_USE;
        if (!has_primary) {
            policy.primary = 0;
        } else {
            uint64_t primary = legal->primary[policy.type];
            if (!primary) legal_ok = 0;
            else if (policy.primary >= 64 || !(primary & (UINT64_C(1) << policy.primary)))
                policy.primary = (uint8_t)__builtin_ctzll(primary);
        }
        if (legal_ok) {
            const SelectionContract* sel = cached_selection(legal, policy.type, policy.primary);
            if (!sel || !sel->valid) {
                policy.selection_count = 0;
            } else {
                uint8_t target = policy.selection_count;
                if (target < sel->minimum) target = sel->minimum;
                if (target > sel->maximum) target = sel->maximum;
                uint8_t req_count = (uint8_t)__builtin_popcountll(sel->required_hand);
                if (target < req_count) target = req_count;
                uint64_t chosen = 0;
                uint8_t ordered[MAX_SELECTION];
                uint8_t count = 0;
                for (uint8_t i = 0; i < policy.selection_count && count < target; ++i) {
                    uint8_t idx = policy.selection[i];
                    if (idx >= e->state.hand_count || idx >= MAX_HAND) continue;
                    uint64_t bit = UINT64_C(1) << idx;
                    if ((sel->allowed_hand & bit) && !(chosen & bit)) {
                        uint8_t rem_req = (uint8_t)__builtin_popcountll(sel->required_hand & ~chosen);
                        if (count + rem_req < target || (sel->required_hand & bit)) {
                            chosen |= bit;
                            ordered[count++] = idx;
                        }
                    }
                }
                uint64_t missing_req = sel->required_hand & ~chosen;
                while (count < target && missing_req) {
                    int idx = __builtin_ctzll(missing_req);
                    chosen |= UINT64_C(1) << idx;
                    missing_req &= missing_req - 1;
                    ordered[count++] = (uint8_t)idx;
                }
                uint64_t allowed = sel->allowed_hand & ~chosen;
                while (count < target && allowed) {
                    int idx = __builtin_ctzll(allowed);
                    chosen |= UINT64_C(1) << idx;
                    allowed &= allowed - 1;
                    ordered[count++] = (uint8_t)idx;
                }
                policy.selection_count = count;
                for (int i = 0; i < count; ++i) policy.selection[i] = ordered[i];
                if (policy.selection_count < sel->minimum || policy.selection_count > sel->maximum ||
                    (chosen & ~sel->allowed_hand) != 0 || (chosen & sel->required_hand) != sel->required_hand)
                    legal_ok = 0;
            }
        }
    }

#ifdef BA_DIAG
    if (legal_ok) ba_diag_step(e, &policy);
#ifdef BA_ORACLE
    // counterfactual: play the best-scoring subset whenever the agent plays, and take an available kill
    // instead of discarding
    if (legal_ok && e->dg_best_sub &&
        (policy.type == ACTION_PLAY_HAND || (policy.type == ACTION_DISCARD && e->dg_kill))) {
        policy.type = ACTION_PLAY_HAND;
        policy.primary = 0;
        int n = 0;
        for (uint64_t m = e->dg_best_sub; m; m &= m - 1) policy.selection[n++] = (uint8_t)__builtin_ctzll(m);
        policy.selection_count = (uint8_t)n;
    }
#endif
#endif

    if (legal_ok && e->reorder_actions && e->state.phase != PHASE_ROUND_EVAL && e->state.phase != PHASE_GAME_OVER &&
        (policy.type < ACTION_SWAP_JOKERS_LEFT || policy.type > ACTION_SORT_HAND_SUIT)) {
        int hand_count = e->state.hand_count;
        int joker_count = e->state.joker_count;
        int hand_order[MAX_HAND], joker_order[MAX_JOKERS];
        int hand_map[MAX_HAND], joker_map[MAX_JOKERS];
        bool hand_seen[MAX_HAND] = {0}, joker_seen[MAX_JOKERS] = {0};
        bool hand_identity = true, joker_identity = true;
        for (int i = 0; i < hand_count; ++i) {
            int old = act_in[ORDER_HAND_OFFSET + i];
            assert(old >= 0 && old < hand_count && !hand_seen[old]);
            hand_seen[old] = true;
            hand_order[i] = old;
            hand_map[old] = i;
            if (old != i) hand_identity = false;
        }
        for (int i = 0; i < joker_count; ++i) {
            int old = act_in[ORDER_JOKER_OFFSET + i];
            assert(old >= 0 && old < joker_count && !joker_seen[old]);
            joker_seen[old] = true;
            joker_order[i] = old;
            joker_map[old] = i;
            if (old != i) joker_identity = false;
        }
        if (!hand_identity) {
            e->ep_reorder_hand++;
            Card hand_copy[MAX_HAND];
            for (int i = 0; i < hand_count; ++i) hand_copy[i] = e->state.hand[hand_order[i]];
            memcpy(e->state.hand, hand_copy, sizeof(Card) * hand_count);
            for (int i = 0; i < policy.selection_count; ++i) policy.selection[i] = (uint8_t)hand_map[policy.selection[i]];
        }
        if (!joker_identity) {
            e->ep_reorder_joker++;
            Card joker_copy[MAX_JOKERS];
            for (int i = 0; i < joker_count; ++i) joker_copy[i] = e->state.jokers[joker_order[i]];
            memcpy(e->state.jokers, joker_copy, sizeof(Card) * joker_count);
            if (policy.type == ACTION_SELL_JOKER) policy.primary = (uint8_t)joker_map[policy.primary];
        }
    }

    int used_consumable_set = -1;
    int opened_celestial = 0;
    if (legal_ok) {
        if (policy.type == ACTION_OPEN_BOOSTER) {
            uint16_t center = e->state.shop_boosters[policy.primary].center_id;
            if (center >= CENTER_P_CELESTIAL_JUMBO_1 && center <= CENTER_P_CELESTIAL_NORMAL_4) opened_celestial = 1;
        } else if (policy.type == ACTION_USE_CONSUMABLE || policy.type == ACTION_BUY_AND_USE ||
                   policy.type == ACTION_PICK_PACK_CARD) {
            const Card* card = policy.type == ACTION_USE_CONSUMABLE ? &e->state.consumables[policy.primary]
                             : policy.type == ACTION_BUY_AND_USE    ? &e->state.shop_main[policy.primary]
                                                                    : &e->state.pack_cards[policy.primary];
            int set = card_set(card);
            if (set >= SET_TAROT && set <= SET_SPECTRAL) used_consumable_set = set;
        }
    }
#ifdef ROE_RAYLIB
    if (legal_ok && e->client) {
        if (policy.type == ACTION_PLAY_HAND) ba_score_anim_capture(e->client, &e->state, &policy);
        if (policy.type == ACTION_USE_CONSUMABLE || policy.type == ACTION_BUY_AND_USE ||
            policy.type == ACTION_PICK_PACK_CARD)
            ba_capture_consumable(e->client, &e->state, &policy);
    }
#endif

    e->steps++;
    StepResult res;
    memset(&res, 0, sizeof(res));
    int err = legal_ok ? apply_step(&e->state, &policy, &e->legal, &res) : ERR_ACTION;
    float r = 0.0f;
    int terminal = 0, won = 0;
    if (err != OK) {
        r = e->invalid_reward;
        e->invalid++;
    } else {
        r = res.reward;
        terminal = res.terminal;
        won = res.won;
        if (opened_celestial) e->ep_celestial_packs++;
        if (used_consumable_set == SET_TAROT) e->ep_tarot_used++;
        else if (used_consumable_set == SET_PLANET) e->ep_planet_used++;
        else if (used_consumable_set == SET_SPECTRAL) e->ep_spectral_used++;
        if (policy.type == ACTION_PLAY_HAND) {
            assert(e->state.last_hand_type < HAND_COUNT);
            e->ep_hands[e->state.last_hand_type]++;
            double sc = e->state.last_hand_score;
            if (isfinite(sc) && sc > 0.0 && log10(sc) > e->peak_hand_log10) e->peak_hand_log10 = (float)log10(sc);
#ifdef BA_DIAG
            if (e->dg_natural >= 0.0)
                e->dg[6] += log10((sc > 1.0 ? sc : 1.0) / (e->dg_natural > 1.0 ? e->dg_natural : 1.0));
#endif
        }
#ifdef ROE_RAYLIB
        if (e->client) {
            if (policy.type == ACTION_PLAY_HAND) ba_score_anim_start(e->client, &e->state);
            ba_start_consumable(e->client, &e->state);
            ba_client_stepped(e->client);
        }
#endif
    }
    *e->io.reward = r;
    e->ret += r;
    int trunc = !terminal && e->max_steps > 0 && e->steps >= e->max_steps;
    if (terminal || trunc) {
        *e->io.done = (unsigned char)terminal;
        *e->io.trunc = (unsigned char)trunc;
        ba_end_episode(e, won, trunc);
        env_reset(e);
        return;
    }
    ba_observe(e);
}

void env_reseed(Env* e, uint32_t seed) { e->rng = seed ? seed : 1; }
void env_free(Env* e) {
#ifdef ROE_RAYLIB
    e->client = NULL;
#else
    (void)e;
#endif
}

#ifdef ROE_RAYLIB
#define ENV_RENDER 1
#define ENV_RENDER_FPS 60
#define ENV_RENDER_BUSY 1
#define ENV_HUMAN_ACTION_VEC 1
#include "balatro_render.h"
#endif
