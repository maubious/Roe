// config.h — flat "section.key" configuration store.
// Sources (later wins): config/default.ini -> config/<env>.ini -> --section.key=value.
// Requesting an undefined key exits with an error.
#pragma once

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CFG_MAX 512
#define CFG_KEY 96
#define CFG_VAL 1024

typedef struct Config {
    int n;
    char key[CFG_MAX][CFG_KEY];
    char val[CFG_MAX][CFG_VAL];
} Config;

[[noreturn]] static inline void cfg_die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("config: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static inline char* cfg_trim(char* s) {
    while (isspace((unsigned char)*s)) s++;
    char* e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
    return s;
}

static inline int cfg_find(const Config* c, const char* key) {
    for (int i = 0; i < c->n; i++)
        if (strcmp(c->key[i], key) == 0) return i;
    return -1;
}

static inline void cfg_set(Config* c, const char* key, const char* val) {
    if (strlen(val) >= CFG_VAL) cfg_die("value of '%s' longer than %d characters", key, CFG_VAL - 1);
    int idx = cfg_find(c, key);
    if (idx >= 0) {
        snprintf(c->val[idx], CFG_VAL, "%s", val);
        return;
    }
    if (c->n >= CFG_MAX) cfg_die("too many keys");
    snprintf(c->key[c->n], CFG_KEY, "%s", key);
    snprintf(c->val[c->n], CFG_VAL, "%s", val);
    c->n++;
}

// Returns 0 if the file does not exist.
static inline int cfg_load(Config* c, const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    char line[CFG_KEY + CFG_VAL + 64], section[64] = "";
    while (fgets(line, sizeof(line), f)) {
        char* s = cfg_trim(line);
        if (!*s || *s == '#' || *s == ';') continue;
        if (*s == '[') {
            char* e = strchr(s, ']');
            if (e) {
                *e = 0;
                snprintf(section, sizeof(section), "%s", cfg_trim(s + 1));
            }
            continue;
        }
        char* eq = strchr(s, '=');
        if (!eq) continue;
        *eq = 0;
        char* k = cfg_trim(s);
        char* v = cfg_trim(eq + 1);
        char* hash = strchr(v, '#');
        if (hash) *hash = 0;
        char full[CFG_KEY];
        snprintf(full, sizeof(full), "%s.%s", section, k);
        cfg_set(c, full, cfg_trim(v));
    }
    fclose(f);
    return 1;
}

static inline int cfg_has(const Config* c, const char* key) { return cfg_find(c, key) >= 0; }

static inline int cfg_edit_dist(const char* a, const char* b) {
    int la = (int)strlen(a), lb = (int)strlen(b);
    if (la >= CFG_KEY) la = CFG_KEY - 1;
    if (lb >= CFG_KEY) lb = CFG_KEY - 1;
    int dp[CFG_KEY];
    for (int j = 0; j <= lb; j++) dp[j] = j;
    for (int i = 1; i <= la; i++) {
        int prev = dp[0];
        dp[0] = i;
        for (int j = 1; j <= lb; j++) {
            int cur = dp[j];
            int d = (cur < dp[j - 1] ? cur : dp[j - 1]) + 1;
            int sub = prev + (a[i - 1] != b[j - 1]);
            dp[j] = d < sub ? d : sub;
            prev = cur;
        }
    }
    return dp[lb];
}

static inline const char* cfg_closest_key(const Config* c, const char* key) {
    const char* best = NULL;
    int len = (int)strlen(key), best_d = 5;
    for (int i = 0; i < c->n; i++) {
        if (strncmp(c->key[i], "sweep.", 6) == 0) continue;
        int d = cfg_edit_dist(key, c->key[i]);
        if (d < best_d) best_d = d, best = c->key[i];
    }
    return (best && best_d * 2 <= len) ? best : NULL;
}

static inline void cfg_set_existing(Config* c, const char* key, const char* val) {
    if (!cfg_has(c, key)) {
        const char* hint = cfg_closest_key(c, key);
        if (hint) cfg_die("unknown key '%s' (did you mean '%s'?)", key, hint);
        cfg_die("unknown key '%s'", key);
    }
    cfg_set(c, key, val);
}

// Accepts --section.key=value and --section.key value in any position relative to mode.
static inline void cfg_args(Config* c, int argc, char** argv) {
    int seen_mode = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0) continue;
        if (strncmp(argv[i], "--", 2) != 0) {
            if (!seen_mode) {
                seen_mode = 1;
                continue;
            }
            cfg_die("unexpected positional argument '%s'", argv[i]);
        }
        const char* flag = argv[i] + 2;
        if (strcmp(flag, "help") == 0 || strcmp(flag, "dump-config") == 0 || strcmp(flag, "list-envs") == 0) continue;
        if (strncmp(flag, "env=", 4) == 0) continue;
        if (strcmp(flag, "env") == 0) {
            if (i + 1 >= argc) cfg_die("--env requires a value");
            i++;
            continue;
        }
        char buf[CFG_KEY + CFG_VAL];
        snprintf(buf, sizeof(buf), "%s", flag);
        char* eq = strchr(buf, '=');
        if (eq) {
            *eq = 0;
            cfg_set_existing(c, buf, eq + 1);
        } else if (i + 1 < argc) {
            cfg_set_existing(c, buf, argv[++i]);
        } else {
            cfg_die("'--%s' requires a value", buf);
        }
    }
}

static inline const char* cfg_str(const Config* c, const char* key) {
    int idx = cfg_find(c, key);
    if (idx >= 0) return c->val[idx];
    cfg_die("missing key '%s' (add it to config/default.ini)", key);
}

// Numbers may use '_' separators (10_000_000). Rejects trailing non-numeric text.
static inline double cfg_num(const Config* c, const char* key) {
    const char* s = cfg_str(c, key);
    char buf[CFG_VAL];
    int j = 0;
    for (int i = 0; s[i] && j < CFG_VAL - 1; i++)
        if (s[i] != '_') buf[j++] = s[i];
    buf[j] = 0;
    char* end;
    double v = strtod(buf, &end);
    if (end == buf || *end != '\0') cfg_die("key '%s' is not numeric: '%s'", key, s);
    return v;
}

static inline int cfg_int(const Config* c, const char* key) { return (int)cfg_num(c, key); }
static inline float cfg_float(const Config* c, const char* key) { return (float)cfg_num(c, key); }

static inline void cfg_dump(const Config* c, FILE* out) {
    for (int i = 0; i < c->n; i++)
        if (strncmp(c->key[i], "sweep.", 6) != 0) fprintf(out, "%s = %s\n", c->key[i], c->val[i]);
}
