// config.h — flat "section.key" configuration store.
// Sources (later wins): config/default.ini -> config/<env>.ini -> --section.key=value.
// Requesting an undefined key exits with an error.
#pragma once

#include <ctype.h>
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

static char* cfg_trim(char* s) {
    while (isspace((unsigned char)*s)) s++;
    char* e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
    return s;
}

static void cfg_set(Config* c, const char* key, const char* val) {
    if (strlen(val) >= CFG_VAL) {
        fprintf(stderr, "config: value of '%s' longer than %d characters\n", key, CFG_VAL - 1);
        exit(1);
    }
    for (int i = 0; i < c->n; i++) {
        if (strcmp(c->key[i], key) == 0) {
            snprintf(c->val[i], CFG_VAL, "%s", val);
            return;
        }
    }
    if (c->n >= CFG_MAX) {
        fprintf(stderr, "config: too many keys\n");
        exit(1);
    }
    snprintf(c->key[c->n], CFG_KEY, "%s", key);
    snprintf(c->val[c->n], CFG_VAL, "%s", val);
    c->n++;
}

// Returns 0 if the file does not exist.
static int cfg_load(Config* c, const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    char line[CFG_KEY + CFG_VAL + 64], section[64] = "";
    while (fgets(line, sizeof(line), f)) {
        char* s = cfg_trim(line);
        if (!*s || *s == '#' || *s == ';') continue;
        if (*s == '[') {
            char* e = strchr(s, ']');
            if (!e) continue;
            *e = 0;
            snprintf(section, sizeof(section), "%s", cfg_trim(s + 1));
            continue;
        }
        char* eq = strchr(s, '=');
        if (!eq) continue;
        *eq = 0;
        char* k = cfg_trim(s);
        char* v = cfg_trim(eq + 1);
        char* hash = strchr(v, '#');
        if (hash) *hash = 0;
        v = cfg_trim(v);
        char full[CFG_KEY];
        snprintf(full, sizeof(full), "%s.%s", section, k);
        cfg_set(c, full, v);
    }
    fclose(f);
    return 1;
}

static int cfg_has(const Config* c, const char* key) {
    for (int i = 0; i < c->n; i++)
        if (strcmp(c->key[i], key) == 0) return 1;
    return 0;
}

static void cfg_set_existing(Config* c, const char* key, const char* val) {
    if (!cfg_has(c, key)) {
        fprintf(stderr, "config: unknown key '%s'\n", key);
        exit(1);
    }
    cfg_set(c, key, val);
}

// Accepts --section.key=value and --section.key value.
// Skips top-level CLI flags (--env, --help, --dump-config) and argv[0] / mode.
static void cfg_args(Config* c, int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--", 2) != 0) {
            if (i == 1) continue;
            fprintf(stderr, "config: unexpected positional argument '%s'\n", argv[i]);
            exit(1);
        }
        const char* flag = argv[i] + 2;
        if (strcmp(flag, "help") == 0 || strcmp(flag, "dump-config") == 0) continue;
        if (strncmp(flag, "env=", 4) == 0) continue;
        if (strcmp(flag, "env") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "config: --env requires a value\n");
                exit(1);
            }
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
            fprintf(stderr, "config: '--%s' requires a value\n", buf);
            exit(1);
        }
    }
}

static const char* cfg_str(const Config* c, const char* key) {
    for (int i = 0; i < c->n; i++)
        if (strcmp(c->key[i], key) == 0) return c->val[i];
    fprintf(stderr, "config: missing key '%s' (add it to config/default.ini)\n", key);
    exit(1);
}

// Numbers may use '_' separators (10_000_000). Rejects trailing non-numeric text.
static double cfg_num(const Config* c, const char* key) {
    const char* s = cfg_str(c, key);
    char buf[CFG_VAL];
    int j = 0;
    for (int i = 0; s[i] && j < CFG_VAL - 1; i++)
        if (s[i] != '_') buf[j++] = s[i];
    buf[j] = 0;
    char* end;
    double v = strtod(buf, &end);
    if (end == buf || *end != '\0') {
        fprintf(stderr, "config: key '%s' is not numeric: '%s'\n", key, s);
        exit(1);
    }
    return v;
}

static int cfg_int(const Config* c, const char* key) { return (int)cfg_num(c, key); }
static float cfg_float(const Config* c, const char* key) { return (float)cfg_num(c, key); }

static void cfg_dump(const Config* c, FILE* out) {
    for (int i = 0; i < c->n; i++)
        if (strncmp(c->key[i], "sweep.", 6) != 0) fprintf(out, "%s = %s\n", c->key[i], c->val[i]);
}
