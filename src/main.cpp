// main.cpp — CLI entrypoint: plugin loading, config resolution, --help, --list-envs, --dump-config, mode dispatch.
#include <dirent.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "cache.h"
#include "ckpt.h"
#include "config.h"
#include "env.h"
#include "eval.h"
#include "trainer.h"
#include "ui.h"

extern const char* roe_default_env;

static void print_envs(const std::string& root) {
    std::vector<std::pair<std::string, bool>> envs;
    if (DIR* dir = opendir((root + "/envs").c_str())) {
        for (struct dirent* de; (de = readdir(dir)) != NULL;) {
            if (de->d_name[0] == '.') continue;
            std::string name = de->d_name;
            struct stat st;
            if (stat((root + "/envs/" + name + "/" + name + ".h").c_str(), &st) == 0)
                envs.push_back({name, stat((root + "/build/envs/" + name + ".so").c_str(), &st) == 0});
        }
        closedir(dir);
        std::sort(envs.begin(), envs.end());
    }
    printf("Environments (envs/):\n");
    for (const auto& e : envs)
        printf("  %-14s [%s]%s\n", e.first.c_str(), e.second ? "built" : "not built",
               e.first == roe_default_env ? " (default)" : "");
}

int main(int argc, char** argv) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(ROE_HIP)
    setenv("DEBUG_HIP_GRAPH_CLASSIC_PATH", "1", 0);
#endif
    const char *env_name = roe_default_env, *mode = NULL;
    bool env_given = false, show_help = false, list_envs = false, dump_cfg = false;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) show_help = true;
        else if (!strcmp(a, "--list-envs")) list_envs = true;
        else if (!strcmp(a, "--dump-config")) dump_cfg = true;
        else if (!strncmp(a, "--env=", 6)) env_name = a + 6, env_given = true;
        else if (!strcmp(a, "--env")) {
            if (i + 1 >= argc) cfg_die("--env requires a value");
            env_name = argv[++i], env_given = true;
        } else if (!strncmp(a, "--", 2)) {
            if (!strchr(a + 2, '=') && i + 1 < argc) i++;
        } else if (!mode) mode = a;
        else cfg_die("unexpected positional argument '%s'", a);
    }
    if (!mode) mode = "train";

    std::string root = roe_root_dir();
    if (list_envs && !show_help) {
        print_envs(root);
        return 0;
    }

    static Config cfg;
    std::string def_ini = root + "/config/default.ini";
    if (!cfg_load(&cfg, def_ini.c_str())) {
        fprintf(stderr, "config: missing %s (set ROE_ROOT if running outside the repo)\n", def_ini.c_str());
        return 1;
    }

    std::string env_ini = root + "/config/" + env_name + ".ini";
    if (show_help) {
        bool env_loaded = env_given && cfg_load(&cfg, env_ini.c_str());
        printf("Usage: roe [train|eval|play] [--env=NAME] [--section.key=value ...] [--dump-config] [--list-envs] [--help]\n"
               "Default env: %s  (build plugins with ./build.sh ENV)\n"
               "Environment variables:\n"
               "  ROE_ROOT       repo root for config/ and build/envs/ (default: executable directory)\n"
               "  ROE_CACHE_DIR  cache dir for JIT code objects and GEMM tuning (default: ~/.cache/roelib)\n"
               "  AD_DUMP=FILE   dump compiled training program IR, buffer plan, and generated kernels\n"
               "  AD_PROFILE=N   time every launch of the compiled training program at startup (median of N warm passes)\n\n",
               roe_default_env);
        print_envs(root);
        printf("\nKeys (from %s%s%s):\n", def_ini.c_str(), env_loaded ? " + " : "", env_loaded ? env_ini.c_str() : "");
        cfg_dump(&cfg, stdout);
        return 0;
    }

    if (!cfg_load(&cfg, env_ini.c_str())) fprintf(stderr, "note: no %s\n", env_ini.c_str());
    cfg_args(&cfg, argc, argv);
    if (cfg_int(&cfg, "base.tuned")) {
        std::string tuned_ini = root + "/config/tuned/" + env_name + ".ini";
        if (cfg_load(&cfg, tuned_ini.c_str())) {
            cfg_args(&cfg, argc, argv);
            fprintf(stderr, "note: loaded %s\n", tuned_ini.c_str());
        }
    }
    if (strcmp(cfg_str(&cfg, "base.load"), "none") != 0) {
        ckpt_apply_config(&cfg, cfg_str(&cfg, "base.load"), env_name);
        cfg_args(&cfg, argc, argv);
    }
    if (dump_cfg) {
        cfg_dump(&cfg, stdout);
        return 0;
    }

    std::string so_path = root + "/build/envs/" + env_name + ".so";
    void* dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "env: cannot load %s (%s)\nbuild it with: ./build.sh %s\n", so_path.c_str(), dlerror(),
                env_name);
        return 1;
    }
    using PluginFn = const EnvPlugin* (*)();
    PluginFn fn = (PluginFn)dlsym(dl, "roe_env_plugin");
    if (!fn) {
        fprintf(stderr, "env: %s missing roe_env_plugin symbol\n", so_path.c_str());
        return 1;
    }
    const EnvPlugin* ep = fn();

    int rc = 0;
    if (strcmp(mode, "train") == 0) rc = run_train(ep, &cfg);
    else if (strcmp(mode, "eval") == 0) rc = run_eval(ep, &cfg);
    else if (strcmp(mode, "play") == 0) rc = run_play(ep, &cfg);
    else {
        fprintf(stderr, "unknown mode '%s' (expected train, eval, or play)\n", mode);
        rc = 1;
    }
    dlclose(dl);
    return rc;
}
