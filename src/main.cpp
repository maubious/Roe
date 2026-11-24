// main.cpp — CLI entrypoint: plugin loading, config resolution, --help, --dump-config, mode dispatch.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#include "cache.h"
#include "ckpt.h"
#include "config.h"
#include "env.h"
#include "eval.h"
#include "trainer.h"
#include "ui.h"

extern const char* roe_default_env;

int main(int argc, char** argv) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(ROE_HIP)
    setenv("DEBUG_HIP_GRAPH_CLASSIC_PATH", "1", 0);
#endif
    const char* env_name = roe_default_env;
    bool show_help = false, dump_cfg = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) show_help = true;
        else if (strcmp(argv[i], "--dump-config") == 0) dump_cfg = true;
        else if (strncmp(argv[i], "--env=", 6) == 0) env_name = argv[i] + 6;
        else if (strcmp(argv[i], "--env") == 0 && i + 1 < argc) env_name = argv[++i];
    }

    std::string root = roe_root_dir();
    static Config cfg;
    std::string def_ini = root + "/config/default.ini";
    if (!cfg_load(&cfg, def_ini.c_str())) {
        fprintf(stderr, "config: missing %s (set ROE_ROOT if running outside the repo)\n", def_ini.c_str());
        return 1;
    }

    if (show_help) {
        printf("Usage: roe [train|eval|play] [--env=NAME] [--section.key=value ...] [--dump-config] [--help]\n"
               "Default env: %s  (build plugins with ./build.sh ENV)\n"
               "Environment variables:\n"
               "  ROE_ROOT       repo root for config/ and build/envs/ (default: executable directory)\n"
               "  ROE_CACHE_DIR  cache dir for JIT code objects and GEMM tuning (default: ~/.cache/roelib)\n"
               "  AD_DUMP=FILE   dump compiled training program IR, buffer plan, and generated kernels\n"
               "  AD_PROFILE=N   time every launch of the compiled training program at startup (median of N warm passes)\n\n"
               "Keys (from %s):\n",
               env_name, def_ini.c_str());
        cfg_dump(&cfg, stdout);
        return 0;
    }

    std::string env_ini = root + "/config/" + env_name + ".ini";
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

    const char* mode = argc > 1 && strncmp(argv[1], "--", 2) != 0 ? argv[1] : "train";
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
