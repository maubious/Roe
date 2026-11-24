// cache.h — cache and repository root directory resolution.
#pragma once

#include <limits.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>

inline void mkdir_p(const std::string& dir) {
    for (size_t i = 1; i <= dir.size(); i++)
        if (i == dir.size() || dir[i] == '/') mkdir(dir.substr(0, i).c_str(), 0755);
}

inline std::string roe_cache_dir() {
    std::string dir;
    if (const char* d = getenv("ROE_CACHE_DIR"); d && *d) {
        dir = d;
    } else if (const char* x = getenv("XDG_CACHE_HOME"); x && *x) {
        dir = std::string(x) + "/roelib";
    } else if (const char* h = getenv("HOME"); h && *h) {
        dir = std::string(h) + "/.cache/roelib";
    } else {
        dir = "/tmp/roelib-cache";
    }
    mkdir_p(dir);
    return dir;
}

inline std::string roe_root_dir() {
    if (const char* r = getenv("ROE_ROOT"); r && *r) return r;
    char buf[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::string p(buf);
        size_t sl = p.rfind('/');
        if (sl != std::string::npos) {
            std::string d = p.substr(0, sl);
            struct stat st;
            if (stat((d + "/config/default.ini").c_str(), &st) == 0) return d;
        }
    }
    return ".";
}
