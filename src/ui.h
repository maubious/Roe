// ui.h — dynamic logging, decoupled ANSI TUI dashboard, structured JSONL logger, and Raylib human play.
#pragma once

#include <pthread.h>
#include <stdio.h>
#include <termios.h>

#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "config.h"
#include "env.h"

struct LogTick {
    int it, iters;
    long steps, total_steps;
    double wall, train, progress, sps;
    double score, n, ret, len, solved;
    double lr;
    double roll, envwait, infer, learnwait;
    std::vector<std::pair<std::string, double>> stats;
    std::vector<std::pair<std::string, double>> env_stats;
};

struct TuiMeta {
    std::string env_name, trunk, default_metric;
    long params = 0, total_steps = 0;
    int N = 0, T = 0, M = 0, iters = 0;
    double time_limit = 0, eps_max = 0, eps_ratio = 1;
    double t_start = 0, t_train0 = 0;
    std::vector<std::string> stat_names;
    std::vector<std::string> log_names;
};

struct Tui {
    struct IterSample {
        double train;
        long steps;
        EpisodeLog el;
        EpisodeLog rung[4];
    };
    struct HistPoint {
        double t;
        double score, greedy, ret, len, sps;
        std::vector<double> env;
        std::vector<double> loss;
    };

    TuiMeta meta;
    std::mutex mu;
    pthread_t thread = {};
    bool active = false;
    bool raw_term = false;
    struct termios orig_term = {};
    std::atomic<bool> quit{false};
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> in_eval{false};
    std::atomic<int> eval_done{0};
    std::atomic<int> eval_total{0};

    int it = 0;
    long steps = 0;
    double train = 0, wall = 0, progress = 0, lr = NAN;
    double envwait = 0, infer = 0, learnwait = 0, solved = -1;
    std::vector<double> latest_losses;
    std::deque<IterSample> win;
    std::vector<HistPoint> hist;
    double last_hist_t = -1e9;
    std::string status_note;
    int primary_idx = 0;
    int loss_idx = 0;

    ~Tui() { stop(); }
    void start(const TuiMeta& m);
    void stop();
    bool stop_requested() const;
    void push_iter(int cur_it, long cur_steps, double cur_train, double cur_wall, double cur_progress, double cur_lr,
                   double cur_envwait, double cur_infer, double cur_learnwait, double cur_solved,
                   const EpisodeLog& el, const EpisodeLog rung_delta[4]);
    void push_losses(const std::vector<double>& vals);
    void set_eval(int total);
    void eval_progress(int done, int total);
    void note(const char* fmt, ...);
    void render_frame();

    struct Frame;
    void render_header(std::string& s, const Frame& f) const;
    void render_charts(std::string& s, const Frame& f) const;
    void render_losses(std::string& s, const Frame& f) const;
    void render_footer(std::string& s, const Frame& f) const;
};

struct JsonlLogger {
    FILE* f = nullptr;
    ~JsonlLogger() {
        if (f) fclose(f);
    }
    void open(const char* path, const char* env_name, const Config* cfg, long params, size_t launches,
              long arena_bytes);
    void tick(const LogTick& k);
    void result(const std::vector<std::pair<std::string, double>>& kv);
};

void log_line(const LogTick& k);
int run_play(const EnvPlugin* ep, Config* c);
