// ui.cpp — logging, decoupled ANSI TUI dashboard, JSONL telemetry, and human play loop.
#include <assert.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

#include "ui.h"

static volatile sig_atomic_t g_resized = 0;
static volatile sig_atomic_t g_sigint = 0;
static struct sigaction g_prev_winch = {};
static struct sigaction g_prev_int = {};

static void on_winch(int) { g_resized = 1; }
static void on_sigint(int) {
    if (g_sigint) {
        const char* seq = "\033[?25h\033[?1049l";
        ssize_t r = write(STDOUT_FILENO, seq, 14);
        (void)r;
        _exit(130);
    }
    g_sigint = 1;
}

static double now_mono() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static std::string si(double v) {
    if (!isfinite(v)) return "-";
    const char* u[] = {"", "k", "M", "G", "T"};
    int i = 0;
    while (fabs(v) >= 1000.0 && i < 4) v /= 1000.0, i++;
    char b[32];
    snprintf(b, sizeof(b), "%.3g%s", v, u[i]);
    return b;
}

static std::string fmt_val(double v) {
    if (!isfinite(v)) return "-";
    if (v == 0.0) return "0";
    double a = fabs(v);
    char b[32];
    if (a >= 1e4) return si(v);
    if (a >= 1e3) {
        snprintf(b, sizeof(b), "%.0f", v);
        return b;
    }
    if (a >= 1e-3) {
        snprintf(b, sizeof(b), "%.3g", v);
        return b;
    }
    int exp = (int)floor(log10(a));
    double mant = v / pow(10.0, exp);
    snprintf(b, sizeof(b), "%.1fe%d", mant, exp);
    return b;
}

static std::string fmt_dur(double sec) {
    if (!isfinite(sec) || sec < 0) return "-";
    char b[32];
    if (sec < 60.0) snprintf(b, sizeof(b), "%.1fs", sec);
    else if (sec < 3600.0) snprintf(b, sizeof(b), "%dm%02ds", (int)(sec / 60.0), (int)fmod(sec, 60.0));
    else snprintf(b, sizeof(b), "%dh%02dm", (int)(sec / 3600.0), (int)(fmod(sec, 3600.0) / 60.0));
    return b;
}

struct TuiTheme {
    const char* rst;
    const char* dim;
    const char* bld;
    const char* cyn;
    const char* grn;
    const char* ylw;
    const char* mag;
    const char* brd;
};

struct LineBuf {
    std::string buf;
    int vis = 0;

    void add(const char* color, const char* rst, const char* text, int text_vis = -1) {
        int n = text_vis >= 0 ? text_vis : (int)strlen(text);
        if (color && *color) {
            buf += color;
            buf += text;
            buf += rst;
        } else {
            buf += text;
        }
        vis += n;
    }

    void addf(const char* color, const char* rst, const char* fmt, ...) {
        char b[256];
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(b, sizeof(b), fmt, ap);
        va_end(ap);
        if (n < 0) return;
        int len = n < (int)sizeof(b) ? n : (int)sizeof(b) - 1;
        add(color, rst, b, len);
    }

    void pad(int target) {
        if (vis < target) {
            buf.append((size_t)(target - vis), ' ');
            vis = target;
        }
    }
};

static void put(std::string& s, const char* fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    s += b;
}

static void box_line(std::string& s, const TuiTheme& th, int inner, const LineBuf& line) {
    put(s, "%s│%s ", th.brd, th.rst);
    s += line.buf;
    if (line.vis < inner - 2) s.append((size_t)(inner - 2 - line.vis), ' ');
    put(s, " %s│%s\033[K\n", th.brd, th.rst);
}

static int utf8_vis(const char* s) {
    int n = 0;
    for (const unsigned char* p = (const unsigned char*)s; *p; p++)
        if ((*p & 0xC0) != 0x80) n++;
    return n;
}

static void box_rule(std::string& s, const TuiTheme& th, int inner, const char* title) {
    int tlen = title ? utf8_vis(title) : 0;
    put(s, "%s├─", th.brd);
    if (tlen > 0) {
        put(s, " %s%s%s ", th.dim, title, th.brd);
        for (int i = 0; i < std::max(0, inner - tlen - 3); i++) s += "─";
    } else {
        for (int i = 0; i < std::max(0, inner - 1); i++) s += "─";
    }
    put(s, "┤%s\033[K\n", th.rst);
}

static std::vector<LineBuf> draw_braille_chart(const std::string& title, const std::string& summary,
                                               const std::vector<double>& times, const std::vector<double>& vals,
                                               int width, int rows, const char* line_color, const TuiTheme& th) {
    std::vector<LineBuf> out;
    out.reserve((size_t)rows + 3);

    {
        LineBuf hdr;
        hdr.add(th.bld, th.rst, title.c_str(), utf8_vis(title.c_str()));
        int svis = utf8_vis(summary.c_str());
        int gap = width - hdr.vis - svis;
        if (gap >= 2) {
            hdr.pad(width - svis);
            hdr.add(th.dim, th.rst, summary.c_str(), svis);
        }
        hdr.pad(width);
        out.push_back(std::move(hdr));
    }

    const int gutter = 8;  // "%6s ┤"
    const int pw = std::max(8, width - gutter);
    const int px_w = pw * 2;
    const int px_h = rows * 4;

    double lo = INFINITY, hi = -INFINITY;
    int finite_n = 0;
    for (double v : vals) {
        if (isfinite(v)) {
            lo = fmin(lo, v);
            hi = fmax(hi, v);
            finite_n++;
        }
    }

    std::vector<uint8_t> cells((size_t)rows * pw, 0);
    static const uint8_t BIT[4][2] = {{0x01, 0x08}, {0x02, 0x10}, {0x04, 0x20}, {0x40, 0x80}};
    auto set_px = [&](int x, int y) {
        if (x < 0 || x >= px_w || y < 0 || y >= px_h) return;
        cells[(size_t)(y / 4) * pw + (x / 2)] |= BIT[y % 4][x % 2];
    };

    double t_max = times.empty() ? 0.0 : fmax(times.back(), 1e-9);
    if (finite_n > 0) {
        if (hi - lo < 1e-9) {
            double pad = fabs(hi) > 1e-6 ? fabs(hi) * 0.1 : 0.5;
            lo -= pad;
            hi += pad;
        }
        int prev_x = -1, prev_y = -1;
        for (size_t i = 0; i < vals.size(); i++) {
            if (!isfinite(vals[i])) {
                prev_x = -1;
                continue;
            }
            int x = vals.size() == 1 ? px_w / 2 : (int)lround((times[i] / t_max) * (px_w - 1));
            x = std::min(std::max(x, 0), px_w - 1);
            double norm = (vals[i] - lo) / (hi - lo);
            int y = (int)lround((1.0 - fmin(fmax(norm, 0.0), 1.0)) * (px_h - 1));
            if (prev_x >= 0) {
                int x0 = prev_x, y0 = prev_y, dx = abs(x - x0), dy = abs(y - y0);
                int sx = x0 < x ? 1 : -1, sy = y0 < y ? 1 : -1, err = dx - dy;
                for (;;) {
                    set_px(x0, y0);
                    if (x0 == x && y0 == y) break;
                    int e2 = 2 * err;
                    if (e2 > -dy) err -= dy, x0 += sx;
                    if (e2 < dx) err += dx, y0 += sy;
                }
            } else {
                set_px(x, y);
            }
            prev_x = x;
            prev_y = y;
        }
    }

    for (int r = 0; r < rows; r++) {
        LineBuf ln;
        if (finite_n > 0 && (r == 0 || r == rows - 1 || (rows >= 4 && r == rows / 2))) {
            double frac = rows > 1 ? 1.0 - (double)r / (rows - 1) : 0.5;
            std::string lbl = fmt_val(lo + frac * (hi - lo));
            if ((int)lbl.size() > 6) lbl = lbl.substr(0, 6);
            ln.addf(th.dim, th.rst, "%6s ", lbl.c_str());
        } else {
            ln.add("", th.rst, "       ", 7);
        }
        ln.add(th.brd, th.rst, "┤", 1);
        if (finite_n == 0 && r == rows / 2) {
            const char* msg = "waiting for data...";
            int mlen = (int)strlen(msg);
            int pad_l = std::max(0, (pw - mlen) / 2);
            ln.pad(gutter + pad_l);
            ln.add(th.dim, th.rst, msg, std::min(mlen, pw));
        } else {
            std::string bstr;
            bstr.reserve((size_t)pw * 3);
            for (int c = 0; c < pw; c++) {
                uint32_t cp = 0x2800u + cells[(size_t)r * pw + c];
                bstr.push_back((char)(0xE0 | (cp >> 12)));
                bstr.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                bstr.push_back((char)(0x80 | (cp & 0x3F)));
            }
            ln.add(line_color, th.rst, bstr.c_str(), pw);
        }
        ln.pad(width);
        out.push_back(std::move(ln));
    }

    {
        LineBuf ax;
        ax.add("", th.rst, "       ", 7);
        std::string bar = "└";
        for (int i = 0; i < pw; i++) bar += "─";
        ax.add(th.brd, th.rst, bar.c_str(), 1 + pw);
        ax.pad(width);
        out.push_back(std::move(ax));
    }

    {
        LineBuf xl;
        xl.add("", th.rst, "        ", 8);
        std::string t0 = "0s";
        std::string t1 = fmt_dur(t_max * 0.5);
        std::string t2 = fmt_dur(t_max);
        xl.add(th.dim, th.rst, t0.c_str());
        if (pw >= (int)(t0.size() + t1.size() + t2.size() + 6)) {
            int mid_pos = 8 + (pw - (int)t1.size()) / 2;
            xl.pad(mid_pos);
            xl.add(th.dim, th.rst, t1.c_str());
        }
        int end_pos = 8 + pw - (int)t2.size();
        if (end_pos > xl.vis) {
            xl.pad(end_pos);
            xl.add(th.dim, th.rst, t2.c_str());
        }
        xl.pad(width);
        out.push_back(std::move(xl));
    }
    return out;
}

static void* tui_thread_main(void* arg) {
    Tui* ui = (Tui*)arg;
    double last_draw = 0.0;
    int last_eval_done = -1;
    while (!ui->quit.load(std::memory_order_relaxed)) {
        bool dirty = false;
        if (g_sigint) {
            if (!ui->stop_flag.exchange(true, std::memory_order_relaxed)) {
                ui->note("stopping after iter (Ctrl-C again to force)");
                dirty = true;
            }
        }
        if (g_resized) {
            g_resized = 0;
            dirty = true;
        }
        int ed = ui->eval_done.load(std::memory_order_relaxed);
        if (ed != last_eval_done) {
            last_eval_done = ed;
            dirty = true;
        }

        if (ui->raw_term) {
            struct pollfd pfd = {STDIN_FILENO, POLLIN, 0};
            if (poll(&pfd, 1, 25) > 0 && (pfd.revents & POLLIN)) {
                char ch = 0;
                while (read(STDIN_FILENO, &ch, 1) == 1) {
                    std::lock_guard<std::mutex> lk(ui->mu);
                    if (ch == 'm' || ch == 'M') {
                        int n_prim = 4 + (int)ui->meta.stat_names.size();
                        ui->primary_idx = (ui->primary_idx + 1) % n_prim;
                        dirty = true;
                    } else if (ch == 'l' || ch == 'L') {
                        int n_loss = (int)ui->meta.log_names.size() + 1;
                        ui->loss_idx = (ui->loss_idx + 1) % n_loss;
                        dirty = true;
                    } else if (ch == 'q' || ch == 'Q') {
                        ui->stop_flag.store(true, std::memory_order_relaxed);
                        ui->status_note = "stopping after iter...";
                        dirty = true;
                    }
                }
            }
        } else {
            usleep(25000);
        }

        double now = now_mono();
        if (dirty || now - last_draw >= 0.20) {
            ui->render_frame();
            last_draw = now;
        }
    }
    return NULL;
}

void Tui::start(const TuiMeta& m) {
    assert(!active);
    meta = m;
    latest_losses.assign(meta.log_names.size(), NAN);
    primary_idx = 0;
    loss_idx = 0;
    if (!meta.default_metric.empty() && meta.default_metric != "score" && meta.default_metric != "eval_score") {
        for (size_t i = 0; i < meta.stat_names.size(); i++) {
            if (meta.stat_names[i] == meta.default_metric) {
                primary_idx = 4 + (int)i;
                break;
            }
        }
    }

    g_resized = 0;
    g_sigint = 0;
    struct sigaction sa_w = {}, sa_i = {};
    sa_w.sa_handler = on_winch;
    sigemptyset(&sa_w.sa_mask);
    sigaction(SIGWINCH, &sa_w, &g_prev_winch);
    sa_i.sa_handler = on_sigint;
    sigemptyset(&sa_i.sa_mask);
    sigaction(SIGINT, &sa_i, &g_prev_int);

    if (isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &orig_term) == 0) {
        struct termios raw = orig_term;
        raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) raw_term = true;
    }

    const char* enter = "\033[?1049h\033[?25l";
    ssize_t r = write(STDOUT_FILENO, enter, strlen(enter));
    (void)r;
    active = true;
    quit.store(false, std::memory_order_relaxed);
    stop_flag.store(false, std::memory_order_relaxed);
    in_eval.store(false, std::memory_order_relaxed);
    eval_done.store(0, std::memory_order_relaxed);
    eval_total.store(0, std::memory_order_relaxed);
    pthread_create(&thread, NULL, tui_thread_main, this);
}

void Tui::stop() {
    if (!active) return;
    quit.store(true, std::memory_order_relaxed);
    pthread_join(thread, NULL);
    active = false;
    if (raw_term) {
        tcsetattr(STDIN_FILENO, TCSANOW, &orig_term);
        raw_term = false;
    }
    sigaction(SIGWINCH, &g_prev_winch, NULL);
    sigaction(SIGINT, &g_prev_int, NULL);
    const char* leave = "\033[?25h\033[?1049l";
    ssize_t r = write(STDOUT_FILENO, leave, strlen(leave));
    (void)r;
}

bool Tui::stop_requested() const { return stop_flag.load(std::memory_order_relaxed) || g_sigint != 0; }

void Tui::push_iter(int cur_it, long cur_steps, double cur_train, double cur_wall, double cur_progress, double cur_lr,
                    double cur_envwait, double cur_infer, double cur_learnwait, double cur_solved,
                    const EpisodeLog& el, const EpisodeLog rung_delta[4]) {
    std::lock_guard<std::mutex> lk(mu);
    it = cur_it;
    steps = cur_steps;
    train = cur_train;
    wall = cur_wall;
    progress = cur_progress;
    lr = cur_lr;
    envwait = cur_envwait;
    infer = cur_infer;
    learnwait = cur_learnwait;
    solved = cur_solved;

    IterSample smp = {cur_train, cur_steps, el, {rung_delta[0], rung_delta[1], rung_delta[2], rung_delta[3]}};
    win.push_back(smp);
    while (win.size() > 1 && cur_train - win.front().train > 3.0) win.pop_front();

    if (cur_train - last_hist_t >= 0.5 || hist.empty()) {
        EpisodeLog agg = {};
        EpisodeLog ragg[4] = {};
        for (const auto& s : win) {
            episode_log_add(&agg, &s.el, 1);
            for (int q = 0; q < 4; q++) episode_log_add(&ragg[q], &s.rung[q], 1);
        }
        double greedy = NAN;
        for (int q = 3; q >= 0; q--) {
            if (ragg[q].n > 0) {
                greedy = episode_log_score(&ragg[q]);
                break;
            }
        }
        double inst_sps = cur_steps / fmax(cur_train, 1e-9);
        if (win.size() >= 2 && cur_train > win.front().train + 1e-6)
            inst_sps = (double)(cur_steps - win.front().steps) / (cur_train - win.front().train);

        HistPoint hp;
        hp.t = cur_train;
        hp.score = episode_log_score(&agg);
        hp.greedy = greedy;
        hp.ret = agg.n > 0 ? agg.episode_return / agg.n : NAN;
        hp.len = agg.n > 0 ? agg.episode_length / agg.n : NAN;
        hp.sps = inst_sps;
        hp.env.resize(meta.stat_names.size(), NAN);
        if (agg.n > 0) {
            for (size_t i = 0; i < meta.stat_names.size(); i++) hp.env[i] = agg.stat[i] / agg.n;
        }
        hp.loss = latest_losses;
        hist.push_back(std::move(hp));
        last_hist_t = cur_train;

        if (hist.size() >= 512) {
            std::vector<HistPoint> comp;
            comp.reserve(256);
            auto avg2 = [](double a, double b) {
                if (isfinite(a) && isfinite(b)) return 0.5 * (a + b);
                return isfinite(a) ? a : b;
            };
            for (size_t i = 0; i + 1 < hist.size(); i += 2) {
                const auto& a = hist[i];
                const auto& b = hist[i + 1];
                HistPoint c;
                c.t = 0.5 * (a.t + b.t);
                c.score = avg2(a.score, b.score);
                c.greedy = avg2(a.greedy, b.greedy);
                c.ret = avg2(a.ret, b.ret);
                c.len = avg2(a.len, b.len);
                c.sps = avg2(a.sps, b.sps);
                c.env.resize(a.env.size());
                for (size_t k = 0; k < a.env.size(); k++) c.env[k] = avg2(a.env[k], b.env[k]);
                c.loss.resize(a.loss.size());
                for (size_t k = 0; k < a.loss.size(); k++) c.loss[k] = avg2(a.loss[k], b.loss[k]);
                comp.push_back(std::move(c));
            }
            hist = std::move(comp);
        }
    }
}

void Tui::push_losses(const std::vector<double>& vals) {
    std::lock_guard<std::mutex> lk(mu);
    latest_losses = vals;
    if (!hist.empty()) hist.back().loss = vals;
}

void Tui::set_eval(int total) {
    eval_done.store(0, std::memory_order_relaxed);
    eval_total.store(total, std::memory_order_relaxed);
    in_eval.store(true, std::memory_order_relaxed);
}

void Tui::eval_progress(int done, int total) {
    eval_total.store(total, std::memory_order_relaxed);
    eval_done.store(done, std::memory_order_relaxed);
}

void Tui::note(const char* fmt, ...) {
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    std::lock_guard<std::mutex> lk(mu);
    status_note = b;
}

void Tui::render_frame() {
    struct winsize ws = {};
    int cols = (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 20) ? (int)ws.ws_col : 104;
    int term_rows = (ws.ws_row > 10) ? (int)ws.ws_row : 36;
    int box_w = std::min(std::max(cols, 56), 124);
    if (cols < 56) box_w = std::max(cols, 36);
    int inner = box_w - 2;
    int content_w = inner - 2;
    bool wide = inner >= 92;

    bool color = getenv("NO_COLOR") == nullptr;
    TuiTheme th = color ? TuiTheme{"\033[0m", "\033[2m", "\033[1m", "\033[1;36m", "\033[1;32m", "\033[1;33m",
                                   "\033[1;35m", "\033[38;5;240m"}
                        : TuiTheme{"", "", "", "", "", "", "", ""};
    const char* bar_c = color ? "\033[36m" : "";
    const char* eval_c = color ? "\033[32m" : "";
    const char* chart_c = color ? "\033[36m" : "";
    const char* loss_c = color ? "\033[33m" : "";

    int snap_it, snap_prim, snap_loss;
    long snap_steps;
    double snap_train, snap_wall, snap_prog, snap_lr, snap_envw, snap_inf, snap_lwait, snap_solved;
    EpisodeLog agg = {};
    EpisodeLog ragg[4] = {};
    double win_dt = 0.0, inst_sps = 0.0;
    std::vector<double> snap_losses;
    std::vector<HistPoint> snap_hist;
    std::string snap_note;
    bool eval_mode = in_eval.load(std::memory_order_relaxed);
    int edone = eval_done.load(std::memory_order_relaxed);
    int etot = eval_total.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu);
        snap_it = it;
        snap_steps = steps;
        double now = now_mono();
        snap_wall = now - meta.t_start;
        snap_train = eval_mode ? train : fmax(train, now - meta.t_train0);
        snap_prog = progress;
        if (!eval_mode && meta.time_limit > 0) snap_prog = fmin(fmax(snap_prog, snap_train / meta.time_limit), 1.0);
        snap_lr = lr;
        snap_envw = envwait;
        snap_inf = infer;
        snap_lwait = learnwait;
        snap_solved = solved;
        snap_losses = latest_losses;
        snap_hist = hist;
        snap_note = status_note;
        snap_prim = primary_idx;
        snap_loss = loss_idx;
        for (const auto& s : win) {
            episode_log_add(&agg, &s.el, 1);
            for (int q = 0; q < 4; q++) episode_log_add(&ragg[q], &s.rung[q], 1);
        }
        if (win.size() >= 2 && win.back().train > win.front().train + 1e-6) {
            win_dt = win.back().train - win.front().train;
            inst_sps = (double)(win.back().steps - win.front().steps) / win_dt;
        } else {
            win_dt = fmax(train, 1e-9);
            inst_sps = (double)snap_steps / fmax(snap_train, 1e-9);
        }
    }

    double cur_score = episode_log_score(&agg);
    double cur_ret = agg.n > 0 ? agg.episode_return / agg.n : NAN;
    double cur_len = agg.n > 0 ? agg.episode_length / agg.n : NAN;
    double cur_greedy = NAN;
    for (int q = 3; q >= 0; q--) {
        if (ragg[q].n > 0) {
            cur_greedy = episode_log_score(&ragg[q]);
            break;
        }
    }
    double avg_sps = snap_steps / fmax(snap_train, 1e-9);
    double eps_rate = agg.n / fmax(win_dt, 1e-9);

    struct MetricItem {
        std::string name;
        double val;
    };
    struct MetricGroup {
        std::string label;
        std::vector<MetricItem> items;
    };
    std::vector<MetricGroup> mgroups;
    int max_key_len = 6;
    for (size_t i = 0; i < meta.stat_names.size(); i++) {
        const std::string& full = meta.stat_names[i];
        size_t slash = full.find('/');
        std::string grp = slash == std::string::npos ? "env" : full.substr(0, slash);
        std::string name = slash == std::string::npos ? full : full.substr(slash + 1);
        max_key_len = std::max(max_key_len, (int)name.size());
        size_t gi = 0;
        while (gi < mgroups.size() && mgroups[gi].label != grp) gi++;
        if (gi == mgroups.size()) mgroups.push_back({grp, {}});
        double v = agg.n > 0 ? agg.stat[i] / agg.n : NAN;
        mgroups[gi].items.push_back({name, v});
    }
    const int label_w = 7;
    const int val_w = 7;
    const int min_key_w = std::min(std::max(max_key_len, 6), 11);
    const int sep_w = 3;  // " │ "
    int m_ncols = std::max(1, (content_w - label_w + sep_w) / (min_key_w + 1 + val_w + sep_w));
    int cell_w = (content_w - label_w - sep_w * (m_ncols - 1)) / m_ncols;
    int key_w = std::max(4, cell_w - 1 - val_w);
    int metrics_rows = 0;
    if (!mgroups.empty()) {
        metrics_rows = 1;
        for (const auto& g : mgroups) metrics_rows += ((int)g.items.size() + m_ncols - 1) / m_ncols;
    }

    int fixed_rows = 1 + 3 + (wide ? 6 : 12) + 1;
    int avail_chart = term_rows - fixed_rows - metrics_rows;
    int chart_h = std::min(std::max(avail_chart, 3), 7);

    std::string prim_name;
    double prim_now = NAN;
    if (snap_prim == 0) prim_name = "score", prim_now = cur_score;
    else if (snap_prim == 1) prim_name = "greedy", prim_now = cur_greedy;
    else if (snap_prim == 2) prim_name = "return", prim_now = cur_ret;
    else if (snap_prim == 3) prim_name = "length", prim_now = cur_len;
    else {
        size_t si_idx = (size_t)(snap_prim - 4);
        prim_name = meta.stat_names[si_idx];
        prim_now = agg.n > 0 ? agg.stat[si_idx] / agg.n : NAN;
    }

    std::string loss_name;
    double loss_now = NAN;
    if (snap_loss < (int)meta.log_names.size()) {
        loss_name = meta.log_names[(size_t)snap_loss];
        loss_now = snap_losses[(size_t)snap_loss];
    } else {
        loss_name = "sps";
        loss_now = inst_sps;
    }

    std::vector<double> ts, pvals, lvals;
    ts.reserve(snap_hist.size());
    pvals.reserve(snap_hist.size());
    lvals.reserve(snap_hist.size());
    double prim_best = isfinite(prim_now) ? prim_now : -INFINITY;
    double loss_min = isfinite(loss_now) ? loss_now : INFINITY;
    for (const auto& h : snap_hist) {
        ts.push_back(h.t);
        double pv = NAN;
        if (snap_prim == 0) pv = h.score;
        else if (snap_prim == 1) pv = h.greedy;
        else if (snap_prim == 2) pv = h.ret;
        else if (snap_prim == 3) pv = h.len;
        else pv = h.env[(size_t)(snap_prim - 4)];
        pvals.push_back(pv);
        if (isfinite(pv)) prim_best = fmax(prim_best, pv);

        double lv = snap_loss < (int)h.loss.size() ? h.loss[(size_t)snap_loss] : h.sps;
        lvals.push_back(lv);
        if (isfinite(lv)) loss_min = fmin(loss_min, lv);
    }

    std::string s;
    s.reserve(8192);
    s += "\033[?2026h\033[H";

    {
        char title_meta[128];
        snprintf(title_meta, sizeof(title_meta), "%s %s · %d×%d/M%d", meta.trunk.c_str(), si((double)meta.params).c_str(),
                 meta.N, meta.T, meta.M);
        char right_hdr[80];
        double pct = eval_mode ? (etot > 0 ? (double)edone / etot : 1.0) : snap_prog;
        if (eval_mode) snprintf(right_hdr, sizeof(right_hdr), "EVAL %d/%d", edone, etot);
        else snprintf(right_hdr, sizeof(right_hdr), "%5.1f%%  it %d/%d", 100.0 * pct, snap_it, meta.iters);

        int env_len = utf8_vis(meta.env_name.c_str());
        int meta_vis = utf8_vis(title_meta);
        int rh_len = (int)strlen(right_hdr);
        bool show_meta = inner - env_len - meta_vis - rh_len - 22 >= 0;
        int left_vis = env_len + (show_meta ? 3 + meta_vis : 0);
        int bar_w = std::max(8, std::min(22, inner - left_vis - rh_len - 10));
        int full = (int)lround(fmin(fmax(pct, 0.0), 1.0) * bar_w);
        int mid_dash = std::max(1, inner - left_vis - bar_w - rh_len - 7);

        put(s, "%s╭─ %s%s%s", th.brd, th.cyn, meta.env_name.c_str(), th.rst);
        if (show_meta) put(s, " %s· %s%s", th.dim, title_meta, th.rst);
        put(s, "%s ", th.brd);
        for (int i = 0; i < mid_dash; i++) s += "─";
        put(s, " %s", eval_mode ? eval_c : (pct >= 0.999 ? eval_c : bar_c));
        for (int i = 0; i < full; i++) s += "━";
        put(s, "%s", th.brd);
        for (int i = 0; i < bar_w - full; i++) s += "─";
        put(s, " %s%s%s ─╮%s\033[K\n", eval_mode ? th.grn : th.bld, right_hdr, th.brd, th.rst);
    }

    {
        char psum[96];
        if (snap_prim == 0 && isfinite(cur_greedy)) {
            snprintf(psum, sizeof(psum), "now %s · grd %s · best %s", fmt_val(prim_now).c_str(),
                     fmt_val(cur_greedy).c_str(), isfinite(prim_best) ? fmt_val(prim_best).c_str() : "-");
        } else {
            snprintf(psum, sizeof(psum), "now %s · best %s", fmt_val(prim_now).c_str(),
                     isfinite(prim_best) ? fmt_val(prim_best).c_str() : "-");
        }
        if (wide) {
            int cw = (content_w - 3) / 2;
            int rw = content_w - 3 - cw;
            char lsum[96];
            if (snap_loss < (int)meta.log_names.size())
                snprintf(lsum, sizeof(lsum), "now %s · min %s", fmt_val(loss_now).c_str(),
                         isfinite(loss_min) ? fmt_val(loss_min).c_str() : "-");
            else
                snprintf(lsum, sizeof(lsum), "now %s/s · avg %s/s", si(inst_sps).c_str(), si(avg_sps).c_str());

            auto left_c = draw_braille_chart(prim_name, psum, ts, pvals, cw, chart_h, chart_c, th);
            auto right_c = draw_braille_chart(loss_name, lsum, ts, lvals, rw, chart_h, loss_c, th);
            for (size_t i = 0; i < left_c.size(); i++) {
                LineBuf row;
                row.buf = left_c[i].buf;
                row.vis = left_c[i].vis;
                row.add("", th.rst, "   ", 3);
                row.buf += right_c[i].buf;
                row.vis += right_c[i].vis;
                box_line(s, th, inner, row);
            }
        } else {
            auto ch = draw_braille_chart(prim_name, psum, ts, pvals, content_w, chart_h, chart_c, th);
            for (const auto& ln : ch) box_line(s, th, inner, ln);
        }
    }

    int split_lw = wide ? (inner - 5) / 2 : content_w;
    int split_rw = wide ? (inner - 5) - split_lw : content_w;
    std::vector<LineBuf> rt_lines, lrn_lines;
    {
        double eta = snap_prog > 1e-4 ? snap_train * (1.0 - snap_prog) / snap_prog : NAN;
        LineBuf l0;
        l0.add(th.dim, th.rst, "time  ");
        l0.addf(th.bld, th.rst, "%-7s", fmt_dur(snap_wall).c_str());
        l0.add(th.dim, th.rst, " eta ");
        l0.addf("", th.rst, "%-7s", fmt_dur(eta).c_str());
        if (snap_solved >= 0 && l0.vis + 14 <= split_lw) {
            l0.add(th.grn, th.rst, " solved ");
            l0.add(th.grn, th.rst, fmt_dur(snap_solved).c_str());
        }
        rt_lines.push_back(std::move(l0));

        LineBuf l1;
        l1.add(th.dim, th.rst, "steps ");
        std::string st = si((double)snap_steps) + "/" + si((double)meta.total_steps);
        l1.add("", th.rst, st.c_str());
        l1.pad(std::min(split_lw - 14, 21));
        l1.add(th.dim, th.rst, " sps ");
        l1.addf(th.cyn, th.rst, "%s/s", si(inst_sps).c_str());
        rt_lines.push_back(std::move(l1));

        LineBuf l2;
        l2.add(th.dim, th.rst, "ep/s  ");
        l2.addf("", th.rst, "%-7s", si(eps_rate).c_str());
        l2.add(th.dim, th.rst, " ret ");
        l2.addf("", th.rst, "%-7s", fmt_val(cur_ret).c_str());
        l2.add(th.dim, th.rst, " len ");
        l2.addf("", th.rst, "%s", isfinite(cur_len) ? fmt_val(cur_len).c_str() : "-");
        rt_lines.push_back(std::move(l2));

        double t_tot = fmax(snap_train, 1e-9);
        double f_env = fmin(fmax(snap_envw / t_tot, 0.0), 1.0);
        double f_inf = fmin(fmax(snap_inf / t_tot, 0.0), 1.0 - f_env);
        double f_lrn = fmin(fmax(snap_lwait / t_tot, 0.0), 1.0 - f_env - f_inf);
        int pbar = std::min(28, std::max(10, split_lw - 10));
        int w_env = (int)lround(f_env * pbar);
        int w_inf = (int)lround(f_inf * pbar);
        int w_lrn = (int)lround(f_lrn * pbar);
        if (w_env + w_inf + w_lrn > pbar) w_lrn = std::max(0, pbar - w_env - w_inf);
        int w_oth = std::max(0, pbar - w_env - w_inf - w_lrn);

        LineBuf l3;
        l3.add(th.dim, th.rst, "pipe  ");
        l3.add(th.brd, th.rst, "[");
        auto add_seg = [&](const char* col, const char* ch, int w) {
            if (w <= 0) return;
            std::string b;
            for (int i = 0; i < w; i++) b += ch;
            l3.add(col, th.rst, b.c_str(), w);
        };
        add_seg(th.cyn, "█", w_env);
        add_seg(th.ylw, "▓", w_inf);
        add_seg(th.mag, "▒", w_lrn);
        add_seg(th.dim, "░", w_oth);
        l3.add(th.brd, th.rst, "]");
        rt_lines.push_back(std::move(l3));

        LineBuf l4;
        l4.add("", th.rst, "      ", 6);
        l4.addf(th.cyn, th.rst, "env %.0f%%", 100.0 * f_env);
        l4.add("", th.rst, "  ");
        l4.addf(th.ylw, th.rst, "inf %.0f%%", 100.0 * f_inf);
        l4.add("", th.rst, "  ");
        l4.addf(th.mag, th.rst, "lrn %.0f%%", 100.0 * f_lrn);
        rt_lines.push_back(std::move(l4));
    }

    {
        LineBuf r0;
        for (size_t i = 0; i < meta.log_names.size(); i++) {
            std::string v = fmt_val(snap_losses[i]);
            int add_w = (i ? 2 : 0) + (int)meta.log_names[i].size() + 1 + (int)v.size();
            if (r0.vis + add_w > split_rw - 10) break;
            if (i) r0.add("", th.rst, "  ");
            r0.add(th.dim, th.rst, meta.log_names[i].c_str());
            r0.add("", th.rst, " ");
            r0.add("", th.rst, v.c_str());
        }
        if (isfinite(snap_lr)) {
            std::string lrs = fmt_val(snap_lr);
            if (r0.vis + 5 + (int)lrs.size() <= split_rw) {
                r0.add("", th.rst, "  ");
                r0.add(th.dim, th.rst, "lr ");
                r0.add("", th.rst, lrs.c_str());
            }
        }
        lrn_lines.push_back(std::move(r0));

        auto e_at = [&](long row) {
            return meta.eps_ratio < 1.0 && meta.N > 1
                       ? meta.eps_max * pow(meta.eps_ratio, (double)row / (meta.N - 1))
                       : meta.eps_max;
        };
        for (int q = 0; q < 4; q++) {
            LineBuf rq;
            double e_hi = e_at((long)q * meta.N / 4);
            double e_lo = e_at((long)(q + 1) * meta.N / 4 - 1);
            std::string erng = fmt_val(e_hi) + ".." + fmt_val(e_lo);
            rq.add(th.dim, th.rst, "ε ", 2);
            rq.addf(q == 3 ? th.grn : th.dim, th.rst, "%-14s", erng.c_str());
            double sc = ragg[q].n > 0 ? episode_log_score(&ragg[q]) : NAN;
            double ln = ragg[q].n > 0 ? ragg[q].episode_length / ragg[q].n : NAN;
            rq.add(th.dim, th.rst, " score ");
            rq.addf(q == 3 ? th.grn : "", th.rst, "%-6s", fmt_val(sc).c_str());
            if (rq.vis + 11 <= split_rw) {
                rq.add(th.dim, th.rst, " len ");
                rq.addf(q == 3 ? th.grn : "", th.rst, "%-5s", fmt_val(ln).c_str());
            }
            if (q == 3 && rq.vis + 2 <= split_rw) rq.add(th.grn, th.rst, " ◀", 2);
            lrn_lines.push_back(std::move(rq));
        }
    }

    if (wide) {
        put(s, "%s├─ %sruntime%s ", th.brd, th.dim, th.brd);
        for (int i = 0; i < std::max(0, split_lw + 2 - 10); i++) s += "─";
        put(s, "┬─ %slearner & ε-ladder%s ", th.dim, th.brd);
        for (int i = 0; i < std::max(0, split_rw + 2 - 21); i++) s += "─";
        put(s, "┤%s\033[K\n", th.rst);
        for (size_t i = 0; i < 5; i++) {
            put(s, "%s│%s ", th.brd, th.rst);
            s += rt_lines[i].buf;
            if (rt_lines[i].vis < split_lw) s.append((size_t)(split_lw - rt_lines[i].vis), ' ');
            put(s, " %s│%s ", th.brd, th.rst);
            s += lrn_lines[i].buf;
            if (lrn_lines[i].vis < split_rw) s.append((size_t)(split_rw - lrn_lines[i].vis), ' ');
            put(s, " %s│%s\033[K\n", th.brd, th.rst);
        }
    } else {
        box_rule(s, th, inner, "runtime");
        for (const auto& ln : rt_lines) box_line(s, th, inner, ln);
        box_rule(s, th, inner, "learner & ε-ladder");
        for (const auto& ln : lrn_lines) box_line(s, th, inner, ln);
    }

    if (!mgroups.empty()) {
        if (wide) {
            put(s, "%s├─ %smetrics%s ", th.brd, th.dim, th.brd);
            for (int i = 0; i < std::max(0, split_lw + 2 - 10); i++) s += "─";
            put(s, "┴");
            for (int i = 0; i < std::max(0, split_rw + 2); i++) s += "─";
            put(s, "┤%s\033[K\n", th.rst);
        } else {
            box_rule(s, th, inner, "metrics");
        }
        int emitted = 0;
        int max_m_rows = std::max(2, term_rows - (1 + chart_h + 3 + (wide ? 6 : 12) + 2));
        for (const auto& g : mgroups) {
            for (size_t idx = 0; idx < g.items.size(); idx += (size_t)m_ncols) {
                if (emitted >= max_m_rows) break;
                LineBuf row;
                if (idx == 0) row.addf(th.cyn, th.rst, "%-6.6s ", g.label.c_str());
                else row.add("", th.rst, "       ", 7);
                for (int c = 0; c < m_ncols; c++) {
                    if (c > 0) row.add(th.brd, th.rst, " │ ", 3);
                    size_t j = idx + (size_t)c;
                    if (j < g.items.size()) {
                        const auto& itm = g.items[j];
                        std::string nm = (int)itm.name.size() > key_w ? itm.name.substr(0, (size_t)key_w) : itm.name;
                        std::string vs = fmt_val(itm.val);
                        if ((int)vs.size() > val_w) vs = vs.substr(0, (size_t)val_w);
                        bool dim_v = !isfinite(itm.val) || itm.val == 0.0;
                        row.addf(th.dim, th.rst, "%-*s ", key_w, nm.c_str());
                        row.addf(dim_v ? th.dim : "", th.rst, "%*s", val_w, vs.c_str());
                    } else {
                        row.pad(row.vis + cell_w);
                    }
                }
                box_line(s, th, inner, row);
                emitted++;
            }
        }
    }

    {
        char keys_buf[128];
        if (wide)
            snprintf(keys_buf, sizeof(keys_buf), "[m] %s  [l] %s  [q] stop+eval", prim_name.c_str(), loss_name.c_str());
        else
            snprintf(keys_buf, sizeof(keys_buf), "[m] %s  [q] stop", prim_name.c_str());
        int klen = (int)strlen(keys_buf);
        int nlen = (int)snap_note.size();
        int rem = inner - klen - 3 - (nlen > 0 ? nlen + 3 : 0);
        put(s, "%s╰─ %s%s%s ", th.brd, th.dim, keys_buf, th.brd);
        if (nlen > 0 && rem >= 1) {
            for (int i = 0; i < rem; i++) s += "─";
            put(s, " %s%s%s ─╯%s\033[K\n", th.ylw, snap_note.c_str(), th.brd, th.rst);
        } else {
            for (int i = 0; i < std::max(0, inner - klen - 3); i++) s += "─";
            put(s, "╯%s\033[K\n", th.rst);
        }
    }
    s += "\033[J\033[?2026l";
    ssize_t r = write(STDOUT_FILENO, s.data(), s.size());
    (void)r;
}

static std::string jesc(const char* s) {
    std::string o;
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') o += '\\', o += *s;
        else if (*s == '\n') o += "\\n";
        else o += *s;
    }
    return o;
}

static void jnum(FILE* f, double v) {
    if (isfinite(v)) fprintf(f, "%.9g", v);
    else fputs("null", f);
}

void log_line(const LogTick& k) {
    printf("it %4d | steps %9ld | %6.2fs | sps %8.0f | score %7.2f (n %5.0f) |", k.it, k.steps, k.wall, k.sps,
           k.score, k.n);
    for (const auto& kv : k.stats) printf(" %s %.3g", kv.first.c_str(), kv.second);
    printf("\n");
    if (!k.env_stats.empty()) {
        bool any = false;
        for (const auto& kv : k.env_stats)
            if (isfinite(kv.second)) {
                any = true;
                break;
            }
        if (any) {
            printf("     | env:");
            for (const auto& kv : k.env_stats)
                if (isfinite(kv.second)) printf(" %s %.3g", kv.first.c_str(), kv.second);
            printf("\n");
        }
    }
    if (!isnan(k.lr)) printf("     | lr %.3g\n", k.lr);
    fflush(stdout);
}

void JsonlLogger::open(const char* path, const char* env_name, const Config* cfg, long params, size_t launches,
                       long arena_bytes) {
    if (!path || strcmp(path, "none") == 0) return;
    f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "jsonl: cannot open %s\n", path);
        exit(1);
    }
    fprintf(f, "{\"event\":\"start\",\"env\":\"%s\",\"params\":%ld,\"launches\":%zu,\"arena_bytes\":%ld,\"config\":{",
            jesc(env_name).c_str(), params, launches, arena_bytes);
    bool first = true;
    for (int i = 0; i < cfg->n; i++) {
        if (strncmp(cfg->key[i], "sweep.", 6) == 0) continue;
        if (!first) fputc(',', f);
        first = false;
        fprintf(f, "\"%s\":\"%s\"", jesc(cfg->key[i]).c_str(), jesc(cfg->val[i]).c_str());
    }
    fputs("}}\n", f);
    fflush(f);
}

void JsonlLogger::tick(const LogTick& k) {
    if (!f) return;
    fprintf(f, "{\"event\":\"tick\",\"it\":%d,\"steps\":%ld,\"wall\":", k.it, k.steps);
    jnum(f, k.wall);
    fputs(",\"train\":", f);
    jnum(f, k.train);
    fputs(",\"sps\":", f);
    jnum(f, k.sps);
    fputs(",\"score\":", f);
    jnum(f, k.score);
    fputs(",\"n\":", f);
    jnum(f, k.n);
    fputs(",\"return\":", f);
    jnum(f, k.ret);
    fputs(",\"length\":", f);
    jnum(f, k.len);
    for (const auto& kv : k.stats) {
        fprintf(f, ",\"%s\":", jesc(kv.first.c_str()).c_str());
        jnum(f, kv.second);
    }
    if (!k.env_stats.empty()) {
        fputs(",\"env\":{", f);
        for (size_t i = 0; i < k.env_stats.size(); i++) {
            if (i) fputc(',', f);
            fprintf(f, "\"%s\":", jesc(k.env_stats[i].first.c_str()).c_str());
            jnum(f, k.env_stats[i].second);
        }
        fputc('}', f);
    }
    if (!isnan(k.lr)) {
        fputs(",\"lr\":", f);
        jnum(f, k.lr);
    }
    fputs("}\n", f);
    fflush(f);
}

void JsonlLogger::result(const std::vector<std::pair<std::string, double>>& kv) {
    if (!f) return;
    fputs("{\"event\":\"result\"", f);
    for (const auto& x : kv) {
        fprintf(f, ",\"%s\":", jesc(x.first.c_str()).c_str());
        jnum(f, x.second);
    }
    fputs("}\n", f);
    fflush(f);
}

int run_play(const EnvPlugin* ep, Config* c) {
    if (!ep->has_render) {
        fprintf(stderr, "play: %s defines no raylib renderer (ENV_RENDER) or raylib was not linked\n", ep->name);
        return 1;
    }
    void* envs = ep->alloc_envs(1);
    std::vector<unsigned char> obs_buf((size_t)ep->obs_size * (ep->obs_raw ? 1 : sizeof(float)), 0);
    std::vector<unsigned char> mask_buf((size_t)ep->mask_bytes, 0);
    std::vector<int> act((size_t)ep->action_dim, 0);
    float rew = 0.0f;
    unsigned char done = 0, trunc = 0;
    EnvIO io = {};
    if (ep->obs_raw) io.obs_u8 = obs_buf.data();
    else io.obs = (float*)obs_buf.data();
    io.action = act.data();
    io.reward = &rew;
    io.done = &done;
    io.trunc = &trunc;
    io.mask = ep->mask_bytes ? mask_buf.data() : NULL;
    ep->init(envs, 0, c, (uint32_t)cfg_int(c, "base.seed"), io);
    ep->render_init();
    const bool turn_based = ep->render_fps < 15;
    ep->set_target_fps(turn_based ? 60 : ep->render_fps);
    int last_act = -1, ep_num = 0;
    float last_rew = 0.0f;
    EpisodeLog prev_log = ep->read_log(envs, 0);
    while (!ep->window_should_close()) {
        if (!ep->render_busy && ep->key_pressed(ROE_KEY_R)) {
            ep->reset(envs, 0);
            last_act = -1;
            last_rew = 0.0f;
        }
        int ha = ep->human_action(envs, 0, act.data());
        if (ha < 0) {
            ep->reset(envs, 0);
            last_act = -1;
            last_rew = 0.0f;
        } else if (ha > 0) {
            ep->step_range(envs, 0, 1, NULL, 0);
            last_act = act[0];
            last_rew = rew;
            EpisodeLog cur_log = ep->read_log(envs, 0);
            if (cur_log.n > prev_log.n) {
                EpisodeLog delta = cur_log;
                episode_log_add(&delta, &prev_log, -1);
                prev_log = cur_log;
                ep_num++;
                printf("roe | play ep %d | score %.2f return %.2f length %.0f", ep_num, episode_log_score(&delta),
                       delta.episode_return, delta.episode_length);
                for (int s = 0; s < ep->stats_n; s++) printf(" %s %.3g", ep->stat_names[s], delta.stat[s]);
                printf("\n");
                fflush(stdout);
            }
        }
        ep->render(envs, 0, last_act, last_rew, ep_num + 1, "HUMAN PLAY");
    }
    ep->render_close();
    ep->free_envs(envs, 1);
    return 0;
}
