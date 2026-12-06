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

static void write_str(const char* s) {
    ssize_t r = write(STDOUT_FILENO, s, strlen(s));
    (void)r;
}

static void on_winch(int) { g_resized = 1; }
static void on_sigint(int) {
    if (g_sigint) {
        write_str("\033[?25h\033[?1049l");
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

    void add_rep(const char* color, const char* rst, const char* ch, int count) {
        if (count <= 0) return;
        if (color && *color) buf += color;
        for (int i = 0; i < count; i++) buf += ch;
        if (color && *color) buf += rst;
        vis += count;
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

static void append_rep(std::string& s, const char* ch, int n) {
    for (int i = 0; i < n; i++) s += ch;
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
    if (tlen > 0) put(s, " %s%s%s ", th.dim, title, th.brd);
    append_rep(s, "─", std::max(0, tlen > 0 ? inner - tlen - 3 : inner - 1));
    put(s, "┤%s\033[K\n", th.rst);
}

static std::vector<LineBuf> draw_braille_chart(const std::string& title, const std::string& summary,
                                               const std::vector<double>& times, const std::vector<double>& vals,
                                               int width, int rows, const char* line_color, const TuiTheme& th) {
    std::vector<LineBuf> out;
    out.reserve((size_t)rows + 3);

    LineBuf hdr;
    hdr.add(th.bld, th.rst, title.c_str(), utf8_vis(title.c_str()));
    int svis = utf8_vis(summary.c_str());
    if (width - hdr.vis - svis >= 2) {
        hdr.pad(width - svis);
        hdr.add(th.dim, th.rst, summary.c_str(), svis);
    }
    hdr.pad(width);
    out.push_back(std::move(hdr));

    const int gutter = 8, pw = std::max(8, width - gutter), px_w = pw * 2, px_h = rows * 4;
    double lo = INFINITY, hi = -INFINITY;
    int finite_n = 0;
    for (double v : vals)
        if (isfinite(v)) lo = fmin(lo, v), hi = fmax(hi, v), finite_n++;

    std::vector<uint8_t> cells((size_t)rows * pw, 0);
    static const uint8_t BIT[4][2] = {{0x01, 0x08}, {0x02, 0x10}, {0x04, 0x20}, {0x40, 0x80}};
    auto set_px = [&](int x, int y) {
        if (x >= 0 && x < px_w && y >= 0 && y < px_h) cells[(size_t)(y / 4) * pw + (x / 2)] |= BIT[y % 4][x % 2];
    };

    double t_max = times.empty() ? 0.0 : fmax(times.back(), 1e-9);
    if (finite_n > 0) {
        if (hi - lo < 1e-9) {
            double pad = fabs(hi) > 1e-6 ? fabs(hi) * 0.1 : 0.5;
            lo -= pad, hi += pad;
        }
        int prev_x = -1, prev_y = -1;
        for (size_t i = 0; i < vals.size(); i++) {
            if (!isfinite(vals[i])) { prev_x = -1; continue; }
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
            prev_x = x, prev_y = y;
        }
    }

    for (int r = 0; r < rows; r++) {
        LineBuf ln;
        if (finite_n > 0 && (r == 0 || r == rows - 1 || (rows >= 4 && r == rows / 2))) {
            double frac = rows > 1 ? 1.0 - (double)r / (rows - 1) : 0.5;
            std::string lbl = fmt_val(lo + frac * (hi - lo));
            if ((int)lbl.size() > 6) lbl.resize(6);
            ln.addf(th.dim, th.rst, "%6s ", lbl.c_str());
        } else {
            ln.add("", th.rst, "       ", 7);
        }
        ln.add(th.brd, th.rst, "┤", 1);
        if (finite_n == 0 && r == rows / 2) {
            const char* msg = "waiting for data...";
            int mlen = (int)strlen(msg);
            ln.pad(gutter + std::max(0, (pw - mlen) / 2));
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

    LineBuf ax;
    ax.add("", th.rst, "       ", 7);
    std::string bar = "└";
    append_rep(bar, "─", pw);
    ax.add(th.brd, th.rst, bar.c_str(), 1 + pw);
    ax.pad(width);
    out.push_back(std::move(ax));

    LineBuf xl;
    xl.add("", th.rst, "        ", 8);
    std::string t0 = "0s", t1 = fmt_dur(t_max * 0.5), t2 = fmt_dur(t_max);
    xl.add(th.dim, th.rst, t0.c_str());
    if (pw >= (int)(t0.size() + t1.size() + t2.size() + 6)) {
        xl.pad(8 + (pw - (int)t1.size()) / 2);
        xl.add(th.dim, th.rst, t1.c_str());
    }
    int end_pos = 8 + pw - (int)t2.size();
    if (end_pos > xl.vis) {
        xl.pad(end_pos);
        xl.add(th.dim, th.rst, t2.c_str());
    }
    xl.pad(width);
    out.push_back(std::move(xl));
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

static void set_sig(int sig, void (*fn)(int), struct sigaction* prev) {
    struct sigaction sa = {};
    sa.sa_handler = fn;
    sigemptyset(&sa.sa_mask);
    sigaction(sig, &sa, prev);
}

static void aggregate_win(const std::deque<Tui::IterSample>& win, long steps, double train, EpisodeLog* agg,
                          EpisodeLog ragg[4], double* greedy, double* inst_sps, double* win_dt) {
    for (const auto& s : win) {
        episode_log_add(agg, &s.el, 1);
        for (int q = 0; q < 4; q++) episode_log_add(&ragg[q], &s.rung[q], 1);
    }
    *greedy = NAN;
    for (int q = 3; q >= 0; q--)
        if (ragg[q].n > 0) { *greedy = episode_log_score(&ragg[q]); break; }
    bool span = win.size() >= 2 && win.back().train > win.front().train + 1e-6;
    *win_dt = span ? win.back().train - win.front().train : fmax(train, 1e-9);
    *inst_sps = span ? (double)(win.back().steps - win.front().steps) / *win_dt : (double)steps / fmax(train, 1e-9);
}

void Tui::start(const TuiMeta& m) {
    assert(!active);
    meta = m;
    latest_losses.assign(meta.log_names.size(), NAN);
    primary_idx = 0, loss_idx = 0;
    if (!meta.default_metric.empty() && meta.default_metric != "score" && meta.default_metric != "eval_score") {
        for (size_t i = 0; i < meta.stat_names.size(); i++)
            if (meta.stat_names[i] == meta.default_metric) { primary_idx = 4 + (int)i; break; }
    }

    g_resized = 0, g_sigint = 0;
    set_sig(SIGWINCH, on_winch, &g_prev_winch);
    set_sig(SIGINT, on_sigint, &g_prev_int);

    if (isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &orig_term) == 0) {
        struct termios raw = orig_term;
        raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
        raw.c_cc[VMIN] = 0, raw.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) raw_term = true;
    }

    write_str("\033[?1049h\033[?25l");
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
    write_str("\033[?25h\033[?1049l");
}

bool Tui::stop_requested() const { return stop_flag.load(std::memory_order_relaxed) || g_sigint != 0; }

void Tui::push_iter(int cur_it, long cur_steps, double cur_train, double cur_wall, double cur_progress, double cur_lr,
                    double cur_envwait, double cur_infer, double cur_learnwait, double cur_solved,
                    const EpisodeLog& el, const EpisodeLog rung_delta[4]) {
    std::lock_guard<std::mutex> lk(mu);
    it = cur_it, steps = cur_steps, train = cur_train, wall = cur_wall, progress = cur_progress;
    lr = cur_lr, envwait = cur_envwait, infer = cur_infer, learnwait = cur_learnwait, solved = cur_solved;

    win.push_back({cur_train, cur_steps, el, {rung_delta[0], rung_delta[1], rung_delta[2], rung_delta[3]}});
    while (win.size() > 1 && cur_train - win.front().train > 3.0) win.pop_front();
    if (cur_train - last_hist_t < 0.5 && !hist.empty()) return;

    EpisodeLog agg = {}, ragg[4] = {};
    double greedy = NAN, inst_sps = 0, win_dt = 0;
    aggregate_win(win, cur_steps, cur_train, &agg, ragg, &greedy, &inst_sps, &win_dt);

    HistPoint hp{cur_train, episode_log_score(&agg), greedy, agg.n > 0 ? agg.episode_return / agg.n : NAN,
                 agg.n > 0 ? agg.episode_length / agg.n : NAN, inst_sps,
                 std::vector<double>(meta.stat_names.size(), NAN), latest_losses};
    if (agg.n > 0)
        for (size_t i = 0; i < meta.stat_names.size(); i++) hp.env[i] = agg.stat[i] / agg.n;
    hist.push_back(std::move(hp));
    last_hist_t = cur_train;

    if (hist.size() < 512) return;
    std::vector<HistPoint> comp;
    comp.reserve(256);
    auto avg2 = [](double a, double b) { return isfinite(a) && isfinite(b) ? 0.5 * (a + b) : (isfinite(a) ? a : b); };
    auto avg_vec = [&](const std::vector<double>& a, const std::vector<double>& b) {
        std::vector<double> out(a.size());
        for (size_t k = 0; k < a.size(); k++) out[k] = avg2(a[k], b[k]);
        return out;
    };
    for (size_t i = 0; i + 1 < hist.size(); i += 2) {
        const auto &a = hist[i], &b = hist[i + 1];
        comp.push_back({0.5 * (a.t + b.t), avg2(a.score, b.score), avg2(a.greedy, b.greedy), avg2(a.ret, b.ret),
                        avg2(a.len, b.len), avg2(a.sps, b.sps), avg_vec(a.env, b.env), avg_vec(a.loss, b.loss)});
    }
    hist = std::move(comp);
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

static double pick_hist_val(const Tui::HistPoint& h, int prim) {
    if (prim == 0) return h.score;
    if (prim == 1) return h.greedy;
    if (prim == 2) return h.ret;
    if (prim == 3) return h.len;
    return h.env[(size_t)(prim - 4)];
}

struct Tui::Frame {
    struct MetricItem { std::string name; double val; };
    struct MetricGroup { std::string label; std::vector<MetricItem> items; };

    int inner = 0, content_w = 0, term_rows = 36, chart_h = 3;
    bool wide = false, eval_mode = false;
    TuiTheme th{};
    const char *bar_c = "", *eval_c = "", *chart_c = "", *loss_c = "";

    int snap_it = 0, snap_prim = 0, snap_loss = 0, edone = 0, etot = 0;
    long snap_steps = 0;
    double snap_train = 0, snap_wall = 0, snap_prog = 0, snap_lr = NAN;
    double snap_envw = 0, snap_inf = 0, snap_lwait = 0, snap_solved = -1;
    double inst_sps = 0, avg_sps = 0, eps_rate = 0;
    double cur_ret = NAN, cur_len = NAN, cur_greedy = NAN;
    double prim_now = NAN, prim_best = -INFINITY, loss_now = NAN, loss_min = INFINITY;
    EpisodeLog ragg[4] = {};
    std::vector<double> snap_losses, ts, pvals, lvals;
    std::string snap_note, prim_name, loss_name;
    std::vector<MetricGroup> mgroups;
    int m_ncols = 1, cell_w = 16, key_w = 6;
};

void Tui::render_header(std::string& s, const Frame& f) const {
    const TuiTheme& th = f.th;
    char title_meta[128], right_hdr[80];
    snprintf(title_meta, sizeof(title_meta), "%s %s · %d×%d/M%d", meta.trunk.c_str(), si((double)meta.params).c_str(),
             meta.N, meta.T, meta.M);
    double pct = f.eval_mode ? (f.etot > 0 ? (double)f.edone / f.etot : 1.0) : f.snap_prog;
    if (f.eval_mode) snprintf(right_hdr, sizeof(right_hdr), "EVAL %d/%d", f.edone, f.etot);
    else snprintf(right_hdr, sizeof(right_hdr), "%5.1f%%  it %d/%d", 100.0 * pct, f.snap_it, meta.iters);

    int env_len = utf8_vis(meta.env_name.c_str()), meta_vis = utf8_vis(title_meta), rh_len = (int)strlen(right_hdr);
    bool show_meta = f.inner - env_len - meta_vis - rh_len - 22 >= 0;
    int left_vis = env_len + (show_meta ? 3 + meta_vis : 0);
    int bar_w = std::max(8, std::min(22, f.inner - left_vis - rh_len - 10));
    int full = (int)lround(fmin(fmax(pct, 0.0), 1.0) * bar_w);
    int mid_dash = std::max(1, f.inner - left_vis - bar_w - rh_len - 7);

    put(s, "%s╭─ %s%s%s", th.brd, th.cyn, meta.env_name.c_str(), th.rst);
    if (show_meta) put(s, " %s· %s%s", th.dim, title_meta, th.rst);
    put(s, "%s ", th.brd);
    append_rep(s, "─", mid_dash);
    put(s, " %s", f.eval_mode || pct >= 0.999 ? f.eval_c : f.bar_c);
    append_rep(s, "━", full);
    put(s, "%s", th.brd);
    append_rep(s, "─", bar_w - full);
    put(s, " %s%s%s ─╮%s\033[K\n", f.eval_mode ? th.grn : th.bld, right_hdr, th.brd, th.rst);
}

void Tui::render_charts(std::string& s, const Frame& f) const {
    char psum[96];
    std::string p_best = isfinite(f.prim_best) ? fmt_val(f.prim_best) : "-";
    if (f.snap_prim == 0 && isfinite(f.cur_greedy))
        snprintf(psum, sizeof(psum), "now %s · grd %s · best %s", fmt_val(f.prim_now).c_str(),
                 fmt_val(f.cur_greedy).c_str(), p_best.c_str());
    else
        snprintf(psum, sizeof(psum), "now %s · best %s", fmt_val(f.prim_now).c_str(), p_best.c_str());

    if (!f.wide) {
        for (const auto& ln : draw_braille_chart(f.prim_name, psum, f.ts, f.pvals, f.content_w, f.chart_h, f.chart_c, f.th))
            box_line(s, f.th, f.inner, ln);
        return;
    }
    int cw = (f.content_w - 3) / 2, rw = f.content_w - 3 - cw;
    char lsum[96];
    if (f.snap_loss < (int)meta.log_names.size())
        snprintf(lsum, sizeof(lsum), "now %s · min %s", fmt_val(f.loss_now).c_str(),
                 isfinite(f.loss_min) ? fmt_val(f.loss_min).c_str() : "-");
    else
        snprintf(lsum, sizeof(lsum), "now %s/s · avg %s/s", si(f.inst_sps).c_str(), si(f.avg_sps).c_str());

    auto left_c = draw_braille_chart(f.prim_name, psum, f.ts, f.pvals, cw, f.chart_h, f.chart_c, f.th);
    auto right_c = draw_braille_chart(f.loss_name, lsum, f.ts, f.lvals, rw, f.chart_h, f.loss_c, f.th);
    for (size_t i = 0; i < left_c.size(); i++) {
        LineBuf row = left_c[i];
        row.add("", f.th.rst, "   ", 3);
        row.buf += right_c[i].buf;
        row.vis += right_c[i].vis;
        box_line(s, f.th, f.inner, row);
    }
}

void Tui::render_losses(std::string& s, const Frame& f) const {
    const TuiTheme& th = f.th;
    int split_lw = f.wide ? (f.inner - 5) / 2 : f.content_w;
    int split_rw = f.wide ? (f.inner - 5) - split_lw : f.content_w;
    std::vector<LineBuf> rt_lines(5), lrn_lines;

    double eta = f.snap_prog > 1e-4 ? f.snap_train * (1.0 - f.snap_prog) / f.snap_prog : NAN;
    rt_lines[0].add(th.dim, th.rst, "time  ");
    rt_lines[0].addf(th.bld, th.rst, "%-7s", fmt_dur(f.snap_wall).c_str());
    rt_lines[0].add(th.dim, th.rst, " eta ");
    rt_lines[0].addf("", th.rst, "%-7s", fmt_dur(eta).c_str());
    if (f.snap_solved >= 0 && rt_lines[0].vis + 14 <= split_lw) {
        rt_lines[0].add(th.grn, th.rst, " solved ");
        rt_lines[0].add(th.grn, th.rst, fmt_dur(f.snap_solved).c_str());
    }

    rt_lines[1].add(th.dim, th.rst, "steps ");
    rt_lines[1].add("", th.rst, (si((double)f.snap_steps) + "/" + si((double)meta.total_steps)).c_str());
    rt_lines[1].pad(std::min(split_lw - 14, 21));
    rt_lines[1].add(th.dim, th.rst, " sps ");
    rt_lines[1].addf(th.cyn, th.rst, "%s/s", si(f.inst_sps).c_str());

    rt_lines[2].add(th.dim, th.rst, "ep/s  ");
    rt_lines[2].addf("", th.rst, "%-7s", si(f.eps_rate).c_str());
    rt_lines[2].add(th.dim, th.rst, " ret ");
    rt_lines[2].addf("", th.rst, "%-7s", fmt_val(f.cur_ret).c_str());
    rt_lines[2].add(th.dim, th.rst, " len ");
    rt_lines[2].addf("", th.rst, "%s", isfinite(f.cur_len) ? fmt_val(f.cur_len).c_str() : "-");

    double t_tot = fmax(f.snap_train, 1e-9);
    double f_env = fmin(fmax(f.snap_envw / t_tot, 0.0), 1.0);
    double f_inf = fmin(fmax(f.snap_inf / t_tot, 0.0), 1.0 - f_env);
    double f_lrn = fmin(fmax(f.snap_lwait / t_tot, 0.0), 1.0 - f_env - f_inf);
    int pbar = std::min(28, std::max(10, split_lw - 10));
    int w_env = (int)lround(f_env * pbar), w_inf = (int)lround(f_inf * pbar);
    int w_lrn = std::min((int)lround(f_lrn * pbar), std::max(0, pbar - w_env - w_inf));
    int w_oth = std::max(0, pbar - w_env - w_inf - w_lrn);

    rt_lines[3].add(th.dim, th.rst, "pipe  ");
    rt_lines[3].add(th.brd, th.rst, "[");
    rt_lines[3].add_rep(th.cyn, th.rst, "█", w_env);
    rt_lines[3].add_rep(th.ylw, th.rst, "▓", w_inf);
    rt_lines[3].add_rep(th.mag, th.rst, "▒", w_lrn);
    rt_lines[3].add_rep(th.dim, th.rst, "░", w_oth);
    rt_lines[3].add(th.brd, th.rst, "]");

    rt_lines[4].add("", th.rst, "      ", 6);
    rt_lines[4].addf(th.cyn, th.rst, "env %.0f%%", 100.0 * f_env);
    rt_lines[4].addf(th.ylw, th.rst, "  inf %.0f%%", 100.0 * f_inf);
    rt_lines[4].addf(th.mag, th.rst, "  lrn %.0f%%", 100.0 * f_lrn);

    LineBuf r0;
    for (size_t i = 0; i < meta.log_names.size(); i++) {
        std::string v = fmt_val(f.snap_losses[i]);
        if (r0.vis + (i ? 2 : 0) + (int)meta.log_names[i].size() + 1 + (int)v.size() > split_rw - 10) break;
        if (i) r0.add("", th.rst, "  ");
        r0.add(th.dim, th.rst, meta.log_names[i].c_str());
        r0.addf("", th.rst, " %s", v.c_str());
    }
    if (isfinite(f.snap_lr)) {
        std::string lrs = fmt_val(f.snap_lr);
        if (r0.vis + 5 + (int)lrs.size() <= split_rw) {
            r0.add(th.dim, th.rst, "  lr ");
            r0.add("", th.rst, lrs.c_str());
        }
    }
    lrn_lines.push_back(std::move(r0));

    auto e_at = [&](long row) {
        return meta.eps_ratio < 1.0 && meta.N > 1 ? meta.eps_max * pow(meta.eps_ratio, (double)row / (meta.N - 1))
                                                  : meta.eps_max;
    };
    for (int q = 0; q < 4; q++) {
        LineBuf rq;
        std::string erng = fmt_val(e_at((long)q * meta.N / 4)) + ".." + fmt_val(e_at((long)(q + 1) * meta.N / 4 - 1));
        rq.add(th.dim, th.rst, "ε ", 2);
        rq.addf(q == 3 ? th.grn : th.dim, th.rst, "%-14s", erng.c_str());
        double sc = f.ragg[q].n > 0 ? episode_log_score(&f.ragg[q]) : NAN;
        double ln = f.ragg[q].n > 0 ? f.ragg[q].episode_length / f.ragg[q].n : NAN;
        rq.add(th.dim, th.rst, " score ");
        rq.addf(q == 3 ? th.grn : "", th.rst, "%-6s", fmt_val(sc).c_str());
        if (rq.vis + 11 <= split_rw) {
            rq.add(th.dim, th.rst, " len ");
            rq.addf(q == 3 ? th.grn : "", th.rst, "%-5s", fmt_val(ln).c_str());
        }
        if (q == 3 && rq.vis + 2 <= split_rw) rq.add(th.grn, th.rst, " ◀", 2);
        lrn_lines.push_back(std::move(rq));
    }

    if (f.wide) {
        put(s, "%s├─ %sruntime%s ", th.brd, th.dim, th.brd);
        append_rep(s, "─", std::max(0, split_lw - 8));
        put(s, "┬─ %slearner & ε-ladder%s ", th.dim, th.brd);
        append_rep(s, "─", std::max(0, split_rw - 19));
        put(s, "┤%s\033[K\n", th.rst);
        for (size_t i = 0; i < 5; i++) {
            put(s, "%s│%s %s", th.brd, th.rst, rt_lines[i].buf.c_str());
            s.append((size_t)std::max(0, split_lw - rt_lines[i].vis), ' ');
            put(s, " %s│%s %s", th.brd, th.rst, lrn_lines[i].buf.c_str());
            s.append((size_t)std::max(0, split_rw - lrn_lines[i].vis), ' ');
            put(s, " %s│%s\033[K\n", th.brd, th.rst);
        }
    } else {
        box_rule(s, th, f.inner, "runtime");
        for (const auto& ln : rt_lines) box_line(s, th, f.inner, ln);
        box_rule(s, th, f.inner, "learner & ε-ladder");
        for (const auto& ln : lrn_lines) box_line(s, th, f.inner, ln);
    }

    if (f.mgroups.empty()) return;
    if (f.wide) {
        put(s, "%s├─ %smetrics%s ", th.brd, th.dim, th.brd);
        append_rep(s, "─", std::max(0, split_lw - 8));
        s += "┴";
        append_rep(s, "─", std::max(0, split_rw + 2));
        put(s, "┤%s\033[K\n", th.rst);
    } else {
        box_rule(s, th, f.inner, "metrics");
    }
    int emitted = 0, max_m_rows = std::max(2, f.term_rows - (1 + f.chart_h + 3 + (f.wide ? 6 : 12) + 2));
    const int val_w = 7;
    for (const auto& g : f.mgroups) {
        for (size_t idx = 0; idx < g.items.size() && emitted < max_m_rows; idx += (size_t)f.m_ncols, emitted++) {
            LineBuf row;
            if (idx == 0) row.addf(th.cyn, th.rst, "%-6.6s ", g.label.c_str());
            else row.add("", th.rst, "       ", 7);
            for (int c = 0; c < f.m_ncols; c++) {
                if (c > 0) row.add(th.brd, th.rst, " │ ", 3);
                size_t j = idx + (size_t)c;
                if (j < g.items.size()) {
                    const auto& itm = g.items[j];
                    std::string nm = itm.name.substr(0, (size_t)f.key_w);
                    std::string vs = fmt_val(itm.val);
                    if ((int)vs.size() > val_w) vs.resize((size_t)val_w);
                    row.addf(th.dim, th.rst, "%-*s ", f.key_w, nm.c_str());
                    row.addf(!isfinite(itm.val) || itm.val == 0.0 ? th.dim : "", th.rst, "%*s", val_w, vs.c_str());
                } else {
                    row.pad(row.vis + f.cell_w);
                }
            }
            box_line(s, th, f.inner, row);
        }
    }
}

void Tui::render_footer(std::string& s, const Frame& f) const {
    const TuiTheme& th = f.th;
    char keys_buf[128];
    if (f.wide)
        snprintf(keys_buf, sizeof(keys_buf), "[m] %s  [l] %s  [q] stop+eval", f.prim_name.c_str(), f.loss_name.c_str());
    else
        snprintf(keys_buf, sizeof(keys_buf), "[m] %s  [q] stop", f.prim_name.c_str());
    int klen = (int)strlen(keys_buf), nlen = (int)f.snap_note.size();
    int rem = f.inner - klen - 3 - (nlen > 0 ? nlen + 3 : 0);
    put(s, "%s╰─ %s%s%s ", th.brd, th.dim, keys_buf, th.brd);
    if (nlen > 0 && rem >= 1) {
        append_rep(s, "─", rem);
        put(s, " %s%s%s ─╯%s\033[K\n", th.ylw, f.snap_note.c_str(), th.brd, th.rst);
    } else {
        append_rep(s, "─", std::max(0, f.inner - klen - 3));
        put(s, "╯%s\033[K\n", th.rst);
    }
}

void Tui::render_frame() {
    struct winsize ws = {};
    int cols = (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 20) ? (int)ws.ws_col : 104;
    int box_w = cols < 56 ? std::max(cols, 36) : std::min(cols, 124);
    bool color = getenv("NO_COLOR") == nullptr;

    Frame f;
    f.term_rows = (ws.ws_row > 10) ? (int)ws.ws_row : 36;
    f.inner = box_w - 2, f.content_w = f.inner - 2, f.wide = f.inner >= 92;
    f.th = color ? TuiTheme{"\033[0m", "\033[2m", "\033[1m", "\033[1;36m", "\033[1;32m", "\033[1;33m",
                            "\033[1;35m", "\033[38;5;240m"}
                 : TuiTheme{"", "", "", "", "", "", "", ""};
    f.bar_c = f.chart_c = color ? "\033[36m" : "";
    f.eval_c = color ? "\033[32m" : "";
    f.loss_c = color ? "\033[33m" : "";
    f.eval_mode = in_eval.load(std::memory_order_relaxed);
    f.edone = eval_done.load(std::memory_order_relaxed);
    f.etot = eval_total.load(std::memory_order_relaxed);

    EpisodeLog agg = {};
    double win_dt = 0.0;
    std::vector<HistPoint> snap_hist;
    {
        std::lock_guard<std::mutex> lk(mu);
        double now = now_mono();
        f.snap_it = it, f.snap_steps = steps, f.snap_wall = now - meta.t_start;
        f.snap_train = f.eval_mode ? train : fmax(train, now - meta.t_train0);
        f.snap_prog = (!f.eval_mode && meta.time_limit > 0) ? fmin(fmax(progress, f.snap_train / meta.time_limit), 1.0)
                                                            : progress;
        f.snap_lr = lr, f.snap_envw = envwait, f.snap_inf = infer, f.snap_lwait = learnwait, f.snap_solved = solved;
        f.snap_losses = latest_losses, snap_hist = hist, f.snap_note = status_note;
        f.snap_prim = primary_idx, f.snap_loss = loss_idx;
        aggregate_win(win, f.snap_steps, f.snap_train, &agg, f.ragg, &f.cur_greedy, &f.inst_sps, &win_dt);
    }

    double cur_score = episode_log_score(&agg);
    f.cur_ret = agg.n > 0 ? agg.episode_return / agg.n : NAN;
    f.cur_len = agg.n > 0 ? agg.episode_length / agg.n : NAN;
    f.avg_sps = f.snap_steps / fmax(f.snap_train, 1e-9);
    f.eps_rate = agg.n / fmax(win_dt, 1e-9);

    int max_key_len = 6;
    for (size_t i = 0; i < meta.stat_names.size(); i++) {
        const std::string& full = meta.stat_names[i];
        size_t slash = full.find('/');
        std::string grp = slash == std::string::npos ? "env" : full.substr(0, slash);
        std::string name = slash == std::string::npos ? full : full.substr(slash + 1);
        max_key_len = std::max(max_key_len, (int)name.size());
        size_t gi = 0;
        while (gi < f.mgroups.size() && f.mgroups[gi].label != grp) gi++;
        if (gi == f.mgroups.size()) f.mgroups.push_back({grp, {}});
        f.mgroups[gi].items.push_back({name, agg.n > 0 ? agg.stat[i] / agg.n : NAN});
    }
    const int label_w = 7, val_w = 7, sep_w = 3;
    f.m_ncols = std::max(1, (f.content_w - label_w + sep_w) / (std::min(std::max(max_key_len, 6), 11) + 1 + val_w + sep_w));
    f.cell_w = (f.content_w - label_w - sep_w * (f.m_ncols - 1)) / f.m_ncols;
    f.key_w = std::max(4, f.cell_w - 1 - val_w);
    int metrics_rows = f.mgroups.empty() ? 0 : 1;
    for (const auto& g : f.mgroups) metrics_rows += ((int)g.items.size() + f.m_ncols - 1) / f.m_ncols;
    f.chart_h = std::min(std::max(f.term_rows - (1 + 3 + (f.wide ? 6 : 12) + 1) - metrics_rows, 3), 7);

    static const char* kPrimNames[4] = {"score", "greedy", "return", "length"};
    if (f.snap_prim < 4) {
        f.prim_name = kPrimNames[f.snap_prim];
        const double vals[4] = {cur_score, f.cur_greedy, f.cur_ret, f.cur_len};
        f.prim_now = vals[f.snap_prim];
    } else {
        size_t si_idx = (size_t)(f.snap_prim - 4);
        f.prim_name = meta.stat_names[si_idx];
        f.prim_now = agg.n > 0 ? agg.stat[si_idx] / agg.n : NAN;
    }
    bool have_loss = f.snap_loss < (int)meta.log_names.size();
    f.loss_name = have_loss ? meta.log_names[(size_t)f.snap_loss] : "sps";
    f.loss_now = have_loss ? f.snap_losses[(size_t)f.snap_loss] : f.inst_sps;

    f.ts.reserve(snap_hist.size()), f.pvals.reserve(snap_hist.size()), f.lvals.reserve(snap_hist.size());
    f.prim_best = isfinite(f.prim_now) ? f.prim_now : -INFINITY;
    f.loss_min = isfinite(f.loss_now) ? f.loss_now : INFINITY;
    for (const auto& h : snap_hist) {
        f.ts.push_back(h.t);
        double pv = pick_hist_val(h, f.snap_prim);
        f.pvals.push_back(pv);
        if (isfinite(pv)) f.prim_best = fmax(f.prim_best, pv);
        double lv = f.snap_loss < (int)h.loss.size() ? h.loss[(size_t)f.snap_loss] : h.sps;
        f.lvals.push_back(lv);
        if (isfinite(lv)) f.loss_min = fmin(f.loss_min, lv);
    }

    std::string s = "\033[?2026h\033[H";
    s.reserve(8192);
    render_header(s, f);
    render_charts(s, f);
    render_losses(s, f);
    render_footer(s, f);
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

static void jfield(FILE* f, const char* key, double v) {
    fprintf(f, ",\"%s\":", jesc(key).c_str());
    jnum(f, v);
}

void log_line(const LogTick& k) {
    printf("it %4d | steps %9ld | %6.2fs | sps %8.0f | score %7.2f (n %5.0f) |", k.it, k.steps, k.wall, k.sps,
           k.score, k.n);
    for (const auto& kv : k.stats) printf(" %s %.3g", kv.first.c_str(), kv.second);
    printf("\n");
    bool has_env = false;
    for (const auto& kv : k.env_stats) has_env |= isfinite(kv.second);
    if (has_env) {
        printf("     | env:");
        for (const auto& kv : k.env_stats)
            if (isfinite(kv.second)) printf(" %s %.3g", kv.first.c_str(), kv.second);
        printf("\n");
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
        fprintf(f, "%s\"%s\":\"%s\"", first ? "" : ",", jesc(cfg->key[i]).c_str(), jesc(cfg->val[i]).c_str());
        first = false;
    }
    fputs("}}\n", f);
    fflush(f);
}

void JsonlLogger::tick(const LogTick& k) {
    if (!f) return;
    fprintf(f, "{\"event\":\"tick\",\"it\":%d,\"steps\":%ld", k.it, k.steps);
    jfield(f, "wall", k.wall), jfield(f, "train", k.train), jfield(f, "sps", k.sps);
    jfield(f, "score", k.score), jfield(f, "n", k.n), jfield(f, "return", k.ret), jfield(f, "length", k.len);
    for (const auto& kv : k.stats) jfield(f, kv.first.c_str(), kv.second);
    if (!k.env_stats.empty()) {
        fputs(",\"env\":{", f);
        for (size_t i = 0; i < k.env_stats.size(); i++) {
            fprintf(f, "%s\"%s\":", i ? "," : "", jesc(k.env_stats[i].first.c_str()).c_str());
            jnum(f, k.env_stats[i].second);
        }
        fputc('}', f);
    }
    if (!isnan(k.lr)) jfield(f, "lr", k.lr);
    fputs("}\n", f);
    fflush(f);
}

void JsonlLogger::result(const std::vector<std::pair<std::string, double>>& kv) {
    if (!f) return;
    fputs("{\"event\":\"result\"", f);
    for (const auto& x : kv) jfield(f, x.first.c_str(), x.second);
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
    auto do_reset = [&]() {
        ep->reset(envs, 0);
        last_act = -1;
        last_rew = 0.0f;
    };
    while (!ep->window_should_close()) {
        if (!ep->render_busy && ep->key_pressed(ROE_KEY_R)) do_reset();
        int ha = ep->human_action(envs, 0, act.data());
        if (ha < 0) {
            do_reset();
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
