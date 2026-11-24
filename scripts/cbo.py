#!/usr/bin/env python3
"""Cost-aware Bayesian optimization over RL training budgets.

Searches over config parameters and `train.time_limit` T (log scale) to
maximize score and minimize T among near-best configs (score >= best - delta).
Uses a learning-curve GP (BMGP) on rank-normal scores, noisy targets (Letham
et al. 2019), a logistic feasibility model, and a two-stage climb/cheap
acquisition schedule.

  python3 scripts/cbo.py --name g2048_cbo --env g2048 --t-min 5 --budget 30m
"""
import argparse, configparser, json, math, os, re, shlex, subprocess, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import norm, qmc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_TRANSITIONS = 1 << 21
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

DELTA = 0.02
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
KNEE_TOL = 0.01
FLOOR_MIN = 0.25
T_DRAWS = 4
R2 = 1.1
REFIT = 10
N_CAND = 4096
N_DRAWS = 128
N_INIT = 16
DUP_DIST = 0.05


def load_space(env):
    space = {}
    for path in (os.path.join(ROOT, "config", "default.ini"), os.path.join(ROOT, "config", f"{env}.ini")):
        cp = configparser.ConfigParser()
        if not cp.read(path):
            raise FileNotFoundError(path)
        space.update({sec[len("sweep."):]: dict(cp[sec]) for sec in cp.sections() if sec.startswith("sweep.")})
    space = {k: s for k, s in space.items() if s["dist"] != "fixed"}
    if not space:
        raise ValueError(f"no [sweep.*] sections in config/default.ini or config/{env}.ini")
    return space


def load_metric(env, override=None):
    metric = override
    if not metric:
        metric = "eval_score"
        for path in (os.path.join(ROOT, "config", "default.ini"), os.path.join(ROOT, "config", f"{env}.ini")):
            cp = configparser.ConfigParser()
            if not cp.read(path):
                raise FileNotFoundError(path)
            if cp.has_option("sweep", "metric"):
                metric = cp.get("sweep", "metric").split("#")[0].strip()
    return "eval_score" if metric == "score" else metric


def full_config(env, tuned=False):
    cp = configparser.ConfigParser()
    cp.read([os.path.join(ROOT, "config", "default.ini"), os.path.join(ROOT, "config", f"{env}.ini")]
            + ([os.path.join(ROOT, "config", "tuned", f"{env}.ini")] if tuned else []))
    return {f"{s}.{k}": v.split("#")[0].strip() for s in cp.sections()
            if s != "sweep" and not s.startswith("sweep.")
            for k, v in cp.items(s)}


def is_mingru(env, extra):
    trunk = full_config(env)["model.trunk"]
    for arg in extra:
        if arg.startswith("--model.trunk="):
            trunk = arg.split("=", 1)[1]
    return trunk == "mingru"


def log_int(x, lo, hi, step):
    a, b = step * math.ceil(lo / step), step * math.floor(hi / step)
    return int(min(max(step * round(x / step), a), b))


def divisors(n):
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return small + [n // d for d in reversed(small) if d * d != n]


def make_overrides(params, seq=False, space=None):
    space = space or {}
    n, t = params.get("vec.num_envs"), params.get("train.horizon")
    if n and t and n * t > MAX_TRANSITIONS:
        st = int(space.get("train.horizon", {}).get("step", 1))
        params["train.horizon"] = t = max(st, MAX_TRANSITIONS // n // st * st)
    if n and t and "train.minibatch_size" in params:
        seq = params.get("model.trunk", "mingru" if seq else "mlp") == "mingru"
        sizes = [t * d for d in divisors(n)] if seq else divisors(n * t)
        r = space.get("train.minibatch_size")
        if r:
            sizes = [s for s in sizes if float(r["min"]) <= s <= float(r["max"])] or sizes
        mb = params["train.minibatch_size"]
        params["train.minibatch_size"] = min(sizes, key=lambda s: abs(math.log(s / mb)))
        e, mb = params.get("train.epochs"), params["train.minibatch_size"]
        if e is not None and e * (n * t // mb) < 1:
            params["train.epochs"] = mb / (n * t) * 1.000001
    return params


def parse_result(out):
    m = re.search(r"^RESULT (.*)$", out, re.M)
    if not m:
        return None
    res = {k: float(v) for k, v in (kv.split("=") for kv in m.group(1).split())}
    ev = re.search(r"^roe \| eval \d+ episodes \(\d+ unfinished\) score \S+ return (\S+) length (\S+)", out, re.M)
    if ev:
        res["eval_return"], res["eval_length"] = float(ev.group(1)), float(ev.group(2))
    stats = re.search(r"^roe \| eval per episode:\s*(.*)$", out, re.M)
    if stats:
        toks = stats.group(1).split()
        assert len(toks) % 2 == 0, stats.group(1)
        for k, v in zip(toks[0::2], toks[1::2]):
            res[k] = float(v)
    env = re.search(r"^roe \| env (\S+)", out, re.M)
    res["env"] = env.group(1) if env else None
    return res


def extract_metric(res, metric):
    if metric not in res:
        if res.get("eval_episodes", 0) == 0:
            return None
        avail = sorted(k for k in res if k not in ("env", "wall"))
        sys.exit(f"metric '{metric}' not in ./roe output (available: {', '.join(avail)})")
    v = res[metric]
    return v if math.isfinite(v) else None


def run_trial(env, params, budget, seed, extra, timeout, binary):
    args = [binary, "train", f"--env={env}", f"--train.time_limit={budget}", "--train.total_steps=1e12",
            f"--base.seed={seed}", "--base.log_every=1000000", "--base.tuned=0"] + extra
    for k, v in params.items():
        args.append(f"--{k}={v}")
    t0 = time.time()
    log = os.path.join(ROOT, "logs", "trials.err")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a") as err:
        err.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {shlex.join(args)}\n")
        err.flush()
        try:
            p = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=err, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            err.write(f"--- end {time.strftime('%H:%M:%S')} timeout\n")
            return None, "timeout"
        err.write(f"--- end {time.strftime('%H:%M:%S')} exit {p.returncode}\n")
    res = parse_result(p.stdout)
    if res is None:
        return None, p.stdout[-500:]
    res["wall"] = time.time() - t0
    return res, None


# ------------------------------------------------------------------ space
class Space:
    """Encodes [sweep.*] sections of config/default.ini and config/<env>.ini into [0, 1] columns."""

    def __init__(self, spec, t_min, t_cap=None, t_ratio=math.sqrt(2), seq=False):
        self.seq = seq  # minGRU trunk minibatch sizing rule
        self.spec = spec
        self.items = []  # (key, dist, lo, hi, choice values or log_int step, col)
        col = 0
        for key, s in spec.items():
            d = s["dist"]
            if d == "choice":
                vals = [v.strip() for v in s["values"].split(",")]
                self.items.append((key, d, 0, 0, vals, col))
                col += len(vals)
                continue
            lo, hi = float(s["min"]), float(s["max"])
            self.items.append((key, d, lo, hi, int(s.get("step", 1)) if d == "log_int" else None, col))
            col += 2 if d == "log_or_off" else 1
        self.dx = col
        self.ratio, self.t_cap = t_ratio, t_cap
        self.dbl = int(round(math.log(2) / math.log(t_ratio)))  # levels per doubling
        if t_cap:
            levels = [t_cap]
            while levels[-1] / t_ratio >= t_min * 0.999:
                levels.append(levels[-1] / t_ratio)
            levels = levels[::-1]
        else:
            levels = [t_min * t_ratio ** k for k in range(2 * self.dbl + 1)]
        self.levels = np.array(levels)
        self.t_min = self.levels[0]
        self.t_ref = self.levels[-1]  # fixed scale of the log-T column (it can exceed 1 later)
        self.t_scale = math.log(self.t_ref / self.t_min) if len(self.levels) > 1 else 1.0
        self.dim = self.dx + 1

    def t_col(self, T):
        return np.log(np.asarray(T, dtype=float) / self.t_min) / self.t_scale

    def decode(self, u):
        p = {}
        for key, d, lo, hi, vals, c in self.items:
            v = float(np.clip(u[c], 0, 1))
            if d == "log":
                p[key] = math.exp(math.log(lo) + v * (math.log(hi) - math.log(lo)))
            elif d == "log_int":  # a continuous log column, rounded to a multiple of the step
                p[key] = log_int(math.exp(math.log(lo) + v * (math.log(hi) - math.log(lo))), lo, hi, vals)
            elif d == "uniform":
                p[key] = lo + v * (hi - lo)
            elif d in ("int", "pow2"):
                a, b = (lo, hi) if d == "int" else (math.log2(lo), math.log2(hi))
                n = int(round(b - a)) + 1
                k = min(int(v * n), n - 1)
                p[key] = int(round(a)) + k if d == "int" else 2 ** (int(round(a)) + k)
            elif d == "logit":  # 1 - x log-uniform on [1 - hi, 1 - lo]
                y = math.exp(math.log(1 - hi) + v * (math.log(1 - lo) - math.log(1 - hi)))
                p[key] = 1 - y
            elif d == "log_or_off":
                if u[c] < 0.5:
                    p[key] = 0.0
                else:
                    w = float(np.clip(u[c + 1], 0, 1))
                    p[key] = math.exp(math.log(lo) + w * (math.log(hi) - math.log(lo)))
            elif d == "choice":
                p[key] = vals[int(np.argmax(u[c:c + len(vals)]))]
        return p

    def in_range(self, key, v):
        """Whether v is a value of key's search space (log_or_off: 0 = off counts)."""
        _, d, lo, hi, vals, _ = next(it for it in self.items if it[0] == key)
        if d == "choice":
            return str(v) in vals
        if not isinstance(v, (int, float)):
            return False
        return (d == "log_or_off" and v == 0) or lo <= v <= hi

    def random_value(self, key, rng):
        """A uniform draw of key from its search space."""
        return self.decode(rng.random(self.dx))[key]

    def encode(self, p):
        u = np.zeros(self.dx)
        for key, d, lo, hi, vals, c in self.items:
            v = p[key]
            if d in ("log", "log_int", "logit") and not (v > 0 if d != "logit" else v < 1):
                raise ValueError(f"{key} = {v} cannot be encoded: its search space is {d} [{lo}, {hi}]")
            if d in ("log", "log_int"):
                u[c] = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
            elif d == "uniform":
                u[c] = (v - lo) / (hi - lo)
            elif d in ("int", "pow2"):
                a, b = (lo, hi) if d == "int" else (math.log2(lo), math.log2(hi))
                n = int(round(b - a)) + 1
                # a default outside the space (e.g. 0 = off) sits at the nearest level
                k = (int(v) if d == "int" else int(round(math.log2(max(v, lo))))) - int(round(a))
                u[c] = (min(max(k, 0), n - 1) + 0.5) / n
            elif d == "logit":
                u[c] = (math.log(1 - v) - math.log(1 - hi)) / (math.log(1 - lo) - math.log(1 - hi))
            elif d == "log_or_off":
                if v == 0:
                    u[c], u[c + 1] = 0.0, 0.5
                else:
                    u[c] = 1.0
                    u[c + 1] = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
            elif d == "choice":
                u[c + vals.index(str(v))] = 1.0
        return np.clip(u, 0, 1)

    def executable(self, u):
        """Decoded and repaired parameters (what actually runs)."""
        return make_overrides(self.decode(u), self.seq, self.spec)

    def canon(self, u):
        return self.encode(self.executable(u))

    def key(self, u):
        return tuple(np.round(self.canon(u), 6))

# --------------------------------------------------------------------- GP
class BMGP:
    """GP on standardized y with a learning-curve kernel:

        k((x,u),(x',u')) = k_x(x,x') * [s_level^2 + s_change^2 * min(phi(u), phi(u'))]
        u = log(T / T_floor) >= 0,   phi(u) = 1 - exp(-u / ell)

    k_x is a unit-variance ARD Matern-5/2 on the config columns; the bracket is a
    constant plus a Brownian motion in phi(u). Beyond the longest observed T the
    covariance with every observation no longer depends on u, so the posterior mean
    stays flat (a config's estimate persists) while the variance keeps growing
    (saturating through phi). Curves may rise, fall or plateau. Prior mean
    m0 + m1 phi(u), m1 fitted and free in sign; noise variance LogNormal(-4, 1).
    X columns: config (dx) then the space's log-T column t_col = log(T / t_min) / t_scale;
    u_off = -log(FLOOR_MIN), so u >= 0 for every T the search may propose."""

    def __init__(self, X, y, theta0=None, restart=True, t_scale=1.0, u_off=0.0):
        X = np.asarray(X, dtype=float)
        self.t_scale, self.u_off = t_scale, u_off
        self.Xc = torch.as_tensor(X[:, :-1])
        self.u = self._u(X[:, -1])
        self.ym, self.ys = float(np.mean(y)), float(np.std(y) + 1e-9)
        self.y = torch.as_tensor((np.asarray(y) - self.ym) / self.ys)
        self.dx = self.Xc.shape[1]
        self.d = self.dx + 1
        self.mu_ls = math.sqrt(2) + 0.5 * math.log(self.dx)  # Hvarfner et al. 2024
        self.n_th = self.dx + 6
        if theta0 is not None and len(theta0) != self.n_th:
            theta0 = None
        th0 = self._default() if theta0 is None else np.asarray(theta0, dtype=float)
        self.theta = self._fit(th0, restart or theta0 is None)
        self._cache()

    def _u(self, tcol):
        return torch.clamp(torch.as_tensor(np.asarray(tcol, dtype=float)) * self.t_scale + self.u_off, min=0.0)

    # theta: [log ls (dx), log s_level^2, log s_change^2, log ell, log noise, m0, m1]
    def _default(self):
        return np.r_[np.full(self.dx, self.mu_ls), math.log(0.5), math.log(0.5), math.log(2.0), -4.0, 0.0, 0.0]

    def _parts(self, th):
        dx = self.dx
        ls = torch.exp(th[:dx])
        s_l, s_c, ell, noise = torch.exp(th[dx]), torch.exp(th[dx + 1]), torch.exp(th[dx + 2]), torch.exp(th[dx + 3])
        return ls, s_l, s_c, ell, noise, th[dx + 4], th[dx + 5]

    @staticmethod
    def _kx(A, B, ls):
        d = torch.cdist(A / ls, B / ls).clamp_min(1e-12)
        s5 = math.sqrt(5.0) * d
        return (1 + s5 + s5 * s5 / 3) * torch.exp(-s5)

    def _K(self, Xa, ua, Xb, ub, ls, s_l, s_c, ell):
        pa, pb = 1 - torch.exp(-ua / ell), 1 - torch.exp(-ub / ell)
        return self._kx(Xa, Xb, ls) * (s_l + s_c * torch.minimum(pa[:, None], pb[None, :]))

    def _nlp(self, th_np):
        """Negative log posterior and its gradient (autograd)."""
        th = torch.tensor(th_np, dtype=torch.float64, requires_grad=True)
        ls, s_l, s_c, ell, noise, m0, m1 = self._parts(th)
        K = self._K(self.Xc, self.u, self.Xc, self.u, ls, s_l, s_c, ell)
        K = K + (noise + 1e-6) * torch.eye(len(self.y), dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        mean = m0 + m1 * (1 - torch.exp(-self.u / ell))
        r = (self.y - mean).unsqueeze(1)
        a = torch.cholesky_solve(r, L)
        nll = 0.5 * (r * a).sum() + torch.log(torch.diagonal(L)).sum()
        dx = self.dx
        prior = ((th[:dx] - self.mu_ls) ** 2).sum() / (2 * 3.0) \
            + (th[dx] - math.log(0.5)) ** 2 / 2 + (th[dx + 1] - math.log(0.5)) ** 2 / 2 \
            + (th[dx + 2] - math.log(2.0)) ** 2 / 2 + (th[dx + 3] + 4.0) ** 2 / 2 \
            + th[dx + 4] ** 2 / 2 + th[dx + 5] ** 2 / 2
        f = nll + prior
        f.backward()
        return float(f.detach()), th.grad.numpy().copy()

    def _fit(self, th0, restart=True):
        dx = self.dx
        bounds = [(-4, 6)] * dx + [(-8, 3), (-8, 3), (-4, 3), (-12, 1), (-3, 3), (-3, 3)]
        best = None
        for start in ((th0, self._default()) if restart else (th0,)):
            try:
                r = minimize(self._nlp, start, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
                if best is None or r.fun < best.fun:
                    best = r
            except (torch.linalg.LinAlgError, RuntimeError):  # Cholesky failure on a bad start
                continue
        if best is None:
            return self._default()
        return best.x

    def _cache(self):
        th = torch.as_tensor(self.theta)
        self.ls, self.s_l, self.s_c, self.ell, self.noise, self.m0, self.m1 = self._parts(th)
        K = self._K(self.Xc, self.u, self.Xc, self.u, self.ls, self.s_l, self.s_c, self.ell)
        K = K + (self.noise + 1e-6) * torch.eye(len(self.y), dtype=torch.float64)
        self.L = torch.linalg.cholesky(K)
        mean = self.m0 + self.m1 * (1 - torch.exp(-self.u / self.ell))
        self.alpha = torch.cholesky_solve((self.y - mean).unsqueeze(1), self.L)

    def predict(self, Xs):
        """Latent mean and variance in y units."""
        Xs = np.asarray(Xs, dtype=float)
        out_m, out_v = [], []
        with torch.no_grad():
            for i in range(0, len(Xs), 4096):
                xc = torch.as_tensor(Xs[i:i + 4096, :-1])
                us = self._u(Xs[i:i + 4096, -1])
                ks = self._K(xc, us, self.Xc, self.u, self.ls, self.s_l, self.s_c, self.ell)
                ps = 1 - torch.exp(-us / self.ell)
                mu = self.m0 + self.m1 * ps + (ks @ self.alpha).squeeze(1)
                v = torch.linalg.solve_triangular(self.L, ks.T, upper=False)
                prior_var = self.s_l + self.s_c * ps
                out_m.append(mu), out_v.append((prior_var - (v * v).sum(0)).clamp_min(1e-10))
        mu, var = torch.cat(out_m).numpy(), torch.cat(out_v).numpy()
        return mu * self.ys + self.ym, var * self.ys ** 2

    def latent_draws(self, S, rng):
        """S joint posterior draws of the latent (noise-free) scores at the observed runs,
        (n, S) in y units. The 1e-6 jitter counts as part of the latent here and in cond()."""
        with torch.no_grad():
            K0 = self._K(self.Xc, self.u, self.Xc, self.u, self.ls, self.s_l, self.s_c, self.ell)
            K0 = K0 + 1e-6 * torch.eye(len(self.y), dtype=torch.float64)
            self.L0 = torch.linalg.cholesky(K0)
            self.m_o = self.m0 + self.m1 * (1 - torch.exp(-self.u / self.ell))
            mean = self.m_o + (K0 @ self.alpha).squeeze(1)
            cov = K0 - K0 @ torch.cholesky_solve(K0, self.L)
            w, V = torch.linalg.eigh(0.5 * (cov + cov.T))
            eps = torch.as_tensor(rng.standard_normal((len(self.y), S)))
            F = mean[:, None] + V @ (w.clamp_min(0).sqrt()[:, None] * eps)
        return F.numpy() * self.ys + self.ym

    def cond(self, Xs, F):
        """Latent score at Xs given the observed runs' latents F (n, S, y units, from
        latent_draws): per-draw means (m, S) and the draw-independent variance (m,)."""
        Xs = np.asarray(Xs, dtype=float)
        Fn = torch.as_tensor((np.asarray(F) - self.ym) / self.ys) - self.m_o[:, None]
        out_m, out_v = [], []
        with torch.no_grad():
            for i in range(0, len(Xs), 4096):
                xc = torch.as_tensor(Xs[i:i + 4096, :-1])
                us = self._u(Xs[i:i + 4096, -1])
                ks = self._K(xc, us, self.Xc, self.u, self.ls, self.s_l, self.s_c, self.ell)
                ps = 1 - torch.exp(-us / self.ell)
                v = torch.linalg.solve_triangular(self.L0, ks.T, upper=False)
                A = torch.linalg.solve_triangular(self.L0.T, v, upper=True).T  # ks K0^-1
                out_m.append(self.m0 + self.m1 * ps[:, None] + A @ Fn)
                out_v.append((self.s_l + self.s_c * ps - (v * v).sum(0)).clamp_min(1e-10))
        mu, var = torch.cat(out_m).numpy(), torch.cat(out_v).numpy()
        return mu * self.ys + self.ym, var * self.ys ** 2


def log_ei(mu, var, best):
    """Exact log expected improvement (Ament et al. 2023)."""
    from scipy.special import erfcx
    sd = np.sqrt(var)
    z = (mu - best) / np.maximum(sd, 1e-12)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = np.log(norm.pdf(z[pos]) + z[pos] * norm.cdf(z[pos]))
    t = -z[~pos]
    out[~pos] = norm.logpdf(t) + np.log1p(-t * math.sqrt(math.pi / 2) * erfcx(t / math.sqrt(2)))
    return out + np.log(np.maximum(sd, 1e-300))


def log_mean_exp(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis) + np.log(np.mean(np.exp(a - m), axis=axis))


def rank_normal(y):
    """Scores -> normal quantiles of their ranks (ties share the mean rank), and the
    monotone map of any score onto that scale (piecewise linear between observed scores)."""
    from scipy.stats import rankdata
    y = np.asarray(y, dtype=float)
    z = norm.ppf((rankdata(y) - 0.5) / len(y))
    ys, idx = np.unique(y, return_index=True)
    return z, lambda v: float(np.interp(v, ys, z[idx]))


class Feasibility:
    def __init__(self, X, ok):
        self.model = None
        if ok.sum() >= 3 and (~ok).sum() >= 3:
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(C=1.0, max_iter=1000).fit(X, ok)

    def __call__(self, X):
        return np.ones(len(X)) if self.model is None else self.model.predict_proba(X)[:, 1]

# -------------------------------------------------------------- optimiser
class CBO:
    def __init__(self, space, budget, overhead=5.0, seed=0, log=print, warm=(), n_init=N_INIT):
        """warm: (u, T, why) run before initial design; why='default' runs without overrides."""
        self.sp, self.budget, self.overhead = space, budget, overhead
        self.warm_queue = [(np.asarray(u), float(T), why) for u, T, why in warm]
        self.rng = np.random.default_rng(seed)
        self.sobol = qmc.Sobol(space.dx, scramble=True, seed=seed)
        self.obs = []  # dicts: u (dx), T, y (None = failed), seed, cost, why, alpha
        self.spent = 0.0
        self.init_queue, self.n_ask, self.n_init = None, 0, n_init
        self.theta = None
        self.log = log
        self.state = {}
        # [successes, failures] per stage against best score at or below T
        self.sources, self._ref, self._alpha = {"climb": [0, 0], "cheap": [0, 0]}, None, None
        self.t_lo = float(space.t_min)

    # --- data
    def tell(self, u, T, y, cost, seed=None, why=""):
        self.obs.append({"u": np.asarray(u), "T": float(T), "y": None if y is None else float(y),
                         "seed": seed, "cost": float(cost), "why": why,
                         "alpha": self._alpha if why == "climb" else None,
                         "params": {} if why == "default" else self.sp.executable(u)})
        self.spent += cost
        if why in self.sources and self._ref is not None:
            self.sources[why][0 if (y is not None and y > self._ref) else 1] += 1
        self._ref = None

    def _xt(self, U, T):
        T = np.broadcast_to(np.asarray(T, dtype=float), (len(U),))
        return np.c_[U, self.sp.t_col(T)]

    def fits(self, T):
        return self.spent + T + self.overhead <= self.budget

    def _ladder(self):
        """Initial Sobol configs spread across T levels inversely to T (cheapest first)."""
        sp = self.sp
        lv = sp.levels
        n = max(self.n_init, len(lv))
        share = (1 / lv) / (1 / lv).sum() * (n - len(lv))
        count = 1 + np.floor(share).astype(int)
        for k in np.argsort(-(share - np.floor(share)))[:n - count.sum()]:
            count[k] += 1
        T = np.repeat(lv, count)
        return [(sp.canon(u), float(t)) for u, t in zip(self.sobol.random(n), T)]

    def _mutate(self, c, items):
        """Copy of encoded config c with the selected parameters perturbed."""
        u, rng = c.copy(), self.rng
        for key, d, lo, hi, vals, col in (self.sp.items[i] for i in items):
            if d in ("log", "log_int", "uniform", "logit"):
                v = u[col] + rng.normal(0, rng.choice((0.05, 0.15, 0.4)))
                u[col] = 1 - abs(1 - abs(v))
            elif d in ("int", "pow2"):
                n = int(round((hi - lo) if d == "int" else (math.log2(hi) - math.log2(lo)))) + 1
                k = min(int(u[col] * n), n - 1) + rng.choice((-1, 1)) * (2 if rng.random() < 0.25 else 1)
                u[col] = (min(max(k, 0), n - 1) + 0.5) / n
            elif d == "choice":
                cur = int(np.argmax(u[col:col + len(vals)]))
                new = rng.choice([j for j in range(len(vals)) if j != cur])
                u[col:col + len(vals)] = 0.0
                u[col + new] = 1.0
            elif d == "log_or_off":
                if u[col] >= 0.5 and rng.random() < 0.25:
                    u[col], u[col + 1] = 0.0, 0.5
                elif u[col] >= 0.5:
                    v = u[col + 1] + rng.normal(0, rng.choice((0.05, 0.15, 0.4)))
                    u[col + 1] = 1 - abs(1 - abs(v))
                elif rng.random() < 0.5:
                    u[col], u[col + 1] = 1.0, rng.random()
        return u

    def _candidates(self, centres, pc=None):
        """Sample N_CAND unseen configs via local/global mutations, crossovers, and Sobol draws."""
        sp, rng = self.sp, self.rng
        n_items = len(sp.items)
        ran = np.array([sp.canon(o["u"]) for o in self.obs]).reshape(-1, sp.dx)
        n_glob = N_CAND // 8
        n_cross = N_CAND // 6 if len(centres) > 1 else 0
        out = {}
        for _ in range(20):
            rows = []
            for _ in range(N_CAND - len(out) - n_glob * (not out)):
                c = centres[rng.choice(len(centres), p=pc)]
                if n_cross and rng.random() < n_cross / N_CAND:
                    c2 = centres[rng.choice(len(centres), p=pc)]
                    take = rng.random(n_items) < 0.5
                    c = c.copy()
                    for i in np.flatnonzero(take):
                        col, d, vals = sp.items[i][5], sp.items[i][1], sp.items[i][4]
                        w = len(vals) if d == "choice" else 2 if d == "log_or_off" else 1
                        c[col:col + w] = c2[col:col + w]
                k = int(round(math.exp(rng.uniform(0, math.log(n_items)))))
                rows.append(self._mutate(c, rng.choice(n_items, k, replace=False)))
            if not out:
                rows += list(self.sobol.random(n_glob))
            for u in rows:
                u = sp.canon(u)
                key = tuple(np.round(u, 6))
                if key in out or (len(ran) and np.sqrt(((ran - u) ** 2).sum(1)).min() < DUP_DIST):
                    continue
                out[key] = u
            if len(out) >= N_CAND * 0.95:
                break
        return np.array(list(out.values())).reshape(-1, sp.dx)

    def _overhead(self):
        """Median start-up overhead per run (cost - T)."""
        o = float(np.median([x["cost"] - x["T"] for x in self.obs])) if self.obs else self.overhead
        return max(o, 0.0)

    def _update_floor(self, ok):
        ys = [o["y"] for o in ok]
        best, tol = max(ys), KNEE_TOL * (max(ys) - min(ys))
        if best > min(ys) and self.t_lo / R2 >= FLOOR_MIN * self.sp.t_min * 0.999 and \
                any(o["T"] < self.t_lo * R2 * 0.999 and o["y"] >= best - tol for o in ok):
            self.t_lo /= R2

    def t_hi(self, near):
        """Longest climb T: R2 x longest run, capped if longest runs stopped setting records."""
        t_long = max(x["T"] for x in self.obs)
        top, at_long = -np.inf, []
        for x in self.obs:
            if x["y"] is None:
                continue
            if x["T"] >= t_long * (1 - 1e-9):
                at_long.append((x["y"], x["y"] > top))
            top = max(top, x["y"])
        saturated = any(y >= near for y, _ in at_long) and not any(rec for _, rec in at_long)
        return t_long * (1.0 if saturated else R2)

    def record_rate(self):
        """(r + 1) / (n + 1): records among near-best runs after the band was first reached."""
        ys = [o["y"] for o in self.obs if o["y"] is not None]
        band = max(ys) - DELTA * (max(ys) - min(ys))
        n = r = 0
        top, reached = -np.inf, False
        for y in ys:
            if reached and y >= band:
                n += 1
                r += y > top
            reached |= y >= band
            top = max(top, y)
        return (r + 1) / (n + 1)

    # --- the answer
    def answer(self):
        """Non-dominated runs: each beats every cheaper run."""
        ok = sorted((o for o in self.obs if o["y"] is not None), key=lambda o: (o["T"], -o["y"]))
        front, best = [], -np.inf
        for o in ok:
            if o["y"] > best:
                front.append(dict(u=o["u"], T=o["T"], score=o["y"]))
                best = o["y"]
        if not front:
            self.state = {}
            return
        ys = [o["y"] for o in ok]
        near = max(ys) - DELTA * (max(ys) - min(ys))
        cheap = min((o for o in ok if o["y"] >= near), key=lambda o: (o["T"], -o["y"]))
        self.state = dict(front=front, s_star=front[-1]["score"], t_top=front[-1]["T"], x_max=front[-1]["u"],
                          near=dict(u=cheap["u"], T=cheap["T"], score=cheap["y"]))

    # --- the decision
    def ask(self):
        sp = self.sp
        if self.warm_queue:
            return self.warm_queue.pop(0)
        if self.init_queue is None:
            self.init_queue = self._ladder()
        if self.init_queue:
            u, T = self.init_queue.pop(0)
            return u, T, "init"
        self.n_ask += 1
        self.answer()
        ok = [o for o in self.obs if o["y"] is not None]
        X = np.array([np.r_[o["u"], sp.t_col(o["T"])] for o in ok])
        y = np.array([o["y"] for o in ok])
        z, _ = rank_normal(y)
        gp = BMGP(X, z, self.theta, restart=self.theta is None or self.n_ask % REFIT == 0,
                  t_scale=sp.t_scale, u_off=-math.log(FLOOR_MIN))
        self.theta = gp.theta
        fails = [o for o in self.obs if o["y"] is None]
        XF = np.array([np.r_[o["u"], sp.t_col(o["T"])] for o in fails]).reshape(-1, sp.dim)
        feas = Feasibility(np.vstack([X, XF]), np.r_[np.ones(len(X), bool), np.zeros(len(fails), bool)])
        best = float(y.max())
        near = best - DELTA * float(y.max() - y.min())
        t_near = float(min(o["T"] for o in ok if o["y"] >= near))
        self._update_floor(ok)
        o = self._overhead()
        t_hi = self.t_hi(near)
        if sp.t_cap:
            t_hi = min(t_hi, sp.t_cap)
        F = gp.latent_draws(N_DRAWS, self.rng)
        T_ok = np.array([o["T"] for o in ok])
        f_best = F.max(0)
        f_near = f_best - DELTA * (f_best - F.min(0))
        t_near_s = np.array([T_ok[F[:, s] >= f_near[s]].min() for s in range(N_DRAWS)])
        p = self.record_rate()
        mode = "climb" if (self.rng.random() < p or t_near <= self.t_lo * 1.001
                           or t_near_s.max() <= self.t_lo * 1.001) else "cheap"
        centres = [(f["u"], f["T"]) for f in self.state.get("front", [])]
        w = np.array([f["score"] for f in self.state.get("front", [])]) - float(y.min())
        w = w / w.max() if w.max() > 0 else np.ones(len(w))
        U = self._candidates(np.array([u for u, _ in centres]), w / w.sum())
        t_cheap = min(t_near, float(t_near_s.max()))
        lo, hi = math.log(self.t_lo), math.log(t_hi if mode == "climb" else t_cheap)
        cu, ct = [], []
        for u in U:
            for t in np.exp(self.rng.uniform(lo, hi, T_DRAWS)):
                cu.append(u)
                ct.append(t)
        for (u, T), wj in zip(centres, w):
            if self.rng.random() >= wj:
                continue
            ran = [x["T"] for x in self.obs if np.array_equal(x["u"], u)]
            for t in [T * f for f in (R2 ** -1, R2 ** -0.5, R2 ** 0.5, R2)] + [t_hi]:
                if self.t_lo * 0.999 <= t <= t_hi * 1.001 and all(abs(math.log(t / r)) > math.log(R2) / 2 for r in ran):
                    cu.append(np.asarray(u))
                    ct.append(t)
        cu, ct = np.array(cu), np.array(ct)
        fit = np.array([self.fits(t) for t in ct])
        if mode == "cheap":
            fit &= ct < t_cheap * (1 - 1e-9)
        if not fit.any():
            return cu[0], float(ct[0]), mode  # nothing fits: caller stops
        cu, ct = cu[fit], ct[fit]
        Xc = self._xt(cu, ct)
        mu, var = gp.cond(Xc, F)
        log_feas = np.log(np.maximum(feas(Xc), 1e-300))
        if mode == "climb":
            alpha = float(self.rng.choice(ALPHAS))
            v = log_mean_exp(log_ei(mu, var[:, None], f_best[None, :])) - alpha * np.log(ct + o) + log_feas
        else:
            alpha = None
            with np.errstate(divide="ignore", invalid="ignore"):
                save = np.log(np.maximum(t_near_s[None, :] - ct[:, None], 0.0))
            v = log_mean_exp(norm.logsf((f_near[None, :] - mu) / np.sqrt(var)[:, None]) + save) + log_feas
        i = int(np.argmax(v))
        prior = [r["y"] for r in ok if r["T"] <= ct[i] * (1 + 1e-9)]
        self._ref = max(prior) if prior else None
        self._alpha = alpha
        return cu[i], float(ct[i]), mode

    def run(self, evaluate, seed0=1):
        seed = seed0
        while True:
            t0 = time.time()
            u, T, why = self.ask()
            ask_s = time.time() - t0
            if not self.fits(T):
                break
            self.log(f"[{len(self.obs) + 1:3d}] {why:5s} T={T:7.2f} running... (ask={ask_s:.1f}s)")
            y, cost = evaluate({} if why == "default" else self.sp.executable(u), T, seed)
            self.tell(u, T, y, cost, seed, why)
            self.answer()
            st = self.state
            self.log(f"[{len(self.obs):3d}] {why:5s} T={T:7.2f} y={'FAIL' if y is None else f'{y:8.2f}'} "
                     f"spent={self.spent:7.0f}s ask={ask_s:.1f}s"
                     + (f" | best {st['s_star']:.2f} at {st['t_top']:.2f}s, near-best {st['near']['score']:.2f} "
                        f"at {st['near']['T']:.2f}s" if st else ""))
            seed += 1
        self.answer()
        return self.result()

    def result(self):
        st = self.state
        if not st:
            return {}
        sp = self.sp
        front = [dict(T=f["T"], mean=f["score"], params=sp.executable(f["u"]),
                      u=np.asarray(f["u"]).tolist()) for f in st["front"]]
        near = st["near"]
        return dict(frontier=front, s_star=st["s_star"], t_top=st["t_top"],
                    x_max=sp.executable(st["x_max"]), u_max=np.asarray(st["x_max"]).tolist(),
                    near=dict(T=near["T"], score=near["score"], params=sp.executable(near["u"])),
                    t_lo=self.t_lo, levels=sp.levels.tolist(), spent=self.spent, n_obs=len(self.obs),
                    sources=self.sources)


# ------------------------------------------------------------------- real runs
def base_params(env, keys, tuned=False):
    cp = configparser.ConfigParser()
    cp.read([os.path.join(ROOT, "config", "default.ini"), os.path.join(ROOT, "config", f"{env}.ini")]
            + ([os.path.join(ROOT, "config", "tuned", f"{env}.ini")] if tuned else []))
    out = {}
    for k in keys:
        sec, name = k.split(".", 1)
        if cp.has_option(sec, name):
            v = cp.get(sec, name).split("#")[0].strip()
            try:
                out[k] = float(v) if any(c in v for c in ".e") else int(v)
            except ValueError:
                out[k] = v
    return out


def warm_configs(sp, env, rng):
    keys = [it[0] for it in sp.items]

    def in_space(params, tag):
        out = [k for k in keys if k in params and not sp.in_range(k, params[k])]
        for k in out:
            v = params[k]
            params[k] = sp.random_value(k, rng)
            print(f"  note: {tag}: {k} = {v} lies outside its search space; drawn at random: {params[k]:.4g}",
                  flush=True)
        return params, bool(out)

    base, base_moved = in_space(base_params(env, keys), "defaults")
    warm, seen = [], set()
    T = float(sp.levels[-1])

    def add(params, tag, why="warm"):
        p = make_overrides({k: params.get(k, base.get(k)) for k in keys}, sp.seq, sp.spec)
        u = sp.canon(sp.encode(p))
        key = tuple(np.round(u, 6))
        if key not in seen:
            seen.add(key)
            warm.append((u, T, why))
            print(f"  {why} {tag} at T={T:.1f}", flush=True)

    clipped = [k for k, v in sp.executable(sp.encode(base)).items() if k in base and v != base[k]
               and not (isinstance(v, float) and math.isclose(v, base[k], rel_tol=1e-6))]
    if clipped:
        print(f"  note: the default lies outside the space in {clipped}; the model sees it at the nearest "
              "point", flush=True)
    if base_moved:
        add(base, "defaults (out-of-space values drawn at random)")
    else:
        add(base, "defaults (no overrides)", "default")
    if os.path.exists(os.path.join(ROOT, "config", "tuned", f"{env}.ini")):
        tuned = f"config/tuned/{env}.ini"
        add(in_space(base_params(env, keys, tuned=True), tuned)[0], f"{tuned} (searched keys only)")
    return warm


def parse_budget(s):
    s = s.strip().lower()
    mult = {"h": 3600, "m": 60, "s": 1}.get(s[-1], 1)
    return float(s[:-1] if s[-1] in "hms" else s) * mult

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--t-min", type=float, default=5)
    ap.add_argument("--t-cap", type=float, default=None, help="optional largest time limit (s); without it "
                    "T grows by R2 steps beyond the longest run")
    ap.add_argument("--budget", default="3h", help="total GPU time (e.g. 3h, 90m)")
    ap.add_argument("--extra", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", required=True, help="env compiled into ./roe (./build.sh ENV)")
    ap.add_argument("--metric", default=None, help="eval metric to maximise (RESULT key or eval-per-episode stat; "
                    "default: [sweep] metric in config/<env>.ini, else eval_score)")
    ap.add_argument("--init", type=int, default=N_INIT, help="initial-design configs (Sobol, spread over the "
                    "levels by 1 / T; at least one per level)")
    ap.add_argument("--data", default="", help="comma-separated earlier logs/cbo/*.json whose runs are used as "
                    "data (same binary and space; not charged to the budget)")
    ap.add_argument("--binary", default="roe", help="trainer binary in the repo root (default: roe)")
    a = ap.parse_args()
    extra = shlex.split(a.extra)
    metric = load_metric(a.env, a.metric)
    a.metric = metric
    binary = os.path.join(ROOT, a.binary)
    sp = Space(load_space(a.env), a.t_min, a.t_cap, seq=is_mingru(a.env, extra))
    os.makedirs(os.path.join(ROOT, "logs", "cbo"), exist_ok=True)
    out = os.path.join(ROOT, "logs", "cbo", a.name + ".json")
    print(f"initial levels {np.round(sp.levels, 1).tolist()} dims {sp.dim} metric {metric}", flush=True)

    def evaluate(params, T, seed):
        res, err = run_trial(a.env, params, T, seed, extra, timeout=T * 6 + 120, binary=binary)
        if res is not None and res["env"] != a.env:
            sys.exit(f"./roe is built for {res['env']}, not {a.env}: rebuild with ./build.sh {a.env}")
        if res is None:
            print(f"   FAILED: {(err or '')[-200:]}", flush=True)
            return None, T + 5.0
        val = extract_metric(res, metric)
        if val is None:
            print(f"   FAILED: missing or non-finite {metric} (eval_episodes={res.get('eval_episodes', 0):.0f})",
                  flush=True)
        return val, res["wall"]

    warm = [] if a.data else warm_configs(sp, a.env, np.random.default_rng(a.seed))
    budget = parse_budget(a.budget)
    opt = CBO(sp, budget, seed=a.seed, log=lambda s: print(s, flush=True), warm=warm, n_init=a.init)

    base_config = full_config(a.env)

    def save(extra_fields=None):
        rec = dict(args=vars(a), base="env", base_config=base_config, levels=sp.levels.tolist(), result=opt.result(),
                   obs=[dict(o, u=o["u"].tolist()) for o in opt.obs])
        rec.update(extra_fields or {})
        json.dump(rec, open(out, "w"), indent=1, default=float)

    for path in [s for s in a.data.split(",") if s]:
        d = json.load(open(path))
        data_metric = d.get("args", {}).get("metric") or "eval_score"
        assert data_metric == metric, f"--data {path} used metric '{data_metric}', not '{metric}'"
        for o in d["obs"]:
            opt.obs.append(dict(o, u=np.array(o["u"]), why="data"))
        print(f"  data: {path} ({len(opt.obs)} runs loaded so far)", flush=True)
    if a.data:
        opt.init_queue = []
    orig_tell = opt.tell
    def tell_and_save(*args, **kw):
        orig_tell(*args, **kw)
        opt.answer()
        save()
    opt.tell = tell_and_save
    res = opt.run(evaluate, seed0=a.seed * 100000 + 1)

    save({"spent_total": opt.spent})
    print(f"GPU time {opt.spent:.0f} s of {budget:.0f} s; stage successes/failures {res['sources']}")
    print(f"best {metric} {res['s_star']:.2f} at T={res['t_top']:.2f}s; near-best {res['near']['score']:.2f} at "
          f"T={res['near']['T']:.2f}s")
    print(f"{'T':>8s} {metric:>9s}  run   non-dominated runs (scripts/cbo_export.py {out} --run N)")
    for f in res["frontier"]:
        n = next((i + 1 for i, o in enumerate(opt.obs) if o["T"] == f["T"] and o["y"] == f["mean"]), None)
        print(f"{f['T']:8.2f} {f['mean']:9.2f}  {n if n else '?':>3}")


if __name__ == "__main__":
    main()
