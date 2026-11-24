#!/usr/bin/env python3
"""Export a run from a cbo search log as a config file."""
import argparse, json, shlex, sys

ORDER = ["base", "vec", "train", "model", "pqn", "env", "eval"]


def fmt(v):
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float) and v.is_integer():
        return str(int(v)) if abs(v) < 1e6 else f"{v:g}"
    return repr(v) if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json")
    ap.add_argument("--run", type=int, help="run number as cbo.py logs it ([  N]); default: the best run")
    ap.add_argument("-o", "--out", help="output file (default: stdout)")
    a = ap.parse_args()
    d = json.load(open(a.json))
    obs = d["obs"]
    if a.run is None:
        r = d["result"]
        n = next((i + 1 for i, o in enumerate(obs) if o["T"] == r["t_top"] and o["y"] == r["s_star"]), None)
        if n is None:
            sys.exit("no run matches the search's best (s*, T); pass --run N")
    else:
        n = a.run
    if not 1 <= n <= len(obs):
        sys.exit(f"--run {n}: the search has runs 1-{len(obs)}")
    o = obs[n - 1]
    assert "params" in o and "base_config" in d, "JSON missing params or base_config"
    params = dict(o["params"])
    for tok in shlex.split(d["args"].get("extra", "")):
        k, _, v = tok.lstrip("-").partition("=")
        params.setdefault(k, v)
    params["train.time_limit"] = o["T"]
    params["train.total_steps"] = 1e12

    env = d["args"]["env"]
    cfg = dict(d["base_config"])
    cfg.update({k: fmt(v) for k, v in params.items()})
    cfg.pop("base.tuned", None)
    secs = sorted({k.split(".", 1)[0] for k in cfg}, key=lambda s: (ORDER.index(s) if s in ORDER else 99, s))

    metric = d["args"].get("metric") or "eval_score"
    y = "FAIL" if o["y"] is None else f"{o['y']:.2f}"
    lines = []
    for s in secs:
        if lines:
            lines.append("")
        lines.append(f"[{s}]")
        for k in sorted(k for k in cfg if k.split(".", 1)[0] == s):
            lines.append(f"{k.split('.', 1)[1]} = {cfg[k]}")
    text = "\n".join(lines) + "\n"
    if a.out:
        open(a.out, "w").write(text)
        print(f"wrote {a.out} (run {n}, {metric} {y} at T = {o['T']:.4g} s)", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
