"""
ttft = a*L + b*L^2 + c0, per model
python bench/generation_fit.py results/generation_*_L.csv [--min-completion 16]
"""
from __future__ import annotations
import argparse
import glob
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls


def fit_quad(L, y, w):
    # w=1/y gives relative error. L in thousands inside the solve
    x = L / 1000.0
    A = np.column_stack([x, x**2, np.ones_like(x)]) * w[:, None]
    coef, _ = nnls(A, y * w)
    a, b, c0 = coef[0] / 1000.0, coef[1] / 1e6, coef[2]  # back to per token
    return a, b, c0


def loglog(L, y):
    if len(np.unique(L)) < 3:
        return np.nan, np.nan, np.nan
    r = stats.linregress(np.log(L), np.log(y))
    h = stats.t.ppf(0.975, len(L) - 2) * r.stderr
    return r.slope, r.slope - h, r.slope + h


def bin_L(df, rel=0.10):
    # actual token counts jitter, so group anything within ~10%
    order = np.argsort(df.prompt_tokens.values)
    ids = np.zeros(len(df), dtype=int)
    cur, start = 0, None
    for i in order:
        v = df.prompt_tokens.values[i]
        if start is None or v > start * (1 + rel):
            cur += 1
            start = v
        ids[i] = cur
    return pd.Series(ids, index=df.index)


def analyse(name, df, nboot=500, seed=0):
    df = df.dropna(subset=["ttft_s", "prompt_tokens"]).copy()
    df["Lbin"] = bin_L(df)
    g = df.groupby("Lbin")
    tab = g.agg(L=("prompt_tokens", "median"), n=("ttft_s", "size"), ttft_med=("ttft_s", "median"),
                ttft_q1=("ttft_s", lambda s: s.quantile(.25)), ttft_q3=("ttft_s", lambda s: s.quantile(.75)),
                tps_med=("tps_ok", "median"), tps_q1=("tps_ok", lambda s: s.quantile(.25)),
                tps_q3=("tps_ok", lambda s: s.quantile(.75)))
    print(f"\n=== {name}: {len(df)} rows, {len(tab)} L-points ===")
    print(tab.round(4).to_string(index=False))
    L, y = tab.L.values.astype(float), tab.ttft_med.values
    res = {"model": name, "n_rows": len(df), "n_points": len(tab)}
    if len(tab) >= 3:
        a, b, c0 = fit_quad(L, y, 1.0 / y)
        res.update(a=a, b=b, c0=c0, Lstar=a / b if b > 0 else np.inf)
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(nboot):
            s = df.sample(len(df), replace=True, random_state=int(rng.integers(1 << 31)))
            m = s.groupby("Lbin").agg(L=("prompt_tokens", "median"), y=("ttft_s", "median"))
            if len(m) >= 3:
                bs.append(fit_quad(m.L.values.astype(float), m.y.values, 1.0 / m.y.values))
        bs = np.array(bs)
        if len(bs):
            ci = lambda v: tuple(np.percentile(v, [2.5, 97.5]))  # noqa: E731
            res["a_ci"], res["b_ci"], res["c0_ci"] = ci(bs[:, 0]), ci(bs[:, 1]), ci(bs[:, 2])
            with np.errstate(divide="ignore", invalid="ignore"):
                ls = np.where(bs[:, 1] > 0, bs[:, 0] / bs[:, 1], np.inf)
            res["Lstar_ci"] = ci(ls)
            res["frac_b_zero"] = float(np.mean(bs[:, 1] <= 0))
        pred = a * L + b * L**2 + c0
        res["R2_medians"] = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"fit: a={a*1e3:.4f} ms/tok  b={b*1e3:.3e} ms/tok^2  c0={c0*1e3:.1f} ms  "
              f"L*={res['Lstar']:.0f}  R2={res['R2_medians']:.4f}")
        if len(bs):
            print(f"  95% boot CI: a=[{res['a_ci'][0]*1e3:.4f},{res['a_ci'][1]*1e3:.4f}] ms  "
                  f"b=[{res['b_ci'][0]*1e3:.2e},{res['b_ci'][1]*1e3:.2e}] ms  "
                  f"L*=[{res['Lstar_ci'][0]:.0f},{res['Lstar_ci'][1]:.0f}]  P(b=0)={res['frac_b_zero']:.2f}")
    # slope on the lower vs upper half of L
    uniq = np.sort(tab.L.values)
    if len(uniq) >= 6:
        cut = np.median(uniq)
        for lab, sub in (("low-L", df[df.prompt_tokens <= cut]), ("high-L", df[df.prompt_tokens >= cut])):
            s, lo, hi = loglog(sub.prompt_tokens.values.astype(float), sub.ttft_s.values)
            res[f"slope_{lab}"] = (s, lo, hi)
            print(f"log-log slope {lab:6s} (L {sub.prompt_tokens.min()}-{sub.prompt_tokens.max()}): "
                  f"{s:.3f}  95% CI [{lo:.3f},{hi:.3f}]")
    d = df.dropna(subset=["tps_ok"])
    if len(d) > 3 and d.prompt_tokens.nunique() > 2:
        r = stats.linregress(d.prompt_tokens, d.tps_ok)
        h = stats.t.ppf(0.975, len(d) - 2) * r.stderr
        lo_t, hi_t = tab.tps_med.iloc[0], tab.tps_med.iloc[-1]
        res.update(tps_slope_per_ktok=r.slope * 1000, tps_slope_ci=(r.slope * 1000 - h * 1000, r.slope * 1000 + h * 1000),
                   tps_drop_pct=100 * (1 - hi_t / lo_t))
        print(f"decode tps: {lo_t:.1f} at L={tab.L.iloc[0]:.0f} -> {hi_t:.1f} at L={tab.L.iloc[-1]:.0f} "
              f"({res['tps_drop_pct']:.1f}% drop); linear slope {r.slope*1000:.3f} tok/s per 1k tokens "
              f"[{res['tps_slope_ci'][0]:.3f},{res['tps_slope_ci'][1]:.3f}]")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--min-completion", type=int, default=16, help="ignore tps when fewer tokens were generated")
    ap.add_argument("--out", default="results/generation_fit_summary.csv")
    ap.add_argument("--vary", default="all", help="restrict to rows with this vary column (L/k/c) or 'all'")
    ap.add_argument("--max-L", type=int, default=None, help="drop rows with prompt_tokens above this")
    a = ap.parse_args()
    files = [f for p in a.csv for f in glob.glob(p)]
    if not files:
        sys.exit("no csv files matched")
    df = pd.concat([pd.read_csv(f).assign(src=f) for f in files], ignore_index=True)
    df["tps_ok"] = df.tps.where(df.completion_tokens >= a.min_completion)
    if a.vary != "all":
        df = df[df.vary == a.vary]
    if a.max_L:
        df = df[df.prompt_tokens <= a.max_L]
    out = [analyse(m, sub) for m, sub in df.groupby("model")]
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
