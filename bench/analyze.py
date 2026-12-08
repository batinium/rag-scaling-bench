"""python bench/analyze.py   (results/*.csv -> figures/*.pdf + results/summary.json)"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(__file__))
from fit import slope  # noqa: E402

R = "results"
F = "figures"
os.makedirs(F, exist_ok=True)
OK = {"flat": "#0072B2", "ivf": "#D55E00", "hnsw": "#009E73", "pq": "#CC79A7", "k": "#E69F00", "g": "#555555"}
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})
S = {}  # everything that ends up in summary.json


def fig_retrieval():
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2), sharey=True)
    for a, var, xl in zip(ax, ("N", "d", "k"), ("corpus size $N$", "dimension $d$", "retrieved $k$")):
        for idx in ("flat", "ivf", "hnsw"):
            df = pd.read_csv(f"{R}/retrieval_{idx}_vary{var}.csv")
            x, y = df[var].values, df["per_query_s"].values * 1e3
            m, ci = slope(x, y)
            S[f"retrieval_slope_{idx}_{var}"] = [m, ci]
            a.fill_between(x, df["per_query_q1"] * 1e3, df["per_query_q3"] * 1e3, color=OK[idx], alpha=0.2, lw=0)
            a.plot(x, y, "o-", ms=3, lw=1, color=OK[idx], label=f"{idx} (slope {m:.2f})")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(xl); a.legend(loc="best")
        if var == "d":
            a.set_xticks([32, 64, 128, 256, 768]); a.set_xticklabels(["32", "64", "128", "256", "768"]); a.minorticks_off()
        if var == "k":
            a.set_xticks([1, 10, 100]); a.set_xticklabels(["1", "10", "100"]); a.minorticks_off()
    ax[0].set_ylabel("per-query latency (ms)")
    fig.tight_layout(); fig.savefig(f"{F}/retrieval_scaling.pdf"); plt.close(fig)
    rec = {}
    for idx in ("flat", "ivf", "hnsw"):
        df = pd.read_csv(f"{R}/retrieval_{idx}_varyN.csv")
        rec[idx] = {int(n): [float(r), float(m), float(b)] for n, r, m, b in
                    zip(df.N, df.recall, df.mem_mb, df.build_s)}
    S["retrieval_N_recall_mem_build"] = rec
    t = {idx: pd.read_csv(f"{R}/retrieval_{idx}_varyN.csv").set_index("N")["per_query_s"] for idx in ("flat", "ivf", "hnsw")}
    S["retrieval_latency_ms_at_1e6"] = {i: float(t[i].loc[10**6] * 1e3) for i in t}
    # is hnsw more log N than a power law?
    df = pd.read_csv(f"{R}/retrieval_hnsw_varyN.csv")
    x, y = df.N.values.astype(float), df.per_query_s.values
    A = np.vstack([np.log(x), np.ones_like(x)]).T
    c, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_tot = ((y - y.mean()) ** 2).sum()
    S["hnsw_logN_fit_R2"] = float(1 - res[0] / ss_tot)
    S["hnsw_growth_1e3_to_1e6"] = float(y[-1] / y[0])


def fig_real():
    df = pd.read_csv(f"{R}/real_ann.csv")
    S["real_ann_N_values"] = sorted(df.N.unique().tolist())
    n = df.N.max()
    d = df[df.N == n].copy()
    flat = d[d["index"] == "flat"].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    fam = {"ivfflat": ("IVF-Flat", OK["ivf"], "s"), "hnsw_M16": ("HNSW M=16", OK["hnsw"], "o"),
           "hnsw_M32": ("HNSW M=32", "#56B4E9", "^"), "ivfpq": ("IVF-PQ", OK["pq"], "D")}
    for k, (lab, col, mk) in fam.items():
        s = d[d["index"] == k].sort_values("recall_at_10")
        ax[0].plot(s.recall_at_10, s.lat_med_ms, mk + "-", ms=3, lw=0.9, color=col, label=lab)
    ax[0].axhline(flat.lat_med_ms, color=OK["flat"], ls="--", lw=1, label=f"flat ({flat.lat_med_ms:.1f} ms, recall 1)")
    ax[0].set_yscale("log"); ax[0].set_xlabel("recall@10"); ax[0].set_ylabel("per-query latency (ms)")
    ax[0].set_title(f"Real embeddings, $N$={int(n):,}, $d$=384"); ax[0].legend(loc="upper left")
    # fastest setting that still gets recall >= 0.95. families that never do just drop out
    iso = {}
    for k, (lab, col, mk) in fam.items():
        xs, ys = [], []
        for nn in sorted(df.N.unique()):
            s = df[(df.N == nn) & (df["index"] == k) & (df.recall_at_10 >= 0.95)]
            if len(s):
                r = s.loc[s.lat_med_ms.idxmin()]
                xs.append(nn); ys.append(r.lat_med_ms)
                iso.setdefault(k, {})[int(nn)] = dict(lat_ms=float(r.lat_med_ms), recall=float(r.recall_at_10),
                                                      mem_mb=float(r.mem_bytes) / 2**20, build_s=float(r.build_s), params=str(r.params))
        if xs:
            ax[1].plot(xs, ys, mk + "-", ms=3, lw=0.9, color=col, label=lab)
    fl = df[df["index"] == "flat"].sort_values("N")
    ax[1].plot(fl.N, fl.lat_med_ms, "o--", ms=3, lw=1, color=OK["flat"], label="flat")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("corpus size $N$")
    ax[1].set_ylabel("latency at recall$\\geq$0.95 (ms)"); ax[1].legend(loc="upper left")
    ax[1].set_title("Iso-recall scaling")
    fig.tight_layout(); fig.savefig(f"{F}/real_ann.pdf"); plt.close(fig)
    S["real_iso_recall095"] = iso
    S["real_flat_ms"] = {int(r.N): float(r.lat_med_ms) for r in fl.itertuples()}
    S["real_flat_mem_mb_largest"] = float(flat.mem_bytes) / 2**20
    m, ci = slope(fl.N.values.astype(float), fl.lat_med_ms.values)
    S["real_flat_slope_N"] = [m, ci]


def boot_fit(L, t, nboot=1000, seed=0):
    rng = np.random.default_rng(seed)

    def fit(L_, t_):
        A = np.vstack([L_, L_ ** 2, np.ones_like(L_)]).T / t_[:, None]  # relative error, else long prompts dominate
        x, _ = nnls(A, np.ones_like(t_))
        return x

    x0 = fit(L, t)
    xs = []
    for _ in range(nboot):
        i = rng.integers(0, len(L), len(L))
        xs.append(fit(L[i], t[i]))
    xs = np.array(xs)
    a, b = xs[:, 0], xs[:, 1]
    Lst = np.where(b > 0, a / np.where(b > 0, b, 1), np.inf)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return x0, dict(a=ci(a), b=ci(b), Lstar=ci(Lst[np.isfinite(Lst)]) if np.isfinite(Lst).any() else None)


MODELS = {  # label, layers, d_model, attention
    "qwen3.5-0.8b": ("Qwen3.5-0.8B", 24, 1024, "hybrid"),
    "qwen3.5-2b": ("Qwen3.5-2B", 24, 2048, "hybrid"),
    "qwen3.5-4b": ("Qwen3.5-4B", 32, 2560, "hybrid"),
    "qwen3-4b-2507": ("Qwen3-4B-2507", 36, 2560, "full"),
}


def load_L(name):
    d = pd.read_csv(f"{R}/generation_{name}_L.csv")
    return d[d.completion_tokens > 0]


def fig_generation():
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.35))
    cols = {"qwen3.5-0.8b": "#999999", "qwen3.5-2b": OK["hnsw"], "qwen3.5-4b": "#56B4E9", "qwen3-4b-2507": OK["ivf"]}
    gen = {}
    for name, (lab, nl, dm, kind) in MODELS.items():
        d = load_L(name)
        L, t = d.prompt_tokens.values.astype(float), d.ttft_s.values
        x0, ci = boot_fit(L, t)
        med = d.groupby("target_L").agg(L=("prompt_tokens", "median"), t=("ttft_s", "median"),
                                        q1=("ttft_s", lambda v: np.percentile(v, 25)),
                                        q3=("ttft_s", lambda v: np.percentile(v, 75)),
                                        tps=("tps", "median"), n=("ttft_s", "size"))
        lo, hi = med[med.L <= 2048], med[med.L >= 2048]
        sl = lambda m_: slope(m_.L.values, m_.t.values) if len(m_) >= 3 else (float("nan"), float("nan"))
        a_, b_, c0 = x0
        pred_full = 6 * dm
        gen[name] = dict(label=lab, n_layers=nl, d_model=dm, kind=kind, a_ms=a_ * 1e3, b_ms=b_ * 1e3, c0_ms=c0 * 1e3,
                         Lstar=(a_ / b_ if b_ > 0 else None), ci=ci, slope_low=sl(lo), slope_high=sl(hi),
                         tps_first=float(med.tps.iloc[0]), tps_last=float(med.tps.iloc[-1]),
                         L_first=float(med.L.iloc[0]), L_last=float(med.L.iloc[-1]),
                         ttft_last=float(med.t.iloc[-1]), n_points=int(len(med)), pred_Lstar_fullattn=pred_full,
                         pred_Lstar_hybrid=(24 * dm if kind == "hybrid" else None),
                         quad_share_at_16k=float(b_ * 16384 ** 2 / (a_ * 16384 + b_ * 16384 ** 2 + c0)))
        ax[0].fill_between(med.L, med.q1, med.q3, color=cols[name], alpha=0.2, lw=0)
        ax[0].plot(med.L, med.t, "o", ms=3, color=cols[name], label=lab)
        xx = np.geomspace(med.L.min(), med.L.max(), 100)
        ax[0].plot(xx, a_ * xx + b_ * xx ** 2 + c0, "-", lw=0.8, color=cols[name])
        ax[1].plot(med.L, med.tps, "o-", ms=3, lw=0.9, color=cols[name], label=lab)
        ax[2].plot(med.L, med.t / med.L * 1e3, "o-", ms=3, lw=0.9, color=cols[name], label=lab)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("prompt tokens $L$")
    ax[0].set_ylabel("time to first token (s)"); ax[0].set_title("Prefill")
    ax[1].set_xscale("log"); ax[1].set_xlabel("prompt tokens $L$"); ax[1].set_ylabel("decode speed (tok/s)")
    ax[1].set_title("Decode")
    ax[2].set_xscale("log"); ax[2].set_xlabel("prompt tokens $L$"); ax[2].set_ylabel("TTFT per prompt token (ms)")
    ax[2].set_title("Prefill cost per token")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(); fig.savefig(f"{F}/generation_scaling.pdf"); plt.close(fig)
    S["generation"] = gen


def fig_kc():
    k = pd.read_csv(f"{R}/generation_qwen3.5-2b_k.csv")
    c = pd.read_csv(f"{R}/generation_qwen3.5-2b_c.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.2))
    out = {}
    for a, d, key, xl in ((ax[0], k, "k", "retrieved chunks $k$ ($c$=256)"), (ax[1], c, "c", "chunk size $c$ (tokens, $k$=4)")):
        g = d.groupby(key).agg(L=("prompt_tokens", "median"), t=("ttft_s", "median"),
                               q1=("ttft_s", lambda v: np.percentile(v, 25)), q3=("ttft_s", lambda v: np.percentile(v, 75)))
        a.fill_between(g.index, g.q1, g.q3, color=OK["hnsw"], alpha=0.2, lw=0)
        a.plot(g.index, g.t, "o-", ms=3, lw=0.9, color=OK["hnsw"])
        m, ci = slope(g.index.values.astype(float), g.t.values)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(xl); a.set_ylabel("TTFT (s)")
        a.set_title(f"Qwen3.5-2B prefill vs {key}: slope {m:.2f}")
        out[key] = dict(slope=[m, ci], table={int(i): [float(r.L), float(r.t)] for i, r in g.iterrows()})
    fig.tight_layout(); fig.savefig(f"{F}/rag_knobs.pdf"); plt.close(fig)
    S["rag_knobs"] = out


def e2e():
    g = S["generation"]["qwen3.5-2b"]
    a, b, c0 = g["a_ms"] / 1e3, g["b_ms"] / 1e3, g["c0_ms"] / 1e3
    kk = pd.read_csv(f"{R}/generation_qwen3.5-2b_k.csv")
    grp = kk.groupby("k").agg(L=("prompt_tokens", "median"), t=("ttft_s", "median"), tps=("tps", "median"))
    L_per_k = np.polyfit(grp.index.values, grp.L.values, 1)  # [tokens per chunk, fixed overhead]
    S["L_per_k"] = [float(L_per_k[0]), float(L_per_k[1])]
    ttft = lambda kq: a * (L_per_k[0] * kq + L_per_k[1]) + b * (L_per_k[0] * kq + L_per_k[1]) ** 2 + c0
    T_OUT = 64
    tps = float(grp.tps.median())
    dec = T_OUT / tps
    S["decode_s_64tok"] = dec
    # crossover plot. everything past 1e6 is extrapolation
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    Ns = np.geomspace(1e3, 1e9, 60)
    for idx in ("flat", "hnsw"):
        df = pd.read_csv(f"{R}/retrieval_{idx}_varyN.csv")
        m, c_ = np.polyfit(np.log(df.N.values), np.log(df.per_query_s.values), 1)
        ax[0].plot(df.N, df.per_query_s, "o", ms=3, color=OK[idx])
        ax[0].plot(Ns, np.exp(c_) * Ns ** m, "--" if idx == "flat" else ":", lw=1, color=OK[idx],
                   label=f"{idx}: fit $N^{{{m:.2f}}}$ (extrapolated)")
        S[f"extrap_{idx}"] = [float(m), float(c_)]
    for kq, ls in ((1, ":"), (10, "-"), (50, "--")):
        ax[0].axhline(ttft(kq), color=OK["g"], ls=ls, lw=0.9)
        ax[0].text(1.2e3, ttft(kq) * (0.55 if kq == 1 else 1.12), f"prefill $k$={kq}", fontsize=6, va="bottom" if kq != 1 else "top")
        m, c_ = S["extrap_flat"]
        S[f"crossover_N_flat_k{kq}"] = float(np.exp((np.log(ttft(kq)) - c_) / m))
        m2, c2 = S["extrap_hnsw"]
        S[f"crossover_N_hnsw_k{kq}"] = float(np.exp((np.log(ttft(kq)) - c2) / m2))
    ax[0].axhline(dec, color=OK["k"], lw=0.9, ls="-.")
    ax[0].text(1.2e3, dec * 0.88, "decode 64 tok", fontsize=6, va="top")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("corpus size $N$")
    ax[0].set_ylabel("latency (s)"); ax[0].set_ylim(1e-5, 1e2); ax[0].legend(loc="lower right")
    ax[0].set_title("Where does retrieval start to dominate?")
    ks = np.array([1, 2, 5, 10, 20, 50])
    ret_flat = float(pd.read_csv(f"{R}/retrieval_flat_varyN.csv").set_index("N").loc[10**6, "per_query_s"])
    ret_h = float(pd.read_csv(f"{R}/retrieval_hnsw_varyN.csv").set_index("N").loc[10**6, "per_query_s"])
    ax[1].stackplot(ks, [np.full(len(ks), ret_flat), ttft(ks), np.full(len(ks), dec)],
                    colors=[OK["flat"], OK["hnsw"], OK["k"]], labels=["retrieval (flat, $N$=$10^6$)", "prefill", "decode (64 tok)"], alpha=0.85)
    ax[1].set_xscale("log"); ax[1].set_xlabel("retrieved chunks $k$"); ax[1].set_ylabel("latency per request (s)")
    ax[1].legend(loc="upper left"); ax[1].set_title("Share of end-to-end latency (Qwen3.5-2B)")
    fig.tight_layout(); fig.savefig(f"{F}/crossover.pdf"); plt.close(fig)
    S["e2e_N1e6"] = {str(int(k_)): dict(retrieval_flat=ret_flat, retrieval_hnsw=ret_h, prefill=float(ttft(k_)), decode=dec,
                                        share_retrieval_flat=ret_flat / (ret_flat + ttft(k_) + dec),
                                        share_prefill=float(ttft(k_)) / (ret_flat + ttft(k_) + dec),
                                        share_decode=dec / (ret_flat + ttft(k_) + dec)) for k_ in ks}

    # rerank top 50, keep k. latencies here are summed from the parts, not timed end to end
    q = pd.read_csv(f"{R}/quality_vs_k_rerank.csv")
    base = q[q.method == "flat_top50_baseline_sameq"].set_index("k").sf_recall
    rr = q[q.method.str.contains("bge")]
    rerank_s = float(rr.rerank_ms_med.dropna().iloc[0]) / 1e3 if rr.rerank_ms_med.notna().any() else 0.555
    real = pd.read_csv(f"{R}/real_ann.csv")
    ret_s = float(real[(real.N == real.N.max()) & (real["index"] == "flat")].lat_med_ms.iloc[0]) / 1e3
    S["rerank_s"] = rerank_s; S["ret_flat_200k_s"] = ret_s
    full = pd.read_csv(f"{R}/quality_vs_k.csv")
    fl = full[full.method == "flat"].set_index("k").sf_recall
    pts = {}
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    kb = sorted(base.index)
    x_b = [ret_s + ttft(kq) + dec for kq in kb]
    x_r = [ret_s + rerank_s + ttft(kq) + dec for kq in kb]
    ax.plot(x_b, [base.loc[kq] for kq in kb], "o-", ms=3, lw=0.9, color=OK["flat"], label="top-$k$ (flat)")
    rrs = rr.set_index("k").sf_recall
    ax.plot(x_r, [rrs.loc[kq] for kq in kb], "s-", ms=3, lw=0.9, color=OK["ivf"], label="top-50 $\\to$ rerank $\\to$ top-$k$")
    for kq in kb:
        if kq in (1, 5, 10, 50):
            ax.annotate(f"k={kq}", (x_b[kb.index(kq)], base.loc[kq]), fontsize=5.5, xytext=(3, -7), textcoords="offset points", color=OK["flat"])
            ax.annotate(f"k={kq}", (x_r[kb.index(kq)], rrs.loc[kq]), fontsize=5.5, xytext=(3, 3), textcoords="offset points", color=OK["ivf"])
    ax.set_xlabel("end-to-end latency (s)"); ax.set_ylabel("supporting-fact recall")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(f"{F}/improvement.pdf"); plt.close(fig)
    for kq in kb:
        pts[int(kq)] = dict(base_recall=float(base.loc[kq]), rerank_recall=float(rrs.loc[kq]),
                            base_s=ret_s + ttft(kq) + dec, rerank_s_total=ret_s + rerank_s + ttft(kq) + dec,
                            prefill_s=float(ttft(kq)), L=float(L_per_k[0] * kq + L_per_k[1]))
    S["improvement"] = pts
    b50 = pts[50]
    for kq in (3, 5, 8, 10):
        S[f"improve_k{kq}_speedup_vs_k50"] = b50["base_s"] / pts[kq]["rerank_s_total"]
        S[f"improve_k{kq}_recall_delta_vs_k50"] = pts[kq]["rerank_recall"] - b50["base_recall"]


if __name__ == "__main__":
    fig_retrieval(); fig_real(); fig_generation(); fig_kc(); e2e()
    json.dump(S, open(f"{R}/summary.json", "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
    print("ok")
