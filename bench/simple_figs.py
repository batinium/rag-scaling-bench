"""
usage: python bench/simple_figs.py <repo_dir> <out_dir>
(out_dir has to exist already)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO, OUT = sys.argv[1], sys.argv[2]
R = f"{REPO}/results"
S = json.load(open(f"{R}/summary.json"))
C = {"flat": "#0072B2", "ivf": "#D55E00", "hnsw": "#009E73", "pre": "#009E73", "dec": "#E69F00", "dense": "#D55E00"}
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.grid": True, "grid.alpha": 0.25, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
W, H = 3.45, 2.3

# retrieval vs N
fig, ax = plt.subplots(figsize=(W, H))
names = {"flat": "Flat (exact)", "ivf": "IVF", "hnsw": "HNSW"}
for idx in ("flat", "hnsw", "ivf"):
    df = pd.read_csv(f"{R}/retrieval_{idx}_varyN.csv")
    m = S[f"retrieval_slope_{idx}_N"][0]
    ax.plot(df.N, df.per_query_s * 1e3, "o-", ms=3.5, lw=1.3, color=C[idx], label=f"{names[idx]}: slope {m:.2f}")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("corpus size $N$ (chunks)"); ax.set_ylabel("time per query (ms)")
ax.legend(loc="upper left", frameon=False)
fig.savefig(f"{OUT}/simple_retrieval.pdf"); plt.close(fig)

# prefill, dense vs hybrid
fig, ax = plt.subplots(figsize=(W, H))
for name, lab, col in (("qwen3-4b-2507", "Qwen3-4B (full attention)", C["dense"]),
                       ("qwen3.5-2b", "Qwen3.5-2B (hybrid)", C["pre"])):
    d = pd.read_csv(f"{R}/generation_{name}_L.csv"); d = d[d.completion_tokens > 0]
    med = d.groupby("target_L").agg(L=("prompt_tokens", "median"), t=("ttft_s", "median"))
    g = S["generation"][name]; a, b, c0 = g["a_ms"] / 1e3, g["b_ms"] / 1e3, g["c0_ms"] / 1e3
    xx = np.geomspace(med.L.min(), med.L.max(), 100)
    ax.plot(med.L / 1e3, med.t, "o", ms=4, color=col, label=lab)
    ax.plot(xx / 1e3, a * xx + b * xx ** 2 + c0, "-", lw=1.1, color=col)
ax.set_xlabel("prompt length $L$ (thousand tokens)"); ax.set_ylabel("time to first token (s)")
ax.legend(loc="upper left", frameon=False)
fig.savefig(f"{OUT}/simple_prefill.pdf"); plt.close(fig)

# where the time goes
fig, ax = plt.subplots(figsize=(W, H))
ks = ["1", "5", "10", "50"]
e = S["e2e_N1e6"]
ret = np.array([e[k]["retrieval_flat"] for k in ks]); pre = np.array([e[k]["prefill"] for k in ks])
dec = np.array([e[k]["decode"] for k in ks])
x = np.arange(len(ks))
ax.bar(x, ret, color=C["flat"], label="retrieval (exact, $N{=}10^6$)")
ax.bar(x, pre, bottom=ret, color=C["pre"], label="prefill")
ax.bar(x, dec, bottom=ret + pre, color=C["dec"], label="decode (64 tokens)")
for i in range(len(ks)):
    ax.text(x[i], ret[i] + pre[i] + dec[i] + 0.05, f"{(ret[i] + pre[i] + dec[i]):.1f} s", ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(ks); ax.grid(axis="x", visible=False)
ax.set_xlabel("chunks given to the model $k$"); ax.set_ylabel("time per request (s)")
ax.legend(loc="upper left", frameon=False)
fig.savefig(f"{OUT}/simple_split.pdf"); plt.close(fig)

# rerank tradeoff
fig, ax = plt.subplots(figsize=(W, H))
pts = S["improvement"]; kb = sorted(int(k) for k in pts)
xb = [pts[str(k)]["base_s"] for k in kb]; yb = [pts[str(k)]["base_recall"] for k in kb]
xr = [pts[str(k)]["rerank_s_total"] for k in kb]; yr = [pts[str(k)]["rerank_recall"] for k in kb]
ax.plot(xb, yb, "o-", ms=3.5, lw=1.2, color=C["flat"], label="top-$k$ (no rerank)")
ax.plot(xr, yr, "s-", ms=3.5, lw=1.2, color=C["ivf"], label="top-50 $\\to$ rerank $\\to$ top-$k$")
for k in (5, 10, 50):
    i = kb.index(k)
    ax.annotate(f"k={k}", (xb[i], yb[i]), fontsize=7, xytext=(4, -9), textcoords="offset points", color=C["flat"])
    if k in (5, 50):
        ax.annotate(f"k={k}", (xr[i], yr[i]), fontsize=7, xytext=(-6, 7) if k == 5 else (4, 3), textcoords="offset points", color=C["ivf"])
ax.set_xlabel("time per request (s)"); ax.set_ylabel("evidence recall")
ax.legend(loc="lower right", frameon=False)
fig.savefig(f"{OUT}/simple_improvement.pdf"); plt.close(fig)

# decode speed
fig, ax = plt.subplots(figsize=(W, H * 0.9))
for name, lab, col in (("qwen3-4b-2507", "Qwen3-4B (full attention)", C["dense"]),
                       ("qwen3.5-2b", "Qwen3.5-2B (hybrid)", C["pre"])):
    d = pd.read_csv(f"{R}/generation_{name}_L.csv"); d = d[d.completion_tokens > 0]
    med = d.groupby("target_L").agg(L=("prompt_tokens", "median"), tps=("tps", "median"))
    ax.plot(med.L / 1e3, med.tps, "o-", ms=4, lw=1.2, color=col, label=lab)
ax.set_ylim(0, None)
ax.set_xlabel("prompt length $L$ (thousand tokens)"); ax.set_ylabel("decode speed (tokens/s)")
ax.legend(loc="lower left", frameon=False)
fig.savefig(f"{OUT}/simple_decode.pdf"); plt.close(fig)
print("ok")
