"""
python bench/retrieval_sweep.py --index flat --vary N
python bench/retrieval_sweep.py --index hnsw --vary d
"""
import argparse
import csv
import os
import time

import faiss
import numpy as np

from timing import measure, summarize

BASE = dict(N=100_000, d=384, k=10)
GRID = dict(
    N=[10**3, 3 * 10**3, 10**4, 3 * 10**4, 10**5, 3 * 10**5, 10**6],
    d=[32, 64, 128, 256, 384, 768],
    k=[1, 2, 5, 10, 20, 50, 100],
)


def make_data(n, d, nq, kind="lowrank", rank=32, noise=0.3, seed=0):
    # default is low rank + noise (x = zW + noise). with plain gaussian ivf/hnsw recall is awful
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        x = rng.standard_normal((n, d), dtype=np.float32)
        q = rng.standard_normal((nq, d), dtype=np.float32)
    else:
        W = rng.standard_normal((rank, d), dtype=np.float32)

        def gen(m):
            out = np.empty((m, d), dtype=np.float32)
            for i in range(0, m, 100_000):
                j = min(m, i + 100_000)
                z = rng.standard_normal((j - i, rank), dtype=np.float32)
                out[i:j] = z @ W + noise * rng.standard_normal((j - i, d), dtype=np.float32)
            return out

        x, q = gen(n), gen(nq)
    faiss.normalize_L2(x)
    faiss.normalize_L2(q)
    return x, q


def build(kind, x, args):
    n, d = x.shape
    faiss.omp_set_num_threads(args.build_threads)
    if kind == "flat":
        idx = faiss.IndexFlatIP(d)
    elif kind == "ivf":
        nlist = max(1, int(np.sqrt(args.nprobe * n)))
        idx = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
    elif kind == "hnsw":
        idx = faiss.IndexHNSWFlat(d, args.M, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = args.efc
    else:
        raise ValueError(kind)
    t0 = time.perf_counter()
    if kind == "ivf":
        idx.train(x)
    idx.add(x)
    t_build = time.perf_counter() - t0
    if kind == "ivf":
        idx.nprobe = args.nprobe
    if kind == "hnsw":
        idx.hnsw.efSearch = args.ef
    faiss.omp_set_num_threads(args.threads)  # back down for search
    return idx, t_build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", choices=["flat", "ivf", "hnsw"], required=True)
    ap.add_argument("--vary", choices=["N", "d", "k"], required=True)
    ap.add_argument("--data", choices=["lowrank", "gaussian"], default="lowrank")
    ap.add_argument("--nq", type=int, default=20, help="queries per timed pass (issued one by one)")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--nprobe", type=int, default=8)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--ef", type=int, default=64)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1, help="search threads")
    ap.add_argument("--build-threads", type=int, default=8)
    ap.add_argument("--max-N", type=int, default=10**6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or f"results/retrieval_{args.index}_vary{args.vary}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for v in GRID[args.vary]:
        cfg = dict(BASE, **{args.vary: v})
        if cfg["N"] > args.max_N:
            continue
        x, q = make_data(cfg["N"], cfg["d"], args.nq, kind=args.data)
        idx, t_build = build(args.index, x, args)
        mem = faiss.serialize_index(idx).size / 2**20  # MiB. rss delta is too noisy
        k = cfg["k"]
        qs = [q[i:i + 1] for i in range(args.nq)]

        def run():
            for qi in qs:
                idx.search(qi, k)

        ts = measure(run, warmup=args.warmup, repeats=args.repeats)
        gt = faiss.IndexFlatIP(cfg["d"])
        gt.add(x)
        _, I_true = gt.search(q, k)
        _, I = idx.search(q, k)
        recall = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(I, I_true)]))
        row = dict(index=args.index, data=args.data, **cfg, nq=args.nq, threads=args.threads,
                   build_s=t_build, mem_mb=mem, recall=recall, faiss=faiss.__version__,
                   M=args.M, ef=args.ef, nprobe=args.nprobe, **summarize(ts))
        row["per_query_s"] = row["t_med"] / args.nq
        row["per_query_q1"] = row["t_q1"] / args.nq
        row["per_query_q3"] = row["t_q3"] / args.nq
        rows.append(row)
        print({a: (round(b, 6) if isinstance(b, float) else b) for a, b in row.items()
               if a in ("index", "N", "d", "k", "per_query_s", "recall", "build_s", "mem_mb")}, flush=True)
        del x, q, idx, gt
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
