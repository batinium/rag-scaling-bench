"""
python bench/real_recall.py
python bench/real_recall.py --sizes 3000 --repeats 2 --lat-queries 200 --recall-queries 200 --out results/smoke.csv
"""
import argparse
import os
import time

import faiss
import numpy as np
import pandas as pd

NPROBES = [1, 2, 4, 8, 16, 32, 64]
EFS = [8, 16, 32, 64, 128, 256, 512]
NPROBE_REF = 16


def time_queries(index, Q, k, repeats, warmup=3):
    for i in range(warmup):
        index.search(Q[i:i + 1], k)
    per_pass, pooled = [], []
    for _ in range(repeats):
        ts = np.empty(len(Q))
        for i in range(len(Q)):
            q = Q[i:i + 1]
            t0 = time.perf_counter()
            index.search(q, k)
            ts[i] = time.perf_counter() - t0
        per_pass.append(np.median(ts))
        pooled.append(ts)
    pooled = np.concatenate(pooled) * 1e3
    pm = np.asarray(per_pass) * 1e3
    return dict(lat_med_ms=float(np.median(pooled)), lat_p95_ms=float(np.percentile(pooled, 95)),
                lat_pass_med_mean_ms=float(pm.mean()), lat_pass_med_std_ms=float(pm.std(ddof=1)) if len(pm) > 1 else 0.0)


def recall_at(I, gt, k):
    return float(np.mean([len(set(I[i, :k]) & set(gt[i, :k])) / k for i in range(len(gt))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sizes", default="10000,30000,100000,full")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--lat-queries", type=int, default=300)
    ap.add_argument("--recall-queries", type=int, default=2000)
    ap.add_argument("--build-threads", type=int, default=os.cpu_count())
    ap.add_argument("--hnsw-m", default="16,32")
    ap.add_argument("--out", default="results/real_ann.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    P_all = np.load(f"{a.data}/emb_passages.npy")
    Q_all = np.load(f"{a.data}/emb_queries.npy")
    d = P_all.shape[1]
    rng = np.random.default_rng(a.seed)
    qsel = rng.permutation(len(Q_all))[:max(a.lat_queries, a.recall_queries)]
    Q_rec = np.ascontiguousarray(Q_all[qsel[:a.recall_queries]])
    Q_lat = np.ascontiguousarray(Q_all[qsel[:a.lat_queries]])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows = []
    pm = max(1, d // 8)  # pq m, has to divide d (48 for 384)
    while d % pm:
        pm -= 1

    def finish(N, name, params, index, build_s, extra, gt):
        # search is single threaded, one query at a time. builds get more threads
        faiss.omp_set_num_threads(1)
        _, I = index.search(Q_rec, a.k)
        rec = recall_at(I, gt, a.k)
        lat = time_queries(index, Q_lat, a.k, a.repeats)
        mem = len(faiss.serialize_index(index))
        r = dict(N=N, d=d, index=name, params=params, recall_at_10=rec, mem_bytes=mem, build_s=build_s,
                 repeats=a.repeats, lat_queries=len(Q_lat), recall_queries=len(Q_rec), faiss=faiss.__version__,
                 search_threads=1, build_threads=a.build_threads, **extra, **lat)
        rows.append(r)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"N={N} {name} {params} recall={rec:.3f} med={lat['lat_med_ms']:.3f}ms p95={lat['lat_p95_ms']:.3f}ms mem={mem/2**20:.0f}MB", flush=True)

    for s in a.sizes.split(","):
        N = len(P_all) if s == "full" else min(int(float(s)), len(P_all))
        if s != "full" and int(float(s)) > len(P_all):
            print(f"skip N={s}: only {len(P_all)} embedded"); continue
        P = np.ascontiguousarray(P_all[rng.permutation(len(P_all))[:N]]) if N < len(P_all) else P_all
        print(f"=== N={N} d={d}", flush=True)
        faiss.omp_set_num_threads(a.build_threads)
        t0 = time.perf_counter()
        flat = faiss.IndexFlatIP(d); flat.add(P)
        build = time.perf_counter() - t0
        _, gt = flat.search(Q_rec, a.k)
        finish(N, "flat", "exact", flat, build, {}, gt)

        nlist = max(8, int(np.sqrt(NPROBE_REF * N)))
        ntrain = min(N, max(50 * nlist, 20000))
        for kind in ("ivfflat", "ivfpq"):
            faiss.omp_set_num_threads(a.build_threads)
            quant = faiss.IndexFlatIP(d)
            if kind == "ivfflat":
                idx = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
            else:
                idx = faiss.IndexIVFPQ(quant, d, nlist, pm, 8, faiss.METRIC_INNER_PRODUCT)
            t0 = time.perf_counter()
            idx.train(P[:ntrain]); idx.add(P)
            build = time.perf_counter() - t0
            ivf = faiss.extract_index_ivf(idx)
            for npb in NPROBES:
                if npb > nlist: continue
                ivf.nprobe = npb
                finish(N, kind, f"nlist={nlist},nprobe={npb}" + (f",m={pm},nbits=8" if kind == "ivfpq" else ""),
                       idx, build, dict(nlist=nlist, nprobe=npb, m=pm if kind == "ivfpq" else None), gt)
        for M in [int(x) for x in a.hnsw_m.split(",")]:
            faiss.omp_set_num_threads(a.build_threads)
            idx = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = 200
            t0 = time.perf_counter(); idx.add(P); build = time.perf_counter() - t0
            for ef in EFS:
                idx.hnsw.efSearch = ef
                finish(N, f"hnsw_M{M}", f"M={M},efC=200,efSearch={ef}", idx, build, dict(M=M, efSearch=ef), gt)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
