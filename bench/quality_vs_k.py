"""
python bench/quality_vs_k.py
python bench/quality_vs_k.py --rerank --rerank-queries 500
"""
import argparse
import json
import time

import faiss
import numpy as np
import pandas as pd

KS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50]


def score(topidx, titles, gold, ks):
    # sf_recall: share of gold titles in the top k. all_gold: got every one of them
    out = {}
    for k in ks:
        sf, ag = [], []
        for row, g in zip(topidx, gold):
            got = {titles[j] for j in row[:k]}
            h = sum(t in got for t in g)
            sf.append(h / len(g)); ag.append(h == len(g))
        out[k] = (float(np.mean(sf)), float(np.mean(ag)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/quality_vs_k.csv")
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--rerank", action="store_true", help="also run bge-reranker-v2-m3 (slow; optional)")
    ap.add_argument("--rerank-queries", type=int, default=500)
    ap.add_argument("--rerank-pool", type=int, default=50)
    ap.add_argument("--rerank-max-length", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fp16", action="store_true", help="load reranker in float16 (faster on MPS)")
    ap.add_argument("--no-ann", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    P = np.load(f"{a.data}/emb_passages.npy"); Q = np.load(f"{a.data}/emb_queries.npy")
    pas = pd.read_parquet(f"{a.data}/passages.parquet"); qs = pd.read_parquet(f"{a.data}/queries.parquet")
    titles = pas.title.tolist(); texts = pas.text.tolist()
    gold = [json.loads(g) for g in qs.gold_titles]
    if a.max_queries:
        Q, gold, qs = Q[:a.max_queries], gold[:a.max_queries], qs.iloc[:a.max_queries]
    N, d = P.shape
    kmax = max(KS)
    rows = []

    def add(method, I, extra=None, idxs=None):
        g = gold if idxs is None else [gold[i] for i in idxs]
        for k, (sf, ag) in score(I, titles, g, KS).items():
            rows.append(dict(method=method, k=k, sf_recall=sf, all_gold=ag, n_queries=len(g), N=N, **(extra or {})))
        print(method, {k: round(v[0], 3) for k, v in score(I, titles, g, [1, 5, 10, 50]).items()}, flush=True)

    flat = faiss.IndexFlatIP(d); flat.add(P)
    _, I_flat = flat.search(Q, kmax)
    add("flat", I_flat)

    if not a.no_ann:
        nlist = max(8, int(np.sqrt(16 * N))); ntrain = min(N, max(50 * nlist, 20000))
        h = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction = 200; h.add(P)
        h.hnsw.efSearch = 128
        add("hnsw_M32_ef128", h.search(Q, kmax)[1])
        pm = d // 8
        for kind in ("ivfflat", "ivfpq"):
            qz = faiss.IndexFlatIP(d)
            idx = (faiss.IndexIVFFlat(qz, d, nlist, faiss.METRIC_INNER_PRODUCT) if kind == "ivfflat"
                   else faiss.IndexIVFPQ(qz, d, nlist, pm, 8, faiss.METRIC_INNER_PRODUCT))
            idx.train(P[:ntrain]); idx.add(P)
            for npb in (16, 64):
                faiss.extract_index_ivf(idx).nprobe = min(npb, nlist)
                add(f"{kind}_nprobe{npb}", idx.search(Q, kmax)[1])

    if a.rerank:
        import torch
        from sentence_transformers import CrossEncoder
        dev = a.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=a.rerank_max_length,
                          model_kwargs={"torch_dtype": torch.float16} if a.fp16 else {})
        rng = np.random.default_rng(a.seed)
        sel = np.sort(rng.permutation(len(Q))[:a.rerank_queries])
        pool = a.rerank_pool
        def rr(qi):
            cand = I_flat[qi, :pool]
            pairs = [(qs.question.iloc[qi], f"{titles[j]}. {texts[j]}") for j in cand]
            t0 = time.perf_counter()
            s = ce.predict(pairs, batch_size=pool, show_progress_bar=False)
            if dev == "mps": torch.mps.synchronize()
            return cand[np.argsort(-np.asarray(s))], time.perf_counter() - t0
        for _ in range(3): rr(int(sel[0]))  # warmup
        out, ts = [], []
        for qi in sel:
            o, t = rr(int(qi)); out.append(o); ts.append(t)
        ts = np.asarray(ts) * 1e3
        extra = dict(rerank_pool=pool, fp16=a.fp16, rerank_ms_med=float(np.median(ts)), rerank_ms_p95=float(np.percentile(ts, 95)), device=dev)
        # no-rerank numbers on the same query subset
        add("flat_top50_baseline_sameq", I_flat[sel], idxs=list(sel))
        add(f"flat_top{pool}+bge-reranker-v2-m3", np.asarray(out), extra, idxs=list(sel))
        print(f"rerank latency/query: med {extra['rerank_ms_med']:.0f} ms p95 {extra['rerank_ms_p95']:.0f} ms on {dev}")

    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
