"""
python bench/embed_corpus.py --n 200000 --time-budget-min 60
writes passages/queries parquet + embeddings to data/
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

HF = os.path.expanduser("~/.cache/huggingface/hub/datasets--hotpotqa--hotpot_qa/snapshots/*/distractor")


def load_split(pattern):
    files = sorted(glob.glob(os.path.join(HF, pattern)))
    if not files:
        raise SystemExit(f"no parquet for {pattern} under {HF}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def passages_of(df, seen):
    out = []
    for ctx in df["context"]:
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            text = "".join(s if s.startswith(" ") else " " + s for s in sents).strip()
            key = (title, text)
            if text and key not in seen:
                seen.add(key)
                out.append(key)
    return out


def embed_st(texts_iter_fn, model_name, batch_size, deadline, n_total):
    # only loads the model, most of these args aren't used
    import torch
    from sentence_transformers import SentenceTransformer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=dev)
    model.max_seq_length = 256
    return model, dev


def embed_lmstudio(texts, model, batch_size):
    import requests
    out = []
    for i in range(0, len(texts), batch_size):
        r = requests.post("http://localhost:1234/v1/embeddings",
                          json={"model": model, "input": texts[i:i + batch_size]}, timeout=600)
        r.raise_for_status()
        out.append(np.asarray([x["embedding"] for x in r.json()["data"]], dtype=np.float32))
    return np.vstack(out)


def l2n(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000, help="max passages")
    ap.add_argument("--n-queries", type=int, default=None, help="cap validation queries (smoke tests)")
    ap.add_argument("--time-budget-min", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=4096, help="passages per checkpoint chunk")
    ap.add_argument("--backend", choices=["st", "lmstudio"], default="st")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    deadline = t_start + a.time_budget_min * 60 if a.time_budget_min else None

    val = load_split("validation-*.parquet")
    if a.n_queries:
        val = val.iloc[:a.n_queries]
    # validation first so the gold passages are in, then shuffled train as filler
    seen = set()
    p_val = passages_of(val, seen)
    tr = load_split("train-*.parquet")
    p_tr = passages_of(tr, seen)
    rng = np.random.default_rng(a.seed)
    p_tr = [p_tr[i] for i in rng.permutation(len(p_tr))]
    print(f"unique passages: validation={len(p_val)} train={len(p_tr)} (available total {len(p_val)+len(p_tr)})")
    allp = (p_val + p_tr)[:max(a.n, len(p_val))] if a.n_queries is None else (p_val + p_tr)[:a.n]
    # ^ --n never cuts validation passages (except with --n-queries)
    texts = [f"{t}. {x}" for t, x in allp]

    if a.backend == "st":
        model_name = a.model or "sentence-transformers/all-MiniLM-L6-v2"
        model, dev = embed_st(None, model_name, a.batch_size, deadline, len(texts))
        enc = lambda tx: model.encode(tx, batch_size=a.batch_size, convert_to_numpy=True, show_progress_bar=False)
    else:
        model_name = a.model or "text-embedding-nomic-embed-text-v1.5"
        dev = "lmstudio"
        enc = lambda tx: embed_lmstudio(tx, model_name, a.batch_size)

    enc(texts[:8])  # warmup, mps compiles kernels on the first call
    chunks, done = [], 0
    t0 = time.time()
    for i in range(0, len(texts), a.chunk):
        if deadline and time.time() > deadline:
            print("time budget hit; keeping what is done")
            break
        e = enc(texts[i:i + a.chunk])
        chunks.append(e)
        done += len(e)
        el = time.time() - t0
        print(f"  {done}/{len(texts)}  {done/el:.1f} passages/s  elapsed {el:.0f}s", flush=True)
    secs = time.time() - t0
    P = l2n(np.vstack(chunks))
    allp = allp[:done]
    pdf = pd.DataFrame({"pid": np.arange(done), "title": [t for t, _ in allp], "text": [x for _, x in allp]})
    title_set = set(pdf.title)

    # if the time budget cut things short, drop queries whose gold titles didn't make it
    rows = []
    for qid, (q, ans, sf) in enumerate(zip(val["question"], val["answer"], val["supporting_facts"])):
        gold = sorted(set(sf["title"]))
        if gold and all(g in title_set for g in gold):
            rows.append((qid, q, ans, json.dumps(gold)))
    qdf = pd.DataFrame(rows, columns=["qid", "question", "answer", "gold_titles"])
    Q = l2n(enc(list(qdf.question)))

    pdf.to_parquet(f"{a.out}/passages.parquet", index=False)
    qdf.to_parquet(f"{a.out}/queries.parquet", index=False)
    np.save(f"{a.out}/emb_passages.npy", P)
    np.save(f"{a.out}/emb_queries.npy", Q)
    meta = dict(model=model_name, backend=a.backend, device=dev, d=int(P.shape[1]), n=int(done),
                n_queries=int(len(qdf)), n_validation_passages=len(p_val), n_available=len(p_val) + len(p_tr),
                seconds=secs, passages_per_s=done / secs, batch_size=a.batch_size, max_seq_length=256)
    json.dump(meta, open(f"{a.out}/emb_meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
