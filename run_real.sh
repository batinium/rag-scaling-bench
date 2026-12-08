#!/usr/bin/env bash
# hotpotqa stuff. don't run next to other benchmarks
set -euo pipefail
cd "$(dirname "$0")"
PY="micromamba run -n rag-scaling python"

# embed (minilm)
$PY bench/embed_corpus.py --n 200000 --time-budget-min 30 --batch-size 128

# ann at 1e4, 3e4, 1e5, full
$PY bench/real_recall.py --out results/real_ann.csv

# quality vs k, all queries
$PY bench/quality_vs_k.py --out results/quality_vs_k.csv

# reranker, 500 queries. analyze.py reads this one
$PY bench/quality_vs_k.py --rerank --fp16 --rerank-queries 500 --no-ann --out results/quality_vs_k_rerank.csv
