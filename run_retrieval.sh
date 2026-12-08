#!/usr/bin/env bash
# synthetic vectors, vary one thing at a time
set -euo pipefail
cd "$(dirname "$0")"
PY="micromamba run -n rag-scaling python"
for idx in flat ivf hnsw; do
  for var in N d k; do
    echo "=== $idx vary $var"; $PY bench/retrieval_sweep.py --index $idx --vary $var
  done
done
