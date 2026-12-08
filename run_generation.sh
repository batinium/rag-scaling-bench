#!/usr/bin/env bash
# needs LM Studio running. close anything else using the gpu or the timings are junk
set -uo pipefail
cd "$(dirname "$0")"
PY="micromamba run -n rag-scaling python"
R=${REPEATS:-10}
mkdir -p results
S="$PY bench/generation_sweep.py --repeats $R --max-tokens 64"

# prompt cache check first
$PY bench/generation_sweep.py --model qwen3.5-2b --cache-check --repeats 5 --cache-L 1024,4096 \
  --out results/generation_cache_check.csv

# main model (hybrid attention): L, k, c
$S --model qwen3.5-2b --vary L --out results/generation_qwen3.5-2b_L.csv
$S --model qwen3.5-2b --vary k --c 256 --out results/generation_qwen3.5-2b_k.csv
$S --model qwen3.5-2b --vary c --k 4   --out results/generation_qwen3.5-2b_c.csv

# plain full attention to compare against (mlx)
$S --model qwen/qwen3-4b-2507 --vary L --out results/generation_qwen3-4b-2507_L.csv

# other sizes, fewer points
$S --model qwen3.5-0.8b --vary L --values 256,1024,4096,16384 --out results/generation_qwen3.5-0.8b_L.csv
$S --model qwen3.5-4b   --vary L --values 256,1024,4096,16384 --out results/generation_qwen3.5-4b_L.csv

# analyze.py does the fits. for a pooled L+k+c fit:
# $PY bench/generation_fit.py "results/generation_qwen*_*.csv" --out results/generation_fit_pooled.csv
