#!/usr/bin/env bash
# everything, in order. logs in results/logs/
set -uo pipefail
cd "$(dirname "$0")"; mkdir -p results/logs
date > results/logs/started.txt
./run_retrieval.sh  > results/logs/retrieval.log  2>&1; echo "retrieval rc=$?" >> results/logs/status.txt
./run_real.sh       > results/logs/real.log       2>&1; echo "real rc=$?" >> results/logs/status.txt
./run_generation.sh > results/logs/generation.log 2>&1; echo "generation rc=$?" >> results/logs/status.txt
date > results/logs/finished.txt
