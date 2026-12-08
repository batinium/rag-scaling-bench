# rag-scaling-bench

I wanted to see how the costs in a RAG pipeline grow: vector search (flat, IVF, HNSW, and IVF-PQ on the real embeddings) on one side, LLM prefill and decode on the other.

To rerun:

```bash
micromamba env create -f environment.yml && micromamba activate rag-scaling
hf download hotpotqa/hotpot_qa --repo-type dataset --include "distractor/*"
./run_all.sh             # about 45 min on an Apple M5 Pro
python bench/analyze.py  # writes figures/ and results/summary.json
```

Run things one at a time on an idle machine, otherwise the timings are off.

The LLM sweeps need LM Studio (and its `lms` CLI) serving at `localhost:1234`, with the Qwen models in `run_generation.sh`. To hit target prompt lengths I use the tokenizer from `lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit` in the LM Studio model folder. If it isn't there it falls back to guessing from the word count.

My numbers are from an Apple M5 Pro (24 GiB, macOS 26), LM Studio build `43d4b26`. Qwen3.5 ran on llama.cpp runtime 2.73.0 (GGUF Q4_K_M), Qwen3-4B-2507 on MLX runtime 1.14.0 (4-bit). Library versions are in `environment.yml`.

The code is in `bench/`. `retrieval_sweep.py` does the synthetic N/d/k sweeps; `embed_corpus.py`, `real_recall.py` and `quality_vs_k.py` are the HotpotQA part; `generation_sweep.py` is the LLM part; `analyze.py` makes the fits and figures. If you want one plot per figure there's `python bench/simple_figs.py . <out_dir>`. Raw CSVs are in `results/`. `data/` isn't tracked, `run_real.sh` builds it.

## What came out

Flat search goes as N^1.02 and d^0.99, about what you'd expect. IVF goes as N^0.44 and HNSW as N^0.46, but IVF recall drops as N grows, so keep that in mind when reading the IVF number.

For the dense Qwen3-4B, the quadratic part of prefill takes over from the linear part around 13.5k tokens. For the hybrid Qwen3.5 models the fits put that point at 33k to 91k, which is past the lengths I measured them at.

At N = 10^6, retrieval (even flat) is under 4% of request latency. Reranking 50 chunks and keeping 5 comes out 2.8x faster than passing all 50, and loses 0.02 in supporting-fact recall. Those request latencies are added up from the separate measurements and fits (Qwen3.5-2B, 64 output tokens), not timed end to end.

Caveats: the two model families run on different engines, so don't compare their absolute times directly. The 33k-token point for Qwen3-4B only has 2 repeats, and the 0.8B and 4B Qwen3.5 fits only have 4 prompt lengths each.
