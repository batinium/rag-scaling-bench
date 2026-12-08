"""
ttft / tokens per sec from LM Studio (/api/v0/completions).
every sweep prompt is new (random nonce up front) so the prompt cache doesn't help.

  python bench/generation_sweep.py --model qwen3.5-2b --vary L --repeats 10
  python bench/generation_sweep.py --model qwen3.5-2b --vary k --c 256
  python bench/generation_sweep.py --cache-check --model qwen3.5-2b
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(__file__))
import prompts_hotpot as ph  # noqa: E402

DEF_L = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
DEF_K = [1, 2, 4, 8, 16, 32, 64]
DEF_C = [64, 128, 256, 512, 1024, 2048, 4096]
LMS = shutil.which("lms") or os.path.expanduser("~/.lmstudio/bin/lms")
FIELDS = ["model", "vary", "target_L", "k", "c", "prompt_tokens", "ttft_s", "tps", "completion_tokens",
          "generation_time_s", "wall_s", "repeat", "timestamp", "runtime", "runtime_version", "lms_version",
          "max_tokens", "style"]


def lms(*args, check=True):
    return subprocess.run([LMS, *args], capture_output=True, text=True, check=check)


def lms_version() -> str:
    try:
        out = lms("version", check=False).stdout
        return next((l.strip() for l in out.splitlines() if "commit" in l.lower()), "").replace("CLI ", "")
    except Exception:
        return ""


def ensure_loaded(model: str, ctx: int):
    try:
        ps = json.loads(lms("ps", "--json").stdout or "[]")
    except Exception:
        ps = []
    if len(ps) == 1 and ps[0].get("modelKey") == model and ps[0].get("contextLength", 0) >= ctx:
        return
    lms("unload", "--all", check=False)
    r = lms("load", model, "--context-length", str(ctx), "--gpu", "max", "--parallel", "1", "-y", check=False)
    if r.returncode != 0:
        # maybe an older lms without --parallel
        r = lms("load", model, "--context-length", str(ctx), "--gpu", "max", "-y", check=False)
    if r.returncode != 0:
        raise RuntimeError(f"lms load failed: {r.stdout}{r.stderr}")
    time.sleep(2)


def call(base, model, prompt, max_tokens, timeout=400):
    t0 = time.perf_counter()
    r = requests.post(f"{base}/api/v0/completions", timeout=timeout, json={
        "model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": False})
    wall = time.perf_counter() - t0
    r.raise_for_status()
    d = r.json()
    st, us = d.get("stats", {}), d.get("usage", {})
    return {"prompt_tokens": us.get("prompt_tokens"), "completion_tokens": us.get("completion_tokens"),
            "ttft_s": st.get("time_to_first_token"), "tps": st.get("tokens_per_second"),
            "generation_time_s": st.get("generation_time"), "wall_s": wall,
            "runtime": (d.get("runtime") or {}).get("name", ""),
            "runtime_version": (d.get("runtime") or {}).get("version", "")}


def calibrate(corpus, base, model, max_tokens, style, think_off):
    # local tokenizer is a bit off from the server's count, one probe to get the ratio
    d = ph.build_prompt(corpus, target_L=1500, style=style, think_off=think_off)
    r = call(base, model, d["prompt"], 1)
    return r["prompt_tokens"] / d["local_tokens"]


def use_think_off(args):
    # only qwen3.5 needs the empty think block
    return ("qwen3.5" in args.model.lower()) and not args.think


def points_for(args):
    if args.values:
        return [int(v) for v in args.values.split(",")]
    return {"L": DEF_L, "k": DEF_K, "c": DEF_C}[args.vary]


def spec(args, v):
    # -> (target_L, k, c)
    if args.vary == "L":
        return v, None, args.c
    if args.vary == "k":
        return None, v, args.c
    return None, args.k, v


def run_sweep(args, corpus):
    base = args.base
    think_off = use_think_off(args)
    if not args.no_lms:
        ensure_loaded(args.model, args.ctx)
    for _ in range(args.warmup):  # warmup, thrown away
        call(base, args.model, ph.build_prompt(corpus, target_L=1024, style=args.style, think_off=think_off)["prompt"],
             args.max_tokens)
    factor = calibrate(corpus, base, args.model, args.max_tokens, args.style, think_off)
    print(f"[calib] served/local token factor = {factor:.3f}", flush=True)
    pts = points_for(args)
    skipped, rng = set(), np.random.default_rng(args.seed)
    ver = lms_version()
    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for rep in range(args.repeats):
            # shuffle each repeat so thermal drift doesn't line up with size
            order = [p for p in pts if p not in skipped]
            rng.shuffle(order)
            for v in order:
                tL, k, c = spec(args, v)
                if k is not None and c is not None and k * c + 120 > args.ctx - args.max_tokens:
                    skipped.add(v); print(f"[skip] {args.vary}={v}: exceeds context"); continue
                if tL is not None and tL + args.max_tokens > args.ctx:
                    skipped.add(v); print(f"[skip] {args.vary}={v}: exceeds context"); continue
                d = ph.build_prompt(corpus, rng, target_L=tL, k=k, c=c, style=args.style,
                                    think_off=think_off, factor=factor)
                try:
                    r = call(base, args.model, d["prompt"], args.max_tokens)
                except Exception as e:  # noqa: BLE001
                    print(f"[error] {args.vary}={v}: {e}"); skipped.add(v); continue
                if r["wall_s"] > args.max_call_s:
                    skipped.add(v)
                    print(f"[skip-after] {args.vary}={v}: call took {r['wall_s']:.0f}s > {args.max_call_s}s; "
                          f"larger points of this sweep will be skipped", flush=True)
                    skipped.update(p for p in pts if p > v)
                w.writerow({"model": args.model, "vary": args.vary, "target_L": tL if tL else "", "k": d["k"],
                            "c": c if c else "", **{kk: r[kk] for kk in r}, "repeat": rep,
                            "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "lms_version": ver,
                            "max_tokens": args.max_tokens, "style": args.style})
                fh.flush()
                print(f"rep{rep} {args.vary}={v:<6} L={r['prompt_tokens']:<6} ttft={r['ttft_s']:.3f}s "
                      f"tps={r['tps']:.1f} n={r['completion_tokens']} wall={r['wall_s']:.2f}s", flush=True)
    if skipped:
        print(f"[note] skipped points: {sorted(skipped)}")


def cache_check(args, corpus):
    # is anything getting cached?
    base, think_off = args.base, use_think_off(args)
    if not args.no_lms:
        ensure_loaded(args.model, args.ctx)
    for _ in range(args.warmup):
        call(base, args.model, ph.build_prompt(corpus, target_L=512, style=args.style, think_off=think_off)["prompt"], 8)
    factor = calibrate(corpus, base, args.model, 8, args.style, think_off)
    rows = []

    def rec(cond, rep, idx, tL, r):
        rows.append({"model": args.model, "condition": cond, "target_L": tL, "repeat": rep, "call_idx": idx,
                     "prompt_tokens": r["prompt_tokens"], "ttft_s": r["ttft_s"], "wall_s": r["wall_s"],
                     "timestamp": dt.datetime.now().isoformat(timespec="seconds")})
        print(f"{cond:<18} L={tL} rep{rep} call{idx} ttft={r['ttft_s']:.3f}s", flush=True)

    for tL in args.cache_L:
        for rep in range(args.repeats):
            # same prompt 3x
            d = ph.build_prompt(corpus, target_L=tL, style=args.style, think_off=think_off, factor=factor)
            for i in range(3):
                rec("identical_repeat", rep, i, tL, call(base, args.model, d["prompt"], 8))
            # new each time, like the sweeps
            for i in range(3):
                u = ph.build_prompt(corpus, target_L=tL, style=args.style, think_off=think_off, factor=factor)
                rec("unique", rep, i, tL, call(base, args.model, u["prompt"], 8))
            # same context, question changes
            d = ph.build_prompt(corpus, target_L=tL, style=args.style, think_off=think_off, factor=factor)
            head, tail = d["prompt"].rsplit("\n\nQuestion:", 1)
            for i in range(3):
                p = head + f"\n\nQuestion: variant {i}-{os.urandom(3).hex()} {tail}"
                rec("shared_prefix", rep, i, tL, call(base, args.model, p, 8))
    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    df["first"] = np.where(df.call_idx == 0, "call0", "call1+")
    print(df.groupby(["target_L", "condition", "first"]).ttft_s.median().unstack().round(3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vary", choices=["L", "k", "c"], default="L")
    ap.add_argument("--values", help="comma list overriding the default sweep points")
    ap.add_argument("--c", type=int, default=256, help="chunk size (tokens); fixed for vary=k, max chunk for vary=L")
    ap.add_argument("--k", type=int, default=4, help="chunks per prompt; fixed for vary=c")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--style", choices=list(ph.STYLE), default="explain")
    ap.add_argument("--think", action="store_true", help="do NOT prefill the empty <think> block (leave thinking on)")
    ap.add_argument("--ctx", type=int, default=34816, help="context length to load the model with")
    ap.add_argument("--max-call-s", type=float, default=120.0, help="skip this and larger points after a call this slow")
    ap.add_argument("--base", default="http://localhost:1234")
    ap.add_argument("--no-lms", action="store_true", help="do not (re)load the model via lms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache-check", action="store_true")
    ap.add_argument("--cache-L", type=lambda s: [int(x) for x in s.split(",")], default=[1024, 4096])
    args = ap.parse_args()
    corpus = ph.Corpus(seed=args.seed)
    if args.cache_check:
        args.out = args.out or "results/generation_cache_check.csv"
        args.repeats = min(args.repeats, 5) if "--repeats" not in sys.argv else args.repeats
        return cache_check(args, corpus)
    args.out = args.out or f"results/generation_{args.model.replace('/', '_')}_{args.vary}.csv"
    run_sweep(args, corpus)


if __name__ == "__main__":
    main()
