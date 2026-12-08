from __future__ import annotations
import glob
import os
import uuid
import numpy as np
import pandas as pd

PARQUET_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")
TOKENIZER_GLOB = os.path.expanduser(
    "~/.lmstudio/models/lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit/tokenizer.json")
THINK_OFF = "<think>\n\n</think>\n\n"

STYLE = {
    # explain = long answers, so tok/s isn't measured on 3 tokens
    "explain": "Answer the question using the context. First give the short answer, then explain your reasoning in detail.",
    "short": "Answer the question using the context. Reply with a short answer only.",
}


class Counter:
    # qwen tokenizer if it's there, otherwise guess from word count

    def __init__(self, path: str | None = None):
        path = path or next(iter(glob.glob(TOKENIZER_GLOB)), None)
        self.tok = None
        if path and os.path.exists(path):
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(path)

    def count(self, text: str) -> int:
        if self.tok is None:
            return int(round(len(text.split()) / 0.75))
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def cut(self, text: str, n: int) -> str:
        if self.tok is None:
            return " ".join(text.split()[: int(n * 0.75)])
        enc = self.tok.encode(text, add_special_tokens=False)
        if len(enc.ids) <= n:
            return text
        return text[: enc.offsets[n - 1][1]]


class Corpus:
    def __init__(self, tokenizer_path: str | None = None, seed: int = 0):
        files = glob.glob(PARQUET_GLOB)
        if not files:
            raise FileNotFoundError(PARQUET_GLOB)
        df = pd.read_parquet(files[0])
        self.questions = df["question"].tolist()
        self.answers = df["answer"].tolist()
        self.passages: list[str] = []
        self.ex_passages: list[list[int]] = []
        for ctx in df["context"]:
            idx = []
            for title, sents in zip(ctx["title"], ctx["sentences"]):
                idx.append(len(self.passages))
                self.passages.append(f"{title}: " + "".join(sents).strip())
            self.ex_passages.append(idx)
        self.counter = Counter(tokenizer_path)
        self.rng = np.random.default_rng(seed)

    def make_chunk(self, rng, c: int, first: list[int] | None = None) -> str:
        parts, n = [], 0
        order = list(first or [])
        while n < c + 8:
            i = order.pop(0) if order else int(rng.integers(len(self.passages)))
            parts.append(self.passages[i])
            n += self.counter.count(parts[-1]) + 1
        return self.counter.cut("\n".join(parts), c)


def render(system: str, user: str, think_off: bool = True) -> str:
    # chatml by hand. the empty think block stops qwen3.5 from thinking
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n" + (THINK_OFF if think_off else ""))


def _assemble(corpus, chunks, question, style, nonce, think_off):
    system = f"Request {nonce}. " + STYLE[style]
    ctx = "\n\n".join(f"[{i+1}] {ch}" for i, ch in enumerate(chunks))
    user = f"Context:\n{ctx}\n\nQuestion: {question}"
    return render(system, user, think_off)


def build_prompt(corpus: Corpus, rng=None, *, target_L: int | None = None, k: int | None = None,
                 c: int | None = None, style: str = "explain", think_off: bool = True,
                 factor: float = 1.0) -> dict:
    # either give target_L (total length, cut into chunks of c, default 256)
    # or k and c (k chunks of c tokens). factor = server tokens / local tokens, only for target_L
    rng = rng if rng is not None else corpus.rng
    ex = int(rng.integers(len(corpus.questions)))
    question = corpus.questions[ex]
    nonce = uuid.uuid4().hex[:12]
    gold = list(corpus.ex_passages[ex])  # these go at the start of chunk 1
    count = corpus.counter.count

    def build(sizes):
        chunks = [corpus.make_chunk(rng, s, gold if i == 0 else None) for i, s in enumerate(sizes)]
        return chunks, _assemble(corpus, chunks, question, style, nonce, think_off)

    if target_L is None:
        sizes = [c] * k
        chunks, prompt = build(sizes)
    else:
        cc = c or 256
        goal = target_L / factor
        base = count(_assemble(corpus, ["x"], question, style, nonce, think_off))
        budget = max(8, int(goal - base))
        kk = max(1, int(round(budget / cc)))
        sizes = [min(cc, budget)] * kk if kk == 1 else [cc] * (kk - 1) + [max(8, budget - cc * (kk - 1))]
        for _ in range(3):  # nudge the last chunk until the length is close
            chunks, prompt = build(sizes)
            diff = int(goal) - count(prompt)
            if abs(diff) <= 2:
                break
            sizes[-1] = max(8, sizes[-1] + diff)
    return {"prompt": prompt, "k": len(chunks), "c": c, "local_tokens": count(prompt),
            "question": question, "answer": corpus.answers[ex], "nonce": nonce}
