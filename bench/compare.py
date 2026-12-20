"""Compression and speed: PrunedBPE (plain / recycling) vs HuggingFace `tokenizers` BPE.

Metric: bytes per token on held-out data (higher = better compression), plus training time.
Writes bench/results/compare.json and prints a markdown table.

Run it resource-limited (see bench/run_limited.sh).

Usage: python bench/compare.py [--corpora code prose] [--vocab 1024 4096 16384] [--prose-mb 32]
"""
import argparse
import json
import time
from pathlib import Path

from prunedbpe import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "bench" / "results"


def corpus(name, prose_mb):
    if name == "code":
        return (DATA / "code_train.txt").read_bytes(), (DATA / "code_val.txt").read_bytes()
    if name == "prose":
        return (DATA / "prose_train.txt").read_bytes()[: prose_mb * 2**20], (DATA / "prose_val.txt").read_bytes()
    raise ValueError(name)


# Note: HF without pretokenization treats every document as one "word" and blows up in
# memory on large documents, so only the standard regex-pretokenized setup is compared.
def hf_bpe(train, val, vocab, regex):
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers import models, pre_tokenizers, trainers

    tk = HFTokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=regex)
    tr = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    # documents of 64 KiB, like PrunedBPE's chunks
    docs = [train[i:i + (1 << 16)].decode("utf-8", "ignore") for i in range(0, len(train), 1 << 16)]
    t0 = time.perf_counter()
    tk.train_from_iterator(docs, tr)
    secs = time.perf_counter() - t0
    n = len(tk.encode(val.decode("utf-8", "ignore")).ids)
    return dict(train_s=secs, val_bpt=len(val) / n, vocab=tk.get_vocab_size())


def ours(train, val, vocab, recycle, pretokenize=None):
    t0 = time.perf_counter()
    tok = Tokenizer.train([train], vocab, recycle=recycle, pretokenize=pretokenize)
    secs = time.perf_counter() - t0
    t1 = time.perf_counter()
    n = len(tok.encode(val))
    enc_s = time.perf_counter() - t1
    return dict(train_s=secs, val_bpt=len(val) / n, vocab=tok.vocab_size, ops=len(tok.ops),
                train_bpt=tok.meta["train_bytes"] / tok.meta["train_tokens"], encode_mb_s=len(val) / 2**20 / enc_s)


METHODS = {
    "hf-bpe (regex pretok)": lambda tr, va, v: hf_bpe(tr, va, v, True),
    "prunedbpe plain": lambda tr, va, v: ours(tr, va, v, False),
    "prunedbpe recycle": lambda tr, va, v: ours(tr, va, v, True),
    "prunedbpe plain (gpt2 pretok)": lambda tr, va, v: ours(tr, va, v, False, "gpt2"),
    "prunedbpe recycle (gpt2 pretok)": lambda tr, va, v: ours(tr, va, v, True, "gpt2"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="+", default=["code", "prose"])
    ap.add_argument("--vocab", nargs="+", type=int, default=[1024, 4096, 16384])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--prose-mb", type=int, default=32)
    ap.add_argument("--out", default="compare.json")
    args = ap.parse_args()

    rows = []
    for c in args.corpora:
        train, val = corpus(c, args.prose_mb)
        for v in args.vocab:
            for m in args.methods:
                r = METHODS[m](train, val, v)
                r.update(corpus=c, train_mb=round(len(train) / 2**20, 1), target_vocab=v, method=m)
                rows.append(r)
                print(json.dumps(r), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(rows, indent=1))

    print("\n| corpus | vocab | method | held-out bytes/token (higher = better) | train time |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['corpus']} ({r['train_mb']} MB) | {r['target_vocab']} | {r['method']} | "
              f"{r['val_bpt']:.3f} | {r['train_s']:.1f}s |")


if __name__ == "__main__":
    main()
