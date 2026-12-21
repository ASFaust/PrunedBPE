"""Generalization by selecting tokens on text the training did not see.

Split the training sample into halves A and B. Train larger than needed on A, then remove the
tokens that are cheapest to lose under the shortest parse of B until the vocab size is reached:
what survives is what also pays on text it was not fitted to. Then refine on everything.
Compared with normal training on all of it, and with overshoot + pruning on the same text.
Held-out bytes/token (higher = better); `valnew` = projects that are not in the training set.

    MEM=48G CPUS=4 bench/run_limited.sh python bench/generalize.py --corpus pycode --seed 1
"""
import argparse
import json
import os
import time
from pathlib import Path

from prunedbpe import Tokenizer, _core
from prunedbpe.corpus import sample_documents

DATA = Path(__file__).resolve().parent.parent / "data"

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default="pycode")
ap.add_argument("--vocab", type=int, nargs="+", default=[4096, 16384, 32768])
ap.add_argument("--mb", type=float, default=32)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--factors", type=float, nargs="+", default=[1.5, 2.5])
ap.add_argument("--split", default="alternate", choices=["alternate", "position", "position-swap"],
                help="A / B: alternating documents of one sample, or samples from the first / second half "
                     "of the corpus file (pycode: different projects)")
ap.add_argument("--same-text", action="store_true", help="also overshoot + prune on the training text itself (slow)")
args = ap.parse_args()
threads = int(os.environ.get("PRUNEDBPE_THREADS", "4"))
train = (DATA / f"{args.corpus}_train.txt").read_bytes()
vals = {n: (DATA / f"{args.corpus}_{n}.txt").read_bytes()[: 2 << 20]
        for n in ("val", "valnew") if (DATA / f"{args.corpus}_{n}.txt").exists()}
docs = sample_documents([train], int(args.mb * 2**20), 1 << 16, args.seed)
if args.split == "alternate":
    A, B = docs[0::2], docs[1::2]
else:
    h = len(train) // 2
    A = sample_documents([train[:h]], int(args.mb * 2**19), 1 << 16, args.seed)
    B = sample_documents([train[h:]], int(args.mb * 2**19), 1 << 16, args.seed)
    if args.split == "position-swap":
        A, B = B, A
    docs = A + B
nbytes = sum(map(len, docs))


def report(vocab, method, ops, t0, train_tokens=None, **kw):
    seg = _core.Segmenter(Tokenizer(ops).vocab())
    res = {n: round(len(t) / (len(seg.encode(t)) // 4), 4) for n, t in vals.items()}
    if train_tokens:
        res["train"] = round(nbytes / train_tokens, 4)
    print(json.dumps(dict(corpus=args.corpus, mb=args.mb, seed=args.seed, vocab=vocab, method=method, **res,
                          secs=round(time.perf_counter() - t0, 1), **kw)), flush=True)


for vocab in args.vocab:
    t0 = time.perf_counter()
    tok = Tokenizer.train(docs, vocab, refine=True, threads=threads)
    report(vocab, "all", tok.ops, t0, tok.meta["train_tokens"], split=args.split)
    for f in args.factors:
        big = 256 + int((vocab - 256) * f)
        if args.same_text:
            t0 = time.perf_counter()
            tok = Tokenizer.train(docs, vocab, refine=True, overshoot=f, threads=threads)
            report(vocab, f"all x{f}, prune on all, refine", tok.ops, t0, tok.meta["train_tokens"])
        t0 = time.perf_counter()
        r = _core.Refiner(B, Tokenizer.train(A, big, threads=threads).ops)
        r.prune(vocab, threads=threads)
        report(vocab, f"A x{f}, prune on B", r.ops(), t0)
        r2 = _core.Refiner(docs, r.ops())
        r2.run(space_prefix=2, threads=threads)
        report(vocab, f"A x{f}, prune on B, refine on all", r2.ops(), t0, r2.length, replaces=r2.stats()["replaces"])
