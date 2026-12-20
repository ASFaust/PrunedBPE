"""Our current best against the standard setup: byte-level BPE with GPT-2 pretokenization
(merges never cross word boundaries), trained with HuggingFace `tokenizers` on the same sample.
Held-out bytes/token (higher = better), each with its own encoder.

    MEM=48G CPUS=4 bench/run_limited.sh python bench/standard.py --corpus prose --seed 1
"""
import argparse
import json
import os
import time
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, pre_tokenizers, trainers

from prunedbpe import Tokenizer
from prunedbpe.corpus import sample_documents

DATA = Path(__file__).resolve().parent.parent / "data"
ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default="prose")
ap.add_argument("--vocab", type=int, nargs="+", default=[4096, 16384, 32768])
ap.add_argument("--mb", type=float, default=32)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
threads = int(os.environ.get("PRUNEDBPE_THREADS", "4"))
os.environ.setdefault("RAYON_NUM_THREADS", str(threads))
train = (DATA / f"{args.corpus}_train.txt").read_bytes()
vals = {n: (DATA / f"{args.corpus}_{n}.txt").read_bytes()[: 2 << 20]
        for n in ("val", "valnew") if (DATA / f"{args.corpus}_{n}.txt").exists()}
docs = sample_documents([train], int(args.mb * 2**20), 1 << 16, args.seed)


def out(vocab, method, enc, secs):
    res = {n: round(len(t) / enc(t), 4) for n, t in vals.items()}
    print(json.dumps(dict(corpus=args.corpus, mb=args.mb, seed=args.seed, vocab=vocab, method=method, **res,
                          secs=round(secs, 1))), flush=True)


for vocab in args.vocab:
    tk = HFTokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tr = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t0 = time.perf_counter()
    tk.train_from_iterator([d.decode("utf-8", "ignore") for d in docs], tr)
    out(vocab, "standard: BPE, GPT-2 word boundaries (HF)", lambda t: len(tk.encode(t.decode("utf-8", "ignore")).ids),
        time.perf_counter() - t0)
    for name, kw in (("ours: plain BPE, no word boundaries, no space rule", dict(recycle=False, space_prefix=False)),
                     ("ours: recycle", dict(space_prefix=False)),
                     ("ours: recycle + refine", dict(space_prefix=False, refine=True)),
                     ("ours: default + refine (space rule)", dict(refine=True))):
        t0 = time.perf_counter()
        tok = Tokenizer.train(docs, vocab, threads=threads, **kw)
        out(vocab, name, lambda t: len(tok.encode(t)), time.perf_counter() - t0)
