"""Tokenize a corpus for the language-model comparison: ours (`refine=True`) against the
standard (byte-level BPE with GPT-2 word boundaries, HF `tokenizers`), same vocab size, both
tokenizers trained on the same sample. Writes token ids (uint16) for the training text and the
held-out texts to data/lm/{corpus}_v{vocab}/{name}_{split}.npy, plus meta.json with the byte
counts (the comparison is in bits per byte).

    MEM=48G CPUS=8 bench/run_limited.sh python experiments/lm/prepare.py --corpus prose
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, pre_tokenizers, trainers

from prunedbpe import Tokenizer
from prunedbpe.corpus import sample_documents

ROOT = Path(__file__).resolve().parent.parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default="prose")
ap.add_argument("--vocab", type=int, default=16384)
ap.add_argument("--mb", type=float, default=128, help="training text for the language model")
ap.add_argument("--tok-mb", type=float, default=32, help="sample the tokenizers are trained on")
ap.add_argument("--val-mb", type=float, default=2)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--variants", nargs="+", default=["standard", "ours"])
args = ap.parse_args()
threads = int(os.environ.get("PRUNEDBPE_THREADS", "8"))
os.environ.setdefault("RAYON_NUM_THREADS", str(threads))
out = ROOT / "data" / "lm" / f"{args.corpus}_v{args.vocab}"
out.mkdir(parents=True, exist_ok=True)


def clean(b):  # both tokenizers must see the same bytes; HF takes str
    return b.decode("utf-8", "ignore").encode()


def chunks(b, size=1 << 20):  # cut at line ends, so neither tokenizer loses a token to the cut
    res, i = [], 0
    while i < len(b):
        j = b.find(b"\n", min(len(b), i + size))
        j = len(b) if j < 0 else j + 1
        res.append(b[i:j])
        i = j
    return res


texts = {"train": clean((ROOT / "data" / f"{args.corpus}_train.txt").read_bytes()[: int(args.mb * 2**20)])}
for n in ("val", "valnew"):
    p = ROOT / "data" / f"{args.corpus}_{n}.txt"
    if p.exists():
        texts[n] = clean(p.read_bytes()[: int(args.val_mb * 2**20)])
docs = sample_documents([texts["train"]], int(args.tok_mb * 2**20), 1 << 16, args.seed)
meta = dict(corpus=args.corpus, vocab=args.vocab, bytes={n: len(t) for n, t in texts.items()}, tokens={})

mpath = out / "meta.json"
if mpath.exists():  # add variants to an existing directory
    old = json.loads(mpath.read_text())
    assert old["bytes"] == meta["bytes"], "other text than the existing variants"
    meta["tokens"] = old["tokens"]


def standard():
    hf = HFTokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    hf.train_from_iterator([d.decode("utf-8", "ignore") for d in docs],
                           trainers.BpeTrainer(vocab_size=args.vocab, min_frequency=2, show_progress=False,
                                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    hf.save(str(out / "standard.json"))
    return lambda cs: [e.ids for e in hf.encode_batch([c.decode() for c in cs])]


def ours(shortest=None, **kw):
    def make():
        tok = Tokenizer.train(docs, args.vocab, threads=threads, **kw)
        return lambda cs: tok.encode_batch(cs, threads=threads, shortest=shortest)
    return make


VARIANTS = {
    "standard": standard,                                         # BPE inside GPT-2 words (HF)
    "ours": ours(refine=True),                                    # recycling, space rule, shortest parse, refinement
    "plain": ours(recycle=False, space_prefix=False),             # plain BPE, tokens may span words
    "recycle": ours(),                                            # + recycling and space rule, replay encoder
    "recycle_short": ours(shortest=True),                         # the same vocabulary, shortest parse
    "word_recycle": ours(pretokenize="gpt2", space_prefix=False),  # standard word boundaries + recycling
}
for name in args.variants:
    t0 = time.perf_counter()
    enc = VARIANTS[name]()
    print(f"{name} trained in {time.perf_counter() - t0:.0f}s", flush=True)
    meta["tokens"][name] = {}
    for split, text in texts.items():
        t0 = time.perf_counter()
        ids = np.concatenate([np.asarray(x, dtype=np.int64) for x in enc(chunks(text))])
        assert ids.max() < args.vocab <= 65536, ids.max()
        np.save(out / f"{name}_{split}.npy", ids.astype(np.uint16))
        meta["tokens"][name][split] = int(len(ids))
        print(f"{name:13s} {split:7s} {len(ids):>10d} tokens  {len(text) / len(ids):.3f} bytes/token "
              f"(higher = better)  [{time.perf_counter() - t0:.0f}s]", flush=True)
(out / "meta.json").write_text(json.dumps(meta, indent=1))
