"""Scale check: time and peak memory of training (recycle + refine) as the corpus and vocab grow.

    MEM=120G CPUS=8 bench/run_limited.sh python bench/scale.py --corpus pycode --mb 64 128 317 --vocab 65536
"""
import argparse
import json
import os
import resource
import time
from pathlib import Path

from prunedbpe import Tokenizer, _core
from prunedbpe.corpus import sample_documents

DATA = Path(__file__).resolve().parent.parent / "data"

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default="pycode")
ap.add_argument("--mb", type=float, nargs="+", default=[64, 128])
ap.add_argument("--vocab", type=int, nargs="+", default=[65536])
ap.add_argument("--no-refine", action="store_true")
args = ap.parse_args()
threads = int(os.environ.get("PRUNEDBPE_THREADS", "4"))
train = (DATA / f"{args.corpus}_train.txt").read_bytes()
val = (DATA / f"{args.corpus}_val.txt").read_bytes()[: 2 << 20]
for mb in args.mb:
    docs = sample_documents([train], int(mb * 2**20), 1 << 16, 1)
    for vocab in args.vocab:
        t0 = time.perf_counter()
        tok = Tokenizer.train(docs, vocab, refine=not args.no_refine, threads=threads)
        secs = time.perf_counter() - t0
        st = tok.meta.get("refine_stats") or {}
        seg = _core.Segmenter(tok.vocab())
        print(json.dumps(dict(corpus=args.corpus, mb=round(sum(map(len, docs)) / 2**20, 1), vocab=vocab,
                              threads=threads, secs=round(secs, 1), ops=len(tok.ops),
                              refine_replaces=st.get("replaces"),
                              meta_times={k: round(v, 1) for k, v in tok.meta.items()
                                          if k.endswith("_s") or k.startswith("t_")},
                              peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                              val_bpt=round(len(val) / (len(seg.encode(val)) // 4), 4))), flush=True)
