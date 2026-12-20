"""Decision experiment: do gap tokens beat recycling at realistic vocab sizes? (docs/plan.md)

For each vocab size and seed, trains plain / recycle / recycle + gaps on a random sample of the
training corpus (chunks drawn across the whole file, different per seed) and reports held-out
bytes/token (higher = better) on the full validation file. One JSON line per run.

Usage (resource-limited, one core is enough: training is sequential):
    CPULIST=40 MEM=24G bench/run_limited.sh python bench/decide.py --corpus code --seed 1
"""
import argparse
import json
import time
from pathlib import Path

from prunedbpe import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

CONFIGS = [
    ("plain", dict(recycle=False)),
    ("recycle", dict(recycle=True)),
    ("recycle+gaps", dict(recycle=True, gaps=True, gap_freeze_weight=1.0)),
    ("recycle+gaps after 0.9", dict(recycle=True, gaps=True, gap_freeze_weight=1.0, gap_after=0.9)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="code", choices=["code", "prose"])
    ap.add_argument("--vocab", type=int, nargs="+", default=[1024, 4096, 16384, 32768])
    ap.add_argument("--mb", type=float, default=None, help="training sample (default: code 5, prose 32)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--configs", nargs="+", default=[n for n, _ in CONFIGS])
    args = ap.parse_args()
    mb = args.mb or (5 if args.corpus == "code" else 32)
    train = (DATA / f"{args.corpus}_train.txt").read_bytes()
    val = (DATA / f"{args.corpus}_val.txt").read_bytes()
    for vocab in args.vocab:
        for name, kw in CONFIGS:
            if name not in args.configs:
                continue
            t0 = time.perf_counter()
            tok = Tokenizer.train([train], vocab, max_bytes=int(mb * 2**20), seed=args.seed, **kw)
            secs = time.perf_counter() - t0
            ids = tok.encode(val)
            assert tok.decode_bytes(ids) == val
            templates = {i for i in range(tok.vocab_size) if tok.is_template(i)}
            print(json.dumps(dict(
                corpus=args.corpus, mb=mb, seed=args.seed, vocab=vocab, config=name,
                val_bpt=round(len(val) / len(ids), 4), train_s=round(secs, 1), ops=len(tok.ops),
                templates=len(templates),
                template_share=round(sum(i in templates for i in ids) / len(ids), 4),
            )), flush=True)


if __name__ == "__main__":
    main()
