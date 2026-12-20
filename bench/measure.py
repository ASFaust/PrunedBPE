"""Measurement round: where is the headroom in held-out bytes/token? (docs/plan.md)

Engine, no gaps, no word boundaries. Three experiments, one JSON line per run:

  parse    with the vocabulary fixed, how many tokens does op-log replay (the encoder) use
           compared with the shortest segmentation into the same tokens (dynamic program) and
           with greedy longest match?
  mincount held-out and training bytes/token of recycling for several min_count values
  size     the same for several training sample sizes

All bytes/token numbers: higher = better.
    CPULIST=40 MEM=32G bench/run_limited.sh python bench/measure.py --corpus code --seed 1
"""
import argparse
import json
from pathlib import Path

from prunedbpe import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
END = -1


def build_trie(vocab):
    root = {}
    for t in vocab:
        node = root
        for b in t:
            node = node.setdefault(b, {})
        node[END] = True
    return root


def shortest(data, root):
    """Fewest tokens that cover data (every byte is a token, so a cover exists)."""
    n = len(data)
    best = [0] + [n + 1] * n
    for i in range(n):
        bi, node, j = best[i] + 1, root, i
        while j < n:
            node = node.get(data[j])
            if node is None:
                break
            j += 1
            if END in node and bi < best[j]:
                best[j] = bi
    return best[n]


def longest_match(data, root):
    """Tokens used by greedy longest match, left to right."""
    n, i, count = len(data), 0, 0
    while i < n:
        node, j, end = root, i, i + 1
        while j < n:
            node = node.get(data[j])
            if node is None:
                break
            j += 1
            if END in node:
                end = j
        i = end
        count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="code", choices=["code", "prose", "pycode"])
    ap.add_argument("--vocab", type=int, nargs="+", default=[4096, 16384, 32768])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exp", nargs="+", default=["parse", "mincount", "size"])
    ap.add_argument("--val-mb", type=float, default=0.5, help="held-out bytes used for the parse comparison")
    ap.add_argument("--space-prefix", default="off", choices=["off", "word", "strict"],
                    help="space rule; off (as in the recorded results), word (library default) or strict")
    args = ap.parse_args()
    args.space_prefix = {"off": False, "word": "word", "strict": True}[args.space_prefix]
    code = args.corpus == "code"
    mb = 5 if code else 32
    train = (DATA / f"{args.corpus}_train.txt").read_bytes()
    val = (DATA / f"{args.corpus}_val.txt").read_bytes()
    base = dict(corpus=args.corpus, seed=args.seed)

    def run(vocab, mb=mb, **kw):
        tok = Tokenizer.train([train], vocab, max_bytes=int(mb * 2**20), seed=args.seed, **{"space_prefix": args.space_prefix, **kw})
        return tok, tok.meta["train_bytes"] / tok.meta["train_tokens"]

    def out(**kw):
        print(json.dumps({**base, **{k: round(v, 4) if isinstance(v, float) else v for k, v in kw.items()}}),
              flush=True)

    for vocab in args.vocab:
        if "parse" in args.exp:
            part = val[: int(args.val_mb * 2**20)]
            for name, rec in (("plain", False), ("recycle", True)):
                tok, train_bpt = run(vocab, recycle=rec)
                root = build_trie(tok.vocab())
                out(exp="parse", vocab=vocab, config=name, train_bpt=train_bpt,
                    replay=len(part) / len(tok.encode(part)),
                    shortest=len(part) / shortest(part, root),
                    longest_match=len(part) / longest_match(part, root))
        if "mincount" in args.exp:
            for mc in (2, 3, 5, 10, 20, 50):
                tok, train_bpt = run(vocab, recycle=True, min_count=mc)
                out(exp="mincount", vocab=vocab, min_count=mc, train_bpt=train_bpt,
                    val_bpt=len(val) / len(tok.encode(val)), live=tok.vocab_size)
        if "size" in args.exp:
            for m in ((1.25, 2.5, 5, 10) if code else (4, 8, 16, 32, 64, 128)):
                tok, train_bpt = run(vocab, mb=m, recycle=True)
                out(exp="size", vocab=vocab, mb=m, train_bpt=train_bpt,
                    val_bpt=len(val) / len(tok.encode(val)))


if __name__ == "__main__":
    main()
