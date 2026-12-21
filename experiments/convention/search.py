"""Edge conventions chosen by rollout.

Which bytes should never end (or never start) a token is a decision with a long horizon: greedy
merging attaches the space to the end of words ("e " is the most frequent pair) although on
prose the other convention ends 2-3% shorter. No local term sees that, so the value of the
constraint is estimated by rollout: train on a small sample with and without it and keep it if
the encoding of other training text gets shorter. Greedy forward selection over the most
frequent bytes, then one full training with the chosen bans.

    MEM=16G CPUS=4 bench/run_limited.sh python experiments/convention/search.py --corpus prose
"""
import argparse
import collections
import json
import os
import time
from pathlib import Path

from prunedbpe import Tokenizer, _core
from prunedbpe.corpus import sample_documents

DATA = Path(__file__).resolve().parents[2] / "data"


def bpt(tok, texts):
    seg = _core.Segmenter(tok.vocab())
    return sum(map(len, texts)) / sum(len(seg.encode(t)) // 4 for t in texts)


def search(docs, probe, vocab, top, min_gain, threads, log, punct=False, base=None):
    """Greedy forward selection of (side, byte) bans by rollout on docs, scored on probe."""
    freq = collections.Counter()
    for d in docs:
        freq.update(d)
    common = [c for c, _ in freq.most_common() if not punct or not (chr(c).isalnum() or c >= 128)][:top]
    cands = [(side, bytes([c])) for c in common for side in ("ban_end", "ban_start")]
    chosen = {"ban_start": b"", "ban_end": b""}
    base = base or {"space_prefix": False}

    def value(bans):
        return bpt(Tokenizer.train(docs, vocab, recycle=False, threads=threads, **base, **bans), probe)

    best = value(chosen)
    log(f"rollout baseline {best:.4f}")
    while cands:
        scored = []
        for side, c in cands:
            bans = dict(chosen)
            bans[side] = bans[side] + c
            scored.append((value(bans), side, c))
        scored.sort(reverse=True)
        log("  " + ", ".join(f"{s[4:]} {c!r} {100 * (v / best - 1):+.2f}%" for v, s, c in scored[:6]))
        v, side, c = scored[0]
        if v < best * (1 + min_gain):
            break
        chosen[side] += c
        best = v
        log(f"chose {side} {c!r}: {best:.4f}")
        # go on with the candidates that were not clearly harmful; one side per byte
        cands = [(s, x) for vv, s, x in scored[1:] if x != c and vv >= scored[0][0] * (1 - 10 * min_gain)]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="prose")
    ap.add_argument("--vocab", type=int, nargs="+", default=[4096, 16384, 32768])
    ap.add_argument("--mb", type=float, default=32)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rollout-mb", type=float, default=2)
    ap.add_argument("--rollout-vocab", type=int, default=0, help="0: vocab scaled by the sample size, at least 1024")
    ap.add_argument("--top", type=int, default=8, help="candidate bytes: the most frequent ones")
    ap.add_argument("--min-gain", type=float, default=0.003)
    ap.add_argument("--punct", action="store_true", help="candidates: the most frequent bytes that are not letters or digits")
    ap.add_argument("--space-prefix", default="off", choices=["off", "word", "strict"],
                    help="space rule in force during the search and the final training")
    args = ap.parse_args()
    threads = int(os.environ.get("PRUNEDBPE_THREADS", "4"))
    train = (DATA / f"{args.corpus}_train.txt").read_bytes()
    val = [(DATA / f"{args.corpus}_val.txt").read_bytes()[: 2 << 20]]
    docs = sample_documents([train], int(args.mb * 2**20), 1 << 16, args.seed)
    n = max(2, int(len(docs) * args.rollout_mb / args.mb))
    small, probe = docs[:n], docs[n:2 * n]
    log = lambda m: print("# " + m, flush=True)
    for vocab in args.vocab:
        rv = args.rollout_vocab or max(1024, int(256 + (vocab - 256) * (args.rollout_mb / args.mb) ** 0.5))
        t0 = time.perf_counter()
        log(f"vocab {vocab}: rollouts on {args.rollout_mb} MB with vocab {rv}")
        base = {"space_prefix": {"off": False, "word": "word", "strict": True}[args.space_prefix]}
        bans = search(small, probe, rv, args.top, args.min_gain, threads, log, args.punct, base)
        t_search = time.perf_counter() - t0
        for name, kw in (("free", {}), ("rollout bans", bans)):
            t0 = time.perf_counter()
            tok = Tokenizer.train(docs, vocab, recycle=True, refine=True, threads=threads, **base, **kw)
            print(json.dumps(dict(corpus=args.corpus, mb=args.mb, seed=args.seed, vocab=vocab, method=name,
                                  ban_start=kw.get("ban_start", b"").decode("latin1"),
                                  ban_end=kw.get("ban_end", b"").decode("latin1"),
                                  val=round(bpt(tok, val), 4), train_s=round(time.perf_counter() - t0, 1),
                                  search_s=round(t_search, 1) if kw else 0)), flush=True)


if __name__ == "__main__":
    main()
