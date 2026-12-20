"""Prototype: training under the shortest-parse transition (docs/framework.md), merges only.

State = the vocabulary (a set of byte strings). The parse is the shortest segmentation of the
training sample with it (C++ Segmenter), recomputed after every (batch of) action(s).

  add c = (a, b)      candidate = concatenation of two tokens adjacent in the current parse;
                      immediate gain >= its pair count (rewriting the occurrences is a valid parse)
  remove k            immediate cost <= count(k) * (cover(k) - 1), cover(k) = the fewest other
                      tokens that spell k
  replace k -> c      gain >= count(c) - cost bound of k, taken if >= min_gain

Phases: grow to the vocab size by adds (from bytes, or start from the engine's recycled
vocabulary with --init recycle), then replace until no replace has a positive bound; with
--trials also replaces with a non-positive bound, judged by the true re-parse and reverted if
they do not help. Several disjoint actions are applied per re-parse (--batch); the bound still
holds for the batch. The output compares the bound with the true change in length.

Reports held-out bytes/token (higher = better) next to the engine's vocabularies on the same
training sample.

    CPULIST=40 MEM=16G bench/run_limited.sh python experiments/shortest/train.py --corpus prose --mb 1 --vocab 4096
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from prunedbpe import Tokenizer, _core
from prunedbpe.corpus import sample_documents

DATA = Path(__file__).resolve().parent.parent.parent / "data"


class Vocab:
    def __init__(self, tokens):
        self.tok = list(tokens)                 # id -> bytes (b"" = dead)
        self.index = {t: i for i, t in enumerate(self.tok) if t}
        self.free = [i for i, t in enumerate(self.tok) if not t]

    @property
    def live(self):
        return len(self.index)

    def add(self, s):
        i = self.free.pop() if self.free else len(self.tok)
        if i == len(self.tok):
            self.tok.append(s)
        else:
            self.tok[i] = s
        self.index[s] = i
        return i

    def remove(self, i):
        del self.index[self.tok[i]]
        self.tok[i] = b""
        self.free.append(i)

    def cover(self, s):
        """Fewest live tokens, other than s itself, that spell the string s."""
        idx = self.index
        n = len(s)
        best = [0] + [n + 1] * n
        for a in range(n):
            if best[a] > n:
                continue
            for b in range(a + 1, n + 1):
                if (b - a < n) and s[a:b] in idx and best[a] + 1 < best[b]:
                    best[b] = best[a] + 1
        return best[n]


def parse(vocab, docs):
    """Shortest parse: total length, token counts, adjacent pairs (keys a << 32 | b) with counts."""
    seg = _core.Segmenter(vocab.tok)
    ids = [np.frombuffer(seg.encode(d), dtype=np.int32) for d in docs]
    length = sum(len(x) for x in ids)
    tc = np.bincount(np.concatenate(ids), minlength=len(vocab.tok))
    keys = np.concatenate([(x[:-1].astype(np.int64) << 32) | x[1:] for x in ids if len(x) > 1])
    pk, pcnt = np.unique(keys, return_counts=True)
    order = np.argsort(-pcnt, kind="stable")
    return length, tc, pk[order], pcnt[order]


def top_pairs(vocab, pk, pcnt, n, min_count, banned=()):
    """Up to n best pairs with pairwise disjoint tokens, none of them in `banned`."""
    used, out = set(banned), []
    for key, c in zip(pk.tolist(), pcnt.tolist()):
        if c < min_count or len(out) == n:
            break
        a, b = key >> 32, key & 0xFFFFFFFF
        if a == b:
            c //= 2                          # runs a a a: at least half of the adjacencies apply
            if c < min_count:
                continue
        if a in used or b in used or vocab.tok[a] + vocab.tok[b] in vocab.index:
            continue
        used.update((a, b))
        out.append((a, b, c))
    return out


def train(docs, vocab_size, init, batch, min_count=2, min_gain=1, trials=0, log=None):
    vocab = Vocab(init)
    stats = dict(adds=0, parses=0, bound_replaces=0, bound_bound=0, bound_true=0,
                 exact_replaces=0, exact_bound=0, exact_true=0)
    L, tc, pk, pcnt = parse(vocab, docs)
    while vocab.live < vocab_size:          # ---- grow
        picks = top_pairs(vocab, pk, pcnt, min(batch, vocab_size - vocab.live), min_count)
        if not picks:
            break
        for a, b, c in picks:
            vocab.add(vocab.tok[a] + vocab.tok[b])
        stats["adds"] += len(picks)
        L, tc, pk, pcnt = parse(vocab, docs)
        stats["parses"] += 1
        if log and stats["parses"] % 100 == 0:
            log(f"  grow: live {vocab.live} length {L}")
    state = replace_phase(vocab, docs, (L, tc, pk, pcnt), batch, min_count, min_gain, False, 0, stats, log)
    if trials:
        state = replace_phase(vocab, docs, state, batch, min_count, min_gain, True, trials, stats, log)
    return vocab, state[0], stats


def replace_phase(vocab, docs, state, batch, min_count, min_gain, exact, max_fails, stats, log):
    """Replace until nothing is left to gain.

    exact=False: only replaces whose bound is positive (they cannot fail).
    exact=True:  also replaces with a non-positive bound, evaluated by the true re-parse and
                 reverted if the parse does not get shorter; a token whose single replace fails is
                 set aside until the next success; stops after max_fails failures in a row.
    """
    L, tc, pk, pcnt = state
    tag = "exact" if exact else "bound"
    tabu, fails, b = set(), 0, batch
    while True:
        cand = [i for i in np.argsort(tc, kind="stable")[: 4 * b + 320 + len(tabu)].tolist()
                if len(vocab.tok[i]) > 1 and i not in tabu][: 4 * b + 64]
        costs = sorted((int(tc[i]) * (vocab.cover(vocab.tok[i]) - 1) if tc[i] else 0, i) for i in cand)
        picks = top_pairs(vocab, pk, pcnt, b, min_count, banned=cand)
        # Removal costs must hold for the whole batch: a token's cover may not use another token
        # that is removed with it. Take the cheapest ones out, then cost each against the rest.
        out_ids = [i for _, i in costs[: len(picks)]]
        strings = {i: vocab.tok[i] for i in out_ids}
        for i in out_ids:
            del vocab.index[strings[i]]
        costs = sorted((int(tc[i]) * (vocab.cover(strings[i]) - 1) if tc[i] else 0, i) for i in out_ids)
        plan = [(k, a, b_, c - cost) for (cost, k), (a, b_, c) in zip(costs, picks)
                if exact or c - cost >= min_gain]
        for i in out_ids:                    # restore; the planned ones are removed properly below
            vocab.index[strings[i]] = i
        if not plan:
            break
        saved = (list(vocab.tok), dict(vocab.index), list(vocab.free))
        new = [vocab.tok[a] + vocab.tok[b_] for _, a, b_, _ in plan]
        for k, *_ in plan:
            vocab.remove(k)
        for s in new:
            vocab.add(s)
        L2, tc2, pk2, pcnt2 = parse(vocab, docs)
        stats["parses"] += 1
        bound = sum(g for *_, g in plan)
        if L - L2 >= min_gain:
            stats[f"{tag}_replaces"] += len(plan)
            stats[f"{tag}_bound"] += bound
            stats[f"{tag}_true"] += L - L2
            L, tc, pk, pcnt = L2, tc2, pk2, pcnt2
            tabu, fails, b = set(), 0, batch
        else:
            assert exact, "a replace with a positive bound did not shorten the parse"
            vocab.tok, vocab.index, vocab.free = saved
            if len(plan) > 1:
                b = max(1, len(plan) // 2)
            else:
                tabu.add(plan[0][0])
                fails += 1
                if fails >= max_fails:
                    break
        if log and stats["parses"] % 50 == 0:
            log(f"  {tag}: {stats[f'{tag}_replaces']} replaces, length {L}, last bound {bound} true {state[0] - L2}")
    return L, tc, pk, pcnt


def bpt(vocab, docs):
    seg = _core.Segmenter(vocab.tok)
    return sum(map(len, docs)) / sum(len(seg.encode(d)) // 4 for d in docs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="prose", choices=["code", "prose", "pycode"])
    ap.add_argument("--mb", type=float, default=1.0)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8, help="disjoint actions per re-parse")
    ap.add_argument("--trials", type=int, default=0,
                    help="after the bound-only replaces: also try replaces with a non-positive bound, "
                         "judged by the true re-parse; stop after this many failures in a row")
    ap.add_argument("--init", nargs="+", default=["bytes", "recycle"],
                    help="start from the bytes (grow, then replace) and/or from the engine's recycled vocabulary")
    args = ap.parse_args()
    train_all = (DATA / f"{args.corpus}_train.txt").read_bytes()
    val = [(DATA / f"{args.corpus}_val.txt").read_bytes()[: 2 << 20]]
    docs = sample_documents([train_all], int(args.mb * 2**20), 1 << 16, args.seed)
    nbytes = sum(map(len, docs))
    base = dict(corpus=args.corpus, mb=args.mb, vocab=args.vocab, seed=args.seed)

    def out(**kw):
        print(json.dumps({**base, **{k: round(v, 4) if isinstance(v, float) else v for k, v in kw.items()}}),
              flush=True)

    engine = {}
    for name, rec in (("plain", False), ("recycle", True)):
        tok = Tokenizer.train(docs, args.vocab, recycle=rec, space_prefix=False)
        engine[name] = tok
        v = Vocab(tok.vocab())
        out(method=f"engine {name}", train_replay=nbytes / tok.meta["train_tokens"],
            train_shortest=bpt(v, docs), val_replay=len(val[0]) / len(tok.encode(val[0])),
            val_shortest=bpt(v, val))
    log = lambda m: print(m, file=sys.stderr, flush=True)
    for init in args.init:
        t0 = time.perf_counter()
        start = [bytes([i]) for i in range(256)] if init == "bytes" else engine["recycle"].vocab()
        vocab, L, stats = train(docs, args.vocab, start, args.batch, trials=args.trials, log=log)
        out(method=f"shortest-parse training, init {init}", train_shortest=nbytes / L, val_shortest=bpt(vocab, val),
            live=vocab.live, secs=round(time.perf_counter() - t0), **stats)


if __name__ == "__main__":
    main()
