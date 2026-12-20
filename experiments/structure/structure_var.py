"""Prototype 2: templates trained with variable hole lengths.

Level 1 as before (BPE with GPT-2 pretokenization). Level 2 learns templates (P, S, n): level-1
token sequences P and S around a hole of exactly n units (1 <= n <= K); the hole length is part
of the template, so a template is one token and needs no count token. Token stream:

    unit := base | R_m unit | G_t unit^n(t)

Greedy ops, each saving one token per occurrence:
    G(a, b, n) : a u1..un b  -> template ((a), (b), n)     innermost: no a or b inside the hole
    L(c, t)    : c t(...)    -> template (c + P, S, n)
    R(t, d)    : t(...) d    -> template (P, S + d, n)
Encoding replays the ops in training order (with fixpoints, so nested occurrences collapse from
the inside out), then compresses runs of identical units with R_m (2 <= m <= K).

    MEM=8G CPUS=4 bench/run_limited.sh python experiments/structure/structure_var.py --corpus code
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from structure import load  # noqa: E402

from prunedbpe import Tokenizer  # noqa: E402


class Structure:
    def __init__(self, tok: Tokenizer, K: int = 8):
        self.tok, self.V1, self.K = tok, tok.vocab_size, K
        self.templates = []   # (P, S, n)
        self.ops = []         # (kind, x, y, t)
        self.info, self.ids, self.cost, self.tmpl = [], {}, [], []
        self._tmpl_arr = None

    # ---------------------------------------------------------------- units
    def unit(self, info):
        u = self.ids.get(info)
        if u is None:
            u = self.V1 + len(self.info)
            self.ids[info] = u
            self.info.append(info)
            if info[0] == "T":
                self.cost.append(1 + sum(self.ucost(c) for c in info[2]))
                self.tmpl.append(info[1])
            else:
                self.cost.append(1 + self.ucost(info[1]))
                self.tmpl.append(-1)
        return u

    def ucost(self, u):
        return 1 if u < self.V1 else self.cost[u - self.V1]

    def tmpl_arr(self):
        if self._tmpl_arr is None or len(self._tmpl_arr) != self.V1 + len(self.tmpl):
            self._tmpl_arr = np.concatenate([np.full(self.V1, -1, np.int64), np.array(self.tmpl, np.int64)])
        return self._tmpl_arr

    def length(self, seq):
        return int(np.concatenate([np.ones(self.V1, np.int64), np.array(self.cost, np.int64)])[seq].sum())

    @property
    def vocab_size(self):
        return self.V1 + (self.K - 1) + len(self.templates)

    # ---------------------------------------------------------------- matching
    def clean_hole(self, seq, n):
        """mask[i]: positions i+1..i+n contain neither seq[i] nor seq[i+n+1] (innermost/nearest)."""
        L = len(seq) - n - 1
        ok = np.ones(L, bool)
        a, b = seq[:L], seq[n + 1: n + 1 + L]
        for k in range(1, n + 1):
            mid = seq[k: k + L]
            ok &= (mid != a) & (mid != b)
        return ok

    def candidates(self, seq):
        V1, K = self.V1, self.K
        base = seq < V1
        best = (0, None)
        for n in range(1, K + 1):
            L = len(seq) - n - 1
            if L <= 0:
                break
            m = base[:L] & base[n + 1: n + 1 + L]
            if n > 1:
                m &= self.clean_hole(seq, n)
            if m.any():
                bc = np.bincount(seq[:L][m] * V1 + seq[n + 1: n + 1 + L][m])
                k = int(bc.argmax())
                if bc[k] > best[0]:
                    best = (int(bc[k]), ("G", k // V1, k % V1, n))
        nt = len(self.templates)
        if nt:
            tm = self.tmpl_arr()[seq]
            m = base[:-1] & (tm[1:] >= 0)
            if m.any():
                bc = np.bincount(seq[:-1][m] * nt + tm[1:][m])
                k = int(bc.argmax())
                if bc[k] > best[0]:
                    best = (int(bc[k]), ("L", k // nt, k % nt))
            m = (tm[:-1] >= 0) & base[1:]
            if m.any():
                bc = np.bincount(tm[:-1][m] * V1 + seq[1:][m])
                k = int(bc.argmax())
                if bc[k] > best[0]:
                    best = (int(bc[k]), ("R", k // V1, k % V1))
        return best

    def apply(self, seq, op):
        kind, t = op[0], op[-1]
        if kind == "G":
            a, b, n = op[1], op[2], op[3]
            while True:  # fixpoint: nested occurrences collapse from the inside out
                L = len(seq) - n - 1
                if L <= 0:
                    return seq
                m = (seq[:L] == a) & (seq[n + 1: n + 1 + L] == b)
                if n > 1:
                    m &= self.clean_hole(seq, n)
                idx = np.flatnonzero(m)
                if len(idx) == 0:
                    return seq
                sel, last = [], -1
                for i in idx.tolist():
                    if i >= last:
                        sel.append(i)
                        last = i + n + 2
                keep = np.ones(len(seq), bool)
                seq = seq.copy()
                for i in sel:
                    seq[i] = self.unit(("T", t, tuple(int(x) for x in seq[i + 1: i + n + 1])))
                    keep[i + 1: i + n + 2] = False
                seq = seq[keep]
        tm = self.tmpl_arr()[seq]
        if kind == "L":
            idx = np.flatnonzero((seq[:-1] == op[1]) & (tm[1:] == op[2]))
            src = idx + 1
        else:
            idx = np.flatnonzero((tm[:-1] == op[1]) & (seq[1:] == op[2]))
            src = idx
        if len(idx) == 0:
            return seq
        seq = seq.copy()
        seq[idx] = [self.unit(("T", t, self.info[int(u) - self.V1][2])) for u in seq[src].tolist()]
        return np.delete(seq, idx + 1)

    def repeats(self, seq):
        n = len(seq)
        if n < 2:
            return seq
        starts = np.concatenate([[0], np.flatnonzero(seq[1:] != seq[:-1]) + 1])
        lens = np.diff(np.concatenate([starts, [n]]))
        pieces, prev = [], 0
        for r in np.flatnonzero(lens >= 2):
            s, L, u = int(starts[r]), int(lens[r]), int(seq[starts[r]])
            c = self.ucost(u)
            out, rem = [], L
            while rem > 0:
                m = min(rem, self.K)
                out += [self.unit(("R", u, m))] if (m >= 2 and m * c > 1 + c) else [u] * m
                rem -= m
            if len(out) < L:
                pieces += [seq[prev:s], np.array(out, np.int64)]
                prev = s + L
        if not pieces:
            return seq
        pieces.append(seq[prev:])
        return np.concatenate(pieces)

    # ---------------------------------------------------------------- train / encode
    def train(self, ids, n_templates, min_count=2, log=None):
        seq = self.repeats(np.asarray(ids, np.int64))
        for step in range(n_templates):
            cnt, key = self.candidates(seq)
            if cnt < min_count:
                break
            t = len(self.templates)
            if key[0] == "G":
                self.templates.append(((key[1],), (key[2],), key[3]))
            elif key[0] == "L":
                P, S, n = self.templates[key[2]]
                self.templates.append(((key[1],) + P, S, n))
            else:
                P, S, n = self.templates[key[1]]
                self.templates.append((P, S + (key[2],), n))
            op = key + (t,)
            self.ops.append(op)
            seq = self.apply(seq, op)
            if log and step % 100 == 0:
                log(f"  step {step}: {key[0]} x{cnt}  {self.show_template(t)}")
        return seq

    def encode(self, ids):
        seq = self.repeats(np.asarray(ids, np.int64))
        for op in self.ops:
            seq = self.apply(seq, op)
        return self.repeats(seq)

    # ---------------------------------------------------------------- token stream
    def tok_R(self, m): return self.V1 + m - 2
    def tok_G(self, t): return self.V1 + (self.K - 1) + t

    def flatten(self, seq):
        out, stack = [], list(reversed(seq.tolist()))
        while stack:
            u = stack.pop()
            if u < self.V1:
                out.append(u)
                continue
            info = self.info[u - self.V1]
            if info[0] == "R":
                out.append(self.tok_R(info[2]))
                stack.append(info[1])
            else:
                out.append(self.tok_G(info[1]))
                stack.extend(reversed(info[2]))
        return out

    def unflatten(self, toks):
        V1, K, pos = self.V1, self.K, 0
        sys.setrecursionlimit(100000)

        def unit():
            nonlocal pos
            x = toks[pos]
            pos += 1
            if x < V1:
                return [x]
            if x < V1 + K - 1:
                return unit() * (x - V1 + 2)
            P, S, n = self.templates[x - V1 - (K - 1)]
            inner = []
            for _ in range(n):
                inner += unit()
            return list(P) + inner + list(S)

        out = []
        while pos < len(toks):
            out += unit()
        return out

    # ---------------------------------------------------------------- display
    def show_base(self, ids):
        return "".join(self.tok.show(i) for i in ids).replace(" ", "·").replace("\n", "↵").replace("\t", "⇥")

    def show_template(self, t):
        P, S, n = self.templates[t]
        return self.show_base(P) + ("␣" if n == 1 else f"␣{n}") + self.show_base(S)


def pieces(st: Structure, text):
    """(bytes, [viz.Piece]): every level-2 token with the byte spans it covers."""
    from prunedbpe.viz import Piece, _visible
    data = text.encode() if isinstance(text, str) else text
    seq = st.encode(st.tok.encode(data))
    vocab = st.tok.vocab()
    blen = [len(v) for v in vocab]
    out = []

    def ulen(u):
        if u < st.V1:
            return blen[u]
        info = st.info[u - st.V1]
        if info[0] == "R":
            return info[2] * ulen(info[1])
        P, S, _ = st.templates[info[1]]
        return sum(blen[x] for x in P + S) + sum(ulen(c) for c in info[2])

    def emit(u, o):
        first = len(out)
        if u < st.V1:
            out.append(Piece(len(out), u, [(o, o + blen[u])], _visible(vocab[u])))
            return out[first:]
        info = st.info[u - st.V1]
        if info[0] == "R":
            x, m = info[1], info[2]
            L = ulen(x)
            out.append(Piece(len(out), st.tok_R(m), [(o, o + m * L)], f"×{m}", True))
            for p in emit(x, o):
                p.spans = [(a + k * L, b + k * L) for k in range(m) for a, b in p.spans]
            return out[first:]
        t, ch = info[1], info[2]
        P, S, _ = st.templates[t]
        lp, ls = sum(blen[x] for x in P), sum(blen[x] for x in S)
        g = Piece(len(out), st.tok_G(t), [(o, o + lp)], st.show_template(t))
        out.append(g)
        q = o + lp
        for c in ch:
            emit(c, q)
            q += ulen(c)
        g.spans.append((q, q + ls))
        return out[first:]

    o = 0
    for u in seq.tolist():
        emit(u, o)
        o += ulen(u)
    assert o == len(data)
    return data, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["code", "prose"], default="code")
    ap.add_argument("--mb", type=float, default=10)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--configs", nargs="+", default=["400:1", "400:8", "200:8", "600:8"], help="T:K")
    ap.add_argument("--show", type=int, default=30, help="print the first templates of the last config")
    ap.add_argument("--save", help="pickle the last config's model here")
    args = ap.parse_args()
    train = load(f"data/{args.corpus}_train.txt", args.mb)
    val = load(f"data/{args.corpus}_val.txt", None)
    print(f"{args.corpus}: train {len(train) / 2**20:.1f} MB, vocab {args.vocab} (val bytes/token, higher = better)")
    base = Tokenizer.train(train, args.vocab, pretokenize="gpt2")
    print(f"{'BPE (gpt2 pretok) only':32s} {len(val) / len(base.encode(val)):.3f}")
    for cfg in args.configs:
        T, K = (int(x) for x in cfg.split(":"))
        t0 = time.perf_counter()
        V1 = args.vocab - (K - 1) - T
        tok = Tokenizer.train(train, V1, pretokenize="gpt2")
        st = Structure(tok, K)
        st.train(tok.encode(train), T)
        ids = tok.encode(val)
        seq = st.encode(ids)
        flat = st.flatten(seq)
        assert st.unflatten(flat) == ids and max(flat) < st.vocab_size
        lens = np.bincount([n for _, _, n in st.templates], minlength=K + 1)[1:]
        print(f"V1 {V1} + {len(st.templates)} tmpl (K={K})".ljust(32) + f" {len(val) / len(flat):.3f}"
              f"   hole lengths 1..K: {lens.tolist()}   [{time.perf_counter() - t0:.0f}s]")
        if cfg == args.configs[-1] and args.save:
            import pickle
            with open(args.save, "wb") as f:
                pickle.dump(st, f)
        if cfg == args.configs[-1] and args.show:
            print("   ", "  ".join(st.show_template(t) for t in range(min(args.show, len(st.templates)))))


if __name__ == "__main__":
    main()
