"""Prototype: count tokens and long-hole templates on top of word-level BPE.

Level 1: the regular tokenizer with GPT-2 pretokenization (tokens never cross word boundaries).
Level 2 (this file): structure over the level-1 token sequence. Its units are level-1 tokens,
repetitions and filled templates. Token stream (prefix order, unambiguous):

    unit := base                      a level-1 token
          | R_n unit                  repeat: the unit n times            (2 <= n <= K)
          | G_t unit                  template t with a one-unit hole
          | G_t H_n unit^n            template t with an n-unit hole      (2 <= n <= K)

A template t is (P, S): sequences of level-1 tokens before and after the hole. R_2..R_K and
H_2..H_K are reserved from the start (2(K-1) vocab entries); every template is one entry.

Training (greedy; counts recomputed every step, this is a prototype):
  1. runs of identical level-1 tokens become repeats where that is shorter;
  2. repeat: take the most frequent of
       G(a, b)  : a x b      -> new template ((a), (b)) around the unit x
       L(c, t)  : c t(x)     -> new template (c + P_t, S_t)
       R(t, d)  : t(x) d     -> new template (P_t, S_t + d)
     each saves one token per occurrence. Templates are trained on one-unit holes only.
Encoding replays steps 1-2, then fills longer holes (2..K units, innermost first) wherever a
template's parts cover >= 3 tokens (G H_n replaces |P|+|S| tokens with 2), then compresses
runs of identical units with R_n.

Run (resource-capped):
    MEM=6G CPUS=4 bench/run_limited.sh python experiments/structure/structure.py --corpus code
"""
import argparse
import sys
import time

import numpy as np

from prunedbpe import Tokenizer


class Structure:
    def __init__(self, tok: Tokenizer, K: int = 8, hole_counts: bool = True):
        self.tok = tok
        self.hole_counts = hole_counts  # H_n tokens (separate hole-length counts)
        self.baked = {}                 # (t, n) -> index: template t with an n-unit hole as one token
        self.V1 = tok.vocab_size
        self.K = K
        self.templates = []   # t -> (P, S), tuples of level-1 ids
        self.ops = []         # ("G", a, b, t) / ("L", c, t_old, t) / ("R", t_old, d, t)
        self.info = []        # unit u >= V1: ("T", t, children) or ("R", unit, n)
        self.ids = {}
        self.cost = []        # tokens per unit (u >= V1)
        self.tmpl = []        # template of unit (u >= V1), -1 for repeats
        self._tmpl_arr = None

    # ---------------------------------------------------------------- units
    def unit(self, info):
        u = self.ids.get(info)
        if u is None:
            u = self.V1 + len(self.info)
            self.ids[info] = u
            self.info.append(info)
            if info[0] == "T":
                ch = info[2]
                extra = len(ch) > 1 and (info[1], len(ch)) not in self.baked
                self.cost.append(1 + extra + sum(self.ucost(c) for c in ch))
                self.tmpl.append(info[1])
            else:
                self.cost.append(1 + self.ucost(info[1]))
                self.tmpl.append(-1)
            self._tmpl_arr = None
        return u

    def ucost(self, u):
        return 1 if u < self.V1 else self.cost[u - self.V1]

    def tmpl_arr(self):
        if self._tmpl_arr is None or len(self._tmpl_arr) != self.V1 + len(self.tmpl):
            self._tmpl_arr = np.concatenate([np.full(self.V1, -1, np.int64), np.array(self.tmpl, np.int64)])
        return self._tmpl_arr

    def length(self, seq):
        c = np.concatenate([np.ones(self.V1, np.int64), np.array(self.cost, np.int64)])
        return int(c[seq].sum())

    @property
    def vocab_size(self):
        return self.V1 + (self.K - 1) * (1 + self.hole_counts) + len(self.templates) + len(self.baked)

    # ---------------------------------------------------------------- passes
    def repeats(self, seq):
        """Runs of identical units -> R_n where shorter (n <= K, longer runs in chunks)."""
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
                if m >= 2 and m * c > 1 + c:
                    out.append(self.unit(("R", u, m)))
                else:
                    out.extend([u] * m)
                rem -= m
            if len(out) == L:
                continue
            pieces += [seq[prev:s], np.array(out, np.int64)]
            prev = s + L
        if not pieces:
            return seq
        pieces.append(seq[prev:])
        return np.concatenate(pieces)

    def candidates(self, seq):
        """Best op of each kind: (count, key)."""
        V1, tm = self.V1, self.tmpl_arr()[seq]
        base = seq < V1
        best = []
        m = base[:-2] & base[2:]
        if m.any():
            bc = np.bincount(seq[:-2][m] * V1 + seq[2:][m])
            k = int(bc.argmax())
            best.append((int(bc[k]), ("G", k // V1, k % V1)))
        nt = len(self.templates)
        if nt:
            m = base[:-1] & (tm[1:] >= 0)
            if m.any():
                bc = np.bincount(seq[:-1][m] * nt + tm[1:][m])
                k = int(bc.argmax())
                best.append((int(bc[k]), ("L", k // nt, k % nt)))
            m = (tm[:-1] >= 0) & base[1:]
            if m.any():
                bc = np.bincount(tm[:-1][m] * V1 + seq[1:][m])
                k = int(bc.argmax())
                best.append((int(bc[k]), ("R", k // V1, k % V1)))
        return max(best) if best else (0, None)

    def apply(self, seq, op):
        kind, t = op[0], op[3]
        if kind == "G":
            a, b = op[1], op[2]
            while True:  # fixpoint: ((x)) nests from the inside out
                idx = np.flatnonzero((seq[:-2] == a) & (seq[2:] == b))
                if len(idx) == 0:
                    return seq
                sel, last = [], -3
                for i in idx.tolist():
                    if i >= last + 3:
                        sel.append(i)
                        last = i
                sel = np.array(sel)
                seq = seq.copy()
                seq[sel] = [self.unit(("T", t, (int(seq[i + 1]),))) for i in sel.tolist()]
                seq = np.delete(seq, np.concatenate([sel + 1, sel + 2]))
        tm = self.tmpl_arr()[seq]
        if kind == "L":
            idx = np.flatnonzero((seq[:-1] == op[1]) & (tm[1:] == op[2]))
            src, drop = idx + 1, idx + 1
        else:
            idx = np.flatnonzero((tm[:-1] == op[1]) & (seq[1:] == op[2]))
            src, drop = idx, idx + 1
        if len(idx) == 0:
            return seq
        seq = seq.copy()
        seq[idx] = [self.unit(("T", t, self.info[int(u) - self.V1][2])) for u in seq[src].tolist()]
        return np.delete(seq, drop)

    def allowed(self, t):
        """Hole lengths template t may take at encoding: 1, its baked lengths, and with H_n tokens
        any length if its parts cover >= 3 tokens (G H_n costs 2 tokens)."""
        P, S = self.templates[t]
        ok = np.zeros(self.K + 1, bool)
        ok[1] = True
        if self.hole_counts and len(P) + len(S) >= 3:
            ok[2:] = True
        for (tt, n) in self.baked:
            if tt == t:
                ok[n] = True
        return ok

    def matches(self, seq, t, ok):
        """Innermost occurrences P u1..uh S of template t with ok[h]; non-overlapping."""
        P, S = self.templates[t]
        n = len(seq)
        if n < len(P) + len(S) + 1:
            return []
        mP = np.ones(n, bool)
        for k, p in enumerate(P):
            mP[: n - k] &= seq[k:] == p
            mP[n - k:] = False
        mS = np.ones(n, bool)
        for k, s_ in enumerate(S):
            mS[: n - k] &= seq[k:] == s_
            mS[n - k:] = False
        Ppos, Spos = np.flatnonzero(mP), np.flatnonzero(mS)
        if len(Ppos) == 0 or len(Spos) == 0:
            return []
        nxt = np.searchsorted(Ppos, Ppos + 1)           # next prefix start after each one
        nextP = np.where(nxt < len(Ppos), Ppos[np.minimum(nxt, len(Ppos) - 1)], n + 1)
        js = np.searchsorted(Spos, Ppos + len(P) + 1)   # first suffix after a >= 1-unit hole
        sel = js < len(Spos)
        Ppos, nextP, j = Ppos[sel], nextP[sel], Spos[js[sel]]
        h = j - (Ppos + len(P))
        sel = (h <= self.K) & (nextP >= j)              # innermost: no prefix starts inside
        Ppos, j, h = Ppos[sel], j[sel], h[sel]
        sel = ok[h]
        out, last_end = [], -1
        for i, jj in zip(Ppos[sel].tolist(), j[sel].tolist()):
            if i >= last_end:
                out.append((i, jj))
                last_end = jj + len(S)
        return out

    def hole_lengths(self, seq, t):
        """Histogram of hole lengths over the innermost occurrences of t (any length 1..K)."""
        P = self.templates[t][0]
        ms = self.matches(seq, t, np.ones(self.K + 1, bool))
        return np.bincount([jj - i - len(P) for i, jj in ms], minlength=self.K + 1)

    def long_holes(self, seq):
        """Fill holes of allowed lengths wherever possible; innermost first."""
        order = sorted(range(len(self.templates)), key=lambda t: -(len(self.templates[t][0]) + len(self.templates[t][1])))
        for t in order:
            P, S = self.templates[t]
            ok = self.allowed(t)
            while True:
                ms = self.matches(seq, t, ok)
                if not ms:
                    break
                keep = np.ones(len(seq), bool)
                seq = seq.copy()
                for i, jj in ms:
                    ch = tuple(int(x) for x in seq[i + len(P): jj])
                    seq[i] = self.unit(("T", t, ch))
                    keep[i + 1: jj + len(S)] = False
                seq = seq[keep]
        return seq

    # ---------------------------------------------------------------- train / encode
    def train_baked(self, seq, n_baked, min_count=2):
        """Phase 2: give (template, hole length) pairs their own token, by estimated gain.
        Without the entry an n-unit hole costs |P|+|S| tokens (or 2 with H_n); with it, 1."""
        cands = []
        for t, (P, S) in enumerate(self.templates):
            hist = self.hole_lengths(seq, t)
            before = min(len(P) + len(S), 2 if self.hole_counts else len(P) + len(S))
            for n in range(2, self.K + 1):
                if hist[n] >= min_count and before > 1:
                    cands.append((int(hist[n]) * (before - 1), t, n))
        cands.sort(reverse=True)
        for gain, t, n in cands[:n_baked]:
            self.baked[(t, n)] = len(self.baked)
        return [(g, self.show_template(t), n) for g, t, n in cands[:n_baked]]

    def train(self, ids, n_templates, min_count=2, log=None, n_baked=0):
        seq = self.repeats(np.asarray(ids, np.int64))
        for step in range(n_templates):
            cnt, key = self.candidates(seq)
            if cnt < min_count:
                break
            t = len(self.templates)
            if key[0] == "G":
                self.templates.append(((key[1],), (key[2],)))
            elif key[0] == "L":
                P, S = self.templates[key[2]]
                self.templates.append(((key[1],) + P, S))
            else:
                P, S = self.templates[key[1]]
                self.templates.append((P, S + (key[2],)))
            op = key + (t,)
            self.ops.append(op)
            seq = self.apply(seq, op)
            if log and (step % 100 == 0 or step == n_templates - 1):
                log(f"  step {step}: {key[0]} x{cnt}  {self.show_template(t)}")
        self.baked_log = self.train_baked(seq, n_baked, min_count) if n_baked else []
        return seq

    def encode(self, ids, long_holes=True, stats=None):
        seq = self.repeats(np.asarray(ids, np.int64))
        if stats is not None:
            stats["level1"] = len(ids)
            stats["+repeats"] = self.length(seq)
        for op in self.ops:
            seq = self.apply(seq, op)
        if stats is not None:
            stats["+templates"] = self.length(seq)
        if long_holes:
            seq = self.long_holes(seq)
            if stats is not None:
                stats["+long holes"] = self.length(seq)
        seq = self.repeats(seq)
        if stats is not None:
            stats["+final repeats"] = self.length(seq)
        return seq

    # ---------------------------------------------------------------- token stream
    def tok_R(self, n): return self.V1 + n - 2
    def tok_H(self, n): return self.V1 + (self.K - 1) + n - 2
    def tok_G(self, t): return self.V1 + 2 * (self.K - 1) + t
    def tok_B(self, t, n): return self.V1 + 2 * (self.K - 1) + len(self.templates) + self.baked[(t, n)]

    def flatten(self, seq):
        out = []
        stack = list(reversed(seq.tolist()))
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
                t, n = info[1], len(info[2])
                if n > 1 and (t, n) in self.baked:
                    out.append(self.tok_B(t, n))
                else:
                    out.append(self.tok_G(t))
                    if n > 1:
                        assert self.hole_counts
                        out.append(self.tok_H(n))
                stack.extend(reversed(info[2]))
        return out

    def unflatten(self, toks):
        """Token stream -> level-1 ids (independent decoder, for checking)."""
        V1, K = self.V1, self.K
        pos = 0

        def unit():
            nonlocal pos
            x = toks[pos]
            pos += 1
            if x < V1:
                return [x]
            if x < V1 + K - 1:
                return unit() * (x - V1 + 2)
            assert x >= V1 + 2 * (K - 1), "H token outside a template"
            ti = x - V1 - 2 * (K - 1)
            if ti >= len(self.templates):  # baked: template with a fixed hole length
                t, n = next(k for k, v in self.baked.items() if v == ti - len(self.templates))
                P, S = self.templates[t]
                inner = []
                for _ in range(n):
                    inner += unit()
                return list(P) + inner + list(S)
            P, S = self.templates[ti]
            n = 1
            if pos < len(toks) and V1 + K - 1 <= toks[pos] < V1 + 2 * (K - 1):
                n = toks[pos] - (V1 + K - 1) + 2
                pos += 1
            inner = []
            for _ in range(n):
                inner += unit()
            return list(P) + inner + list(S)

        out = []
        sys.setrecursionlimit(100000)
        while pos < len(toks):
            out += unit()
        return out

    # ---------------------------------------------------------------- display
    def show_base(self, ids):
        return "".join(self.tok.show(i) for i in ids).replace(" ", "·").replace("\n", "↵").replace("\t", "⇥")

    def show_template(self, t):
        P, S = self.templates[t]
        return self.show_base(P) + "␣" + self.show_base(S)

    def show_unit(self, u):
        if u < self.V1:
            return self.show_base([u])
        info = self.info[u - self.V1]
        if info[0] == "R":
            return f"{info[2]}×[{self.show_unit(info[1])}]"
        P, S = self.templates[info[1]]
        inner = " ".join(self.show_unit(c) for c in info[2])
        return f"{self.show_base(P)}⟨{inner}⟩{self.show_base(S)}"


# -------------------------------------------------------------------- visualization
def pieces(st: Structure, text, long_holes=True):
    """(bytes, [viz.Piece]) for a text: every level-2 token with the byte spans it covers."""
    from prunedbpe.viz import Piece, _visible
    data = text.encode() if isinstance(text, str) else text
    seq = st.encode(st.tok.encode(data), long_holes=long_holes)
    blen = [len(v) for v in st.tok.vocab()]
    vocab = st.tok.vocab()
    out = []

    def new(tid, label, spans, region=False):
        p = Piece(len(out), tid, spans, label, region)
        out.append(p)
        return p

    def ulen(u):
        if u < st.V1:
            return blen[u]
        info = st.info[u - st.V1]
        if info[0] == "R":
            return info[2] * ulen(info[1])
        P, S = st.templates[info[1]]
        return sum(blen[x] for x in P + S) + sum(ulen(c) for c in info[2])

    def emit(u, o):
        """Append the pieces of unit u at byte offset o; returns the new pieces."""
        first = len(out)
        if u < st.V1:
            new(u, _visible(vocab[u]), [(o, o + blen[u])])
            return out[first:]
        info = st.info[u - st.V1]
        if info[0] == "R":
            x, n = info[1], info[2]
            L = ulen(x)
            new(st.tok_R(n), f"×{n}", [(o, o + n * L)], region=True)
            sub = emit(x, o)
            for p in sub:  # the unit is written once and stands for n copies
                p.spans = [(a + k * L, b + k * L) for k in range(n) for a, b in p.spans]
            return out[first:]
        t, ch = info[1], info[2]
        P, S = st.templates[t]
        lp, ls = sum(blen[x] for x in P), sum(blen[x] for x in S)
        g = new(st.tok_G(t), st.show_template(t), [(o, o + lp)])
        hole = sum(ulen(c) for c in ch)
        if len(ch) > 1:
            new(st.tok_H(len(ch)), f"␣×{len(ch)}", [(o + lp, o + lp + hole)], region=True)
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


# -------------------------------------------------------------------- experiment
def load(path, mb):
    with open(path, "rb") as f:
        return f.read(int(mb * 2**20)) if mb else f.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["code", "prose"], default="code")
    ap.add_argument("--mb", type=float, default=None, help="training bytes (default: 10 code / 10 prose)")
    ap.add_argument("--vocab", type=int, default=4096, help="total vocab (level 1 + level 2)")
    ap.add_argument("--configs", nargs="+", default=["400:0:1", "400:0:0", "300:100:0", "200:200:0", "300:100:1"],
                    help="T:B:H = templates : baked (template, hole length) tokens : H_n tokens on/off")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--examples", type=int, default=0)
    args = ap.parse_args()
    mb = args.mb or 10
    train = load(f"data/{args.corpus}_train.txt", mb)
    val = load(f"data/{args.corpus}_val.txt", None)
    print(f"{args.corpus}: train {len(train) / 2**20:.1f} MB, val {len(val) / 2**20:.2f} MB, total vocab {args.vocab}, "
          f"K={args.K}  (val bytes/token, higher = better)")

    t0 = time.perf_counter()
    base = Tokenizer.train(train, args.vocab, pretokenize="gpt2")
    print(f"{'BPE (gpt2 pretok) only':40s} val {len(val) / len(base.encode(val)):.3f}   [{time.perf_counter() - t0:.0f}s]")

    for cfg in args.configs:
        T, B, H = (int(x) for x in cfg.split(":"))
        t0 = time.perf_counter()
        V1 = args.vocab - (args.K - 1) * (1 + H) - T - B
        tok = Tokenizer.train(train, V1, pretokenize="gpt2")
        st = Structure(tok, args.K, hole_counts=bool(H))
        st.train(tok.encode(train), T, n_baked=B)
        assert st.vocab_size <= args.vocab, (st.vocab_size, args.vocab)
        stats = {}
        ids = tok.encode(val)
        seq = st.encode(ids, stats=stats)
        flat = st.flatten(seq)
        assert len(flat) == stats["+final repeats"]
        assert st.unflatten(flat) == ids, "decode mismatch"
        assert max(flat) < st.vocab_size + (0 if H else args.K - 1)  # unused H ids are not in the vocab
        name = f"V1 {V1} + {len(st.templates)} tmpl + {len(st.baked)} baked" + (" + H" if H else "")
        row = "  ".join(f"{k} {len(val) / v:.3f}" for k, v in stats.items() if k != "level1")
        print(f"{name:40s} level1 {len(val) / stats['level1']:.3f}  {row}   [{time.perf_counter() - t0:.0f}s]")
        if B and args.examples:
            print("   top baked:", "  ".join(f"{s_}×{n}" for _, s_, n in st.baked_log[: args.examples]))


if __name__ == "__main__":
    main()
