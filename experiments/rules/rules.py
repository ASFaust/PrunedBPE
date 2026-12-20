"""Reference implementation of the MDP of docs/framework.md (slow, small data).

State: rule set + parse of the corpus. Actions: add a rule, or replace one (remove + add).
Cost: change in encoded length. Policy: least estimated cost, Q̂ = exact immediate cost (here
from a full recount, replaces simulated exactly) + estimated future cost (slot value, freeze
cost). Training ends when no action has negative estimated cost.

Rules (tokens) have an arity and a body of constants and parameter uses:
    byte                  arity 0
    merge   a b           arity 0
    gap     a x b         arity 1
    count_n x x .. x      arity 1   (n <= K)
    ext     [G x] C  or  C [G x]: the unit headed by an arity-1 rule G merged with its plain
            neighbour C ("( x )" + ";" -> "( x );"), arity 1, counted per (G, C, side) over all
            arguments. Without it a unit with an argument never merges with anything.
    fill    [G A], A plain: a rule and its argument become one plain token (arity 0), counted
            per (G, A) over head-argument pairs at every depth. Gives back what freezing A cost.
    tfill   [G [H x]]: a rule whose argument is headed by H; arity 1 (H's hole).
The full list with costs is docs/actions.md.

A parse is a list of units: an int (arity-0 token) or a tuple (head, arg) (arity-1 token).
The token stream is the parse in prefix order; c(unit) = 1 + c(arg) tokens. A rule's body is a
tuple of patterns: a pattern is a unit whose innermost argument may be PARAM, so an extension
is ((G, PARAM), C) and removing it leaves [G x] C, not G's constants.

Every step recounts the whole parse and takes one action: add a rule, or replace one (remove
= inline it everywhere, then add). Replaces are simulated exactly: the candidate table is
recounted on the parse after the removal, so released occurrences are counted exactly.

Score = exact token gain - freeze_weight * frozen mergeable pairs (arity-1 adds only).
The freeze cost is part of the cost of every rule with an argument (docs/framework.md), so it is
on whenever gaps or counters are; "nofreeze" in a config is an explicit ablation only.
Growth phase (free slots): add the best candidate (g1), or replace k by c if
    gain(c after removing k) - cost(k) + g2' > g1      (g2' = best other add after the removal);
full phase: replace if that net gain >= min_gain.

    python experiments/rules/rules.py --corpus code --kb 64 --vocab 512
"""
import argparse
import os
import random
import sys
import time
from collections import defaultdict

PARAM = -1
NB = 256


class Grammar:
    def __init__(self, K=8, gaps=True, counters=True, recycle=True, words=False,
                 min_count=2, min_gain=1, freeze_weight=0.0, replace_tries=2, outer_weight=0.0, rcut=False,
                 min_docs=1, ext=False, fill=False, crep=False, nest=False, ffreeze=False, space=False):
        self.K, self.gaps, self.counters, self.recycle, self.words = K, gaps, counters, recycle, words
        self.min_count, self.min_gain, self.freeze_weight, self.tries = min_count, min_gain, freeze_weight, replace_tries
        self.body = {}            # rule -> tuple of constants / PARAM
        self.kind = {}            # rule -> "merge" | "gap" | "count"
        self.arity = {b: 0 for b in range(NB)}
        self.clen = {b: 1 for b in range(NB)}   # bytes of the constants
        self.uses = {b: 0 for b in range(NB)}   # parameter uses in the body
        self.next_id = NB
        self.ops = []             # ("add", rule, kind, body) / ("remove", rule)
        # Freeze-cost variants (see scan / _cut): count the unit's outer pairs too; in the
        # mergeable threshold, account for merges that arrive through replaces.
        self.outer_weight, self.rcut, self.min_rem = outer_weight, rcut, None
        # Generalization: a candidate must occur in at least min_docs documents (chunks).
        self.min_docs = min_docs
        self.extend = ext         # extension merges are candidates
        self.key = {}             # rule -> the candidate key it was made from
        self.fill = fill          # fills (rule + its argument) are candidates
        self.crep = crep          # replaces that remove a constituent of the added rule
        self.nest = nest          # tokens inside holes can be removed (the template around them unfolds)
        self.ffreeze = ffreeze    # freeze cost only for arguments too rare to be filled later
        self.space = space        # space rule: no side of a rule ends in a space after a word byte
        self._space_ok = {}
        self.banned = set()       # candidate keys the policy may not add (counterfactual rollouts)
        self.banned_actions = set()  # ("replace" | "crep", removed rule, key) the policy may not take

    # ------------------------------------------------------------------ units
    def c(self, u):
        n = 0
        while isinstance(u, tuple):
            n += 1
            u = u[1]
        return n + 1

    def ulen(self, u):
        if isinstance(u, tuple):
            return self.clen[u[0]] + self.uses[u[0]] * self.ulen(u[1])
        return self.clen[u]

    @staticmethod
    def subst(p, arg):
        """Pattern p with PARAM replaced by the unit arg."""
        if p == PARAM:
            return arg
        if isinstance(p, tuple):
            return (p[0], Grammar.subst(p[1], arg))
        return p

    def pat_stats(self, p):
        """(bytes of the constants, uses of PARAM) of pattern p."""
        if p == PARAM:
            return 0, 1
        if isinstance(p, tuple):
            cb, cu = self.pat_stats(p[1])
            return self.clen[p[0]] + self.uses[p[0]] * cb, self.uses[p[0]] * cu
        return self.clen[p], 0

    def expand(self, u, out):
        """Append the bytes of unit u (None for PARAM, when u is a pattern)."""
        if u == PARAM:
            out.append(None)
        elif isinstance(u, tuple):
            for p in self.body[u[0]]:
                self.expand(self.subst(p, u[1]), out)
        elif u < NB:
            out.append(u)
        else:
            for p in self.body[u]:
                self.expand(p, out)

    @property
    def live(self):
        return NB + len(self.body)

    # ------------------------------------------------------------------ corpus
    def parse_text(self, data: bytes):
        """Initial parse: bytes; with words, the byte offsets that merges must not cross."""
        bounds = None
        if self.words:
            from prunedbpe import _core
            bounds, o = set(), 0
            for p in _core.gpt2_split(data):
                o += len(p)
                bounds.add(o)
        return {"units": list(data), "bounds": bounds}

    def length(self, docs):
        return sum(self.c(u) for d in docs for u in d["units"])

    # ------------------------------------------------------------------ counting
    def scan(self, docs):
        """Candidate table over the top-level units: key -> [occurrences, gain, frozen, outer].

        frozen = mergeable pairs between the argument and the rule's constants (they can never
        merge once the argument sits in the hole); outer = mergeable pairs between the new unit's
        ends and its neighbours (a unit with an argument never merges with anything: no
        extension rules yet). "Mergeable" = the pair's count is at least _cut().
        """
        K = self.K
        pc = defaultdict(int)       # non-overlapping pair counts (for merges and freeze estimates)
        last = {}
        gapmid = defaultdict(list)  # gap key -> (middle, left neighbour, right neighbour) per counted occurrence
        runs = defaultdict(list)    # n -> [(x, applications, left neighbour, right neighbour or None)]
        md = self.min_docs > 1
        dfs = defaultdict(set)      # key -> documents it occurs in (only tracked if min_docs > 1)
        for di, d in enumerate(docs):
            us, bounds = d["units"], d["bounds"]
            o = 0
            offs = []
            for u in us:
                offs.append(o)
                o += self.ulen(u)
            n = len(us)
            for i in range(n - 1):
                a, b = us[i], us[i + 1]
                if self.extend and isinstance(a, tuple) != isinstance(b, tuple):
                    k = ("ext", a[0], b, "R") if isinstance(a, tuple) else ("ext", b[0], a, "L")
                    if last.get(k, (-1, -1)) != (di, i):
                        pc[k] += 1
                        last[k] = (di, i + 1)
                        if md:
                            dfs[k].add(di)
                if isinstance(a, int) and isinstance(b, int) and not (bounds and offs[i + 1] in bounds):
                    k = ("merge", a, b)
                    if last.get(k, (-1, -1)) != (di, i):  # a a a: non-overlapping
                        pc[k] += 1
                        last[k] = (di, i + 1)
                        if md:
                            dfs[k].add(di)
                if self.gaps and i + 2 < n:
                    a, b = us[i], us[i + 2]
                    if isinstance(a, int) and isinstance(b, int):
                        k = ("gap", a, b)
                        ld, li = last.get(k, (-1, -1))
                        if ld != di or i > li:
                            gapmid[k].append((us[i + 1], us[i - 1] if i else None, us[i + 3] if i + 3 < n else None))
                            last[k] = (di, i + 2)
                            if md:
                                dfs[k].add(di)
            if self.fill:
                for ui, u in enumerate(us):
                    depth, lastd = 0, {}
                    while isinstance(u, tuple):
                        h, a = u
                        k = ("tfill", h, a[0]) if isinstance(a, tuple) else ("fill", h, a)
                        if lastd.get(k) != depth - 1:  # G G G x: non-overlapping, outermost first
                            pc[k] += 1
                            lastd[k] = depth
                            if md:
                                dfs[k].add(di)
                        u, depth = a, depth + 1
            if self.counters:
                i = 0
                while i < n:
                    j = i
                    while j < n and us[j] == us[i]:
                        j += 1
                    L = j - i
                    for m in range(2, min(L, K) + 1):
                        # leftover units of the run stay at its right end
                        runs[m].append((us[i], L // m, us[i - 1] if i else None,
                                        us[j] if j < n and L % m == 0 else None))
                        if md:
                            dfs[("count", m)].add(di)
                    i = j
        table = {}
        for k, cnt in pc.items():
            table[k] = [cnt, cnt, 0, 0, len(dfs[k])]
        cut = self._cut(pc)
        mergeable = lambda a, b: isinstance(a, int) and isinstance(b, int) and pc.get(("merge", a, b), 0) >= cut
        def unfilled(xs):
            """Arguments that stay frozen: with ffreeze, those too rare to get a fill later."""
            if not self.ffreeze:
                return lambda x: True
            mult = defaultdict(int)
            for x in xs:
                mult[x] += 1
            return lambda x: mult[x] < cut

        for k, mids in gapmid.items():
            rare = unfilled([x for x, _, _ in mids])
            frozen = sum(mergeable(k[1], x) + mergeable(x, k[2]) for x, _, _ in mids if rare(x)) if self.freeze_weight else 0
            outer = sum(mergeable(p, k[1]) + mergeable(k[2], q) for _, p, q in mids) if self.freeze_weight else 0
            table[k] = [len(mids), len(mids), frozen, outer, len(dfs[k])]
        for m, rs in runs.items():
            occ = sum(r[1] for r in rs)
            gain = sum(a * ((m - 1) * self.c(x) - 1) for x, a, _, _ in rs)
            rare = unfilled([x for x, a, _, _ in rs for _ in range(a)])
            frozen = sum(a * (m - 1) for x, a, _, _ in rs if mergeable(x, x) and rare(x)) if self.freeze_weight else 0
            outer = sum(mergeable(p, x) + mergeable(x, q) for x, _, p, q in rs) if self.freeze_weight else 0
            if gain > 0:
                table[("count", m)] = [occ, gain, frozen, outer, len(dfs[("count", m)])]
        return table

    def _cut(self, pc):
        """Count of the last merge still expected: the R-th largest pair count, R = free slots.

        With rcut: merges also arrive through replaces, which pay for a pair as soon as its count
        exceeds the cheapest removal cost. Without it the threshold in the full phase (R = 1) is
        the largest count, so nothing counts as mergeable and the freeze cost vanishes.
        """
        R = max(1, self.vocab - self.live)
        cs = sorted((c for k, c in pc.items() if k[0] == "merge"), reverse=True)
        cut = cs[R - 1] if len(cs) >= R else self.min_count
        if self.rcut and self.recycle and self.min_rem is not None:
            cut = min(cut, self.min_rem + self.min_gain)
        return max(self.min_count, cut)

    def score(self, row):
        occ, gain, frozen, outer, df = row
        if self.min_docs > 1 and df < self.min_docs:
            return float("-inf")
        cost = self.freeze_weight * (frozen + self.outer_weight * outer)
        return gain - cost if occ >= self.min_count else float("-inf")

    def live_keys(self):
        return set(self.key.values())

    def key_body(self, key):
        kind = key[0]
        if kind == "merge":
            return (key[1], key[2])
        if kind == "gap":
            return (key[1], PARAM, key[2])
        if kind == "count":
            return (PARAM,) * key[1]
        if kind == "ext":
            G, C, side = key[1:]
            return ((G, PARAM), C) if side == "R" else (C, (G, PARAM))
        if kind == "fill":
            return ((key[1], key[2]),)
        return ((key[1], (key[2], PARAM)),)   # tfill

    def space_ok(self, key):
        """Space rule ("word" form): no side of the rule ends in a space that follows a word byte."""
        ok = self._space_ok.get(key)
        if ok is None:
            out = []
            for p in self.key_body(key):
                self.expand(p, out)
            ok, seg = True, []
            for b in out + [None]:
                if b is not None:
                    seg.append(b)
                    continue
                t = bytes(seg).rstrip(b" ")
                if seg and seg[-1] == 32 and t and (t[-1:].isalnum() or t[-1] == 95 or t[-1] >= 128):
                    ok = False
                seg = []
            self._space_ok[key] = ok
        return ok

    def best(self, table, n=2):
        exclude = self.live_keys() | self.banned  # a live rule's pattern is not a new candidate
        rows = sorted(((self.score(r), k) for k, r in table.items() if k not in exclude), reverse=True)
        if self.space:
            kept = []
            for r in rows:
                if r[0] == float("-inf") or len(kept) == n:
                    break
                if self.space_ok(r[1]):
                    kept.append(r)
            rows = kept
        rows = rows[:n]
        rows += [(float("-inf"), None)] * (n - len(rows))
        return rows

    # ------------------------------------------------------------------ applying
    def new_rule(self, key, z=None):
        if z is None:
            z = self.next_id
            self.next_id += 1
        body = self.key_body(key)
        stats = [self.pat_stats(p) for p in body]
        self.body[z], self.kind[z], self.key[z] = body, key[0], key
        self.clen[z] = sum(c for c, _ in stats)
        self.uses[z] = sum(u for _, u in stats)
        self.arity[z] = 1 if self.uses[z] else 0
        return z

    def apply_add(self, docs, z):
        kind, key = self.kind[z], self.key[z]
        out = []
        for d in docs:
            us = d["units"]
            if kind == "merge":
                a, b = key[1:]
                o, res, i = 0, [], 0
                while i < len(us):
                    if (i + 1 < len(us) and us[i] == a and us[i + 1] == b
                            and not (d["bounds"] and o + self.clen[a] in d["bounds"])):
                        res.append(z)
                        o += self.clen[a] + self.clen[b]
                        i += 2
                    else:
                        o += self.ulen(us[i])
                        res.append(us[i])
                        i += 1
                us = res
            elif kind == "ext":
                G, C, side = key[1:]
                res, i = [], 0
                while i < len(us):
                    u, v = us[i], us[i + 1] if i + 1 < len(us) else None
                    if side == "R" and isinstance(u, tuple) and u[0] == G and v == C:
                        res.append((z, u[1]))
                        i += 2
                    elif side == "L" and u == C and isinstance(v, tuple) and v[0] == G:
                        res.append((z, v[1]))
                        i += 2
                    else:
                        res.append(u)
                        i += 1
                us = res
            elif kind in ("fill", "tfill"):
                G, A = key[1:]

                def rec(u):
                    if not isinstance(u, tuple):
                        return u
                    h, a = u
                    if h == G:
                        if kind == "fill" and a == A:
                            return z
                        if kind == "tfill" and isinstance(a, tuple) and a[0] == A:
                            return (z, rec(a[1]))
                    return (h, rec(a))

                us = [rec(u) for u in us]
            elif kind == "gap":
                a, b = key[1:]
                changed = True
                while changed:  # fixpoint: ((x)) collapses from the inside out
                    changed, res, i = False, [], 0
                    while i < len(us):
                        if i + 2 < len(us) and us[i] == a and us[i + 2] == b:
                            res.append((z, us[i + 1]))
                            i += 3
                            changed = True
                        else:
                            res.append(us[i])
                            i += 1
                    us = res
            else:
                m = key[1]
                changed = True
                while changed:  # runs of the new units can be counted again
                    changed, res, i = False, [], 0
                    while i < len(us):
                        j = i
                        while j < len(us) and us[j] == us[i]:
                            j += 1
                        L = j - i
                        res += [(z, us[i])] * (L // m) + [us[i]] * (L % m)
                        changed |= L >= m
                        i = j
                    us = res
            out.append({"units": us, "bounds": d["bounds"]})
        return out

    def removal_costs(self, docs):
        """rule -> (exact cost of removing it, does it occur inside a hole?)."""
        cost, nested, memo = defaultdict(int), set(), {}
        for d in docs:
            for u in d["units"]:
                if not isinstance(u, tuple):
                    if u >= NB:
                        cost[u] += sum(self.c(p) for p in self.body[u]) - 1
                    continue
                ds = memo.get(u)
                if ds is None:
                    ks, x, depth = {}, u, 0
                    while isinstance(x, tuple):
                        ks.setdefault(x[0], depth > 0)
                        x, depth = x[1], depth + 1
                    if x >= NB:
                        ks[x] = True
                    cu = self.c(u)
                    ds = memo[u] = [(k, sum(self.c(y) for y in self.inline_unit(u, k)) - cu, inside)
                                    for k, inside in ks.items()]
                for k, dc, inside in ds:
                    cost[k] += dc
                    if inside:
                        nested.add(k)
        return {k: (cost[k], k in nested) for k in self.body}

    def _contains(self, u, k):
        while True:
            if u == k:
                return True
            if not isinstance(u, tuple):
                return False
            if u[0] == k:
                return True
            u = u[1]

    def place(self, p, units):
        """Pattern p with PARAM replaced by a list of units. A hole takes exactly one unit: a
        rule whose hole would get several is unfolded into its body, and so on outwards."""
        if p == PARAM:
            return units
        if not isinstance(p, tuple):
            return [p]
        sub = self.place(p[1], units)
        if len(sub) == 1:
            return [(p[0], sub[0])]
        out = []
        for q in self.body[p[0]]:
            out += self.place(q, sub)
        return out

    def inline_unit(self, u, k):
        """Units that replace u (a unit or a pattern) when rule k is removed."""
        if not self._contains(u, k):
            return [u]
        if u == k:
            return list(self.body[k])
        inner = self.inline_unit(u[1], k)
        if u[0] != k:
            out = self.place((u[0], PARAM), inner)
        else:
            out = []
            for p in self.body[k]:
                out += self.place(p, inner)
        # a rule unfolded on the way may have k among its own constants
        return [y for x in out for y in (self.inline_unit(x, k) if self._contains(x, k) else [x])]

    def apply_remove(self, docs, k):
        out = []
        for d in docs:
            res = []
            for u in d["units"]:
                res += self.inline_unit(u, k)
            out.append({"units": res, "bounds": d["bounds"]})
        return out

    def remove_rule(self, k):
        for r, b in self.body.items():
            if r != k and any(self._contains(p, k) for p in b):
                self.body[r] = tuple(x for p in b for x in self.inline_unit(p, k))
        self.body.pop(k)
        self.kind.pop(k)
        self.key.pop(k)
        # clen, uses and arity of the other rules are unchanged (same bytes, same hole)

    # ------------------------------------------------------------------ training
    def choose(self, docs):
        """The least-estimated-cost action in this state, or None.

        ("add", key, score, row) or ("replace", (k, key), value, row); row = the candidate
        table entry [occurrences, gain, frozen pairs] of the added rule.
        """
        vocab = self.vocab
        rem = []
        if self.recycle:
            rem = sorted((cost, k) for k, (cost, nested) in self.removal_costs(docs).items()
                         if self.nest or not nested)
        self.min_rem = rem[0][0] if rem else None
        table = self.scan(docs)
        (s1, k1), (s2, _) = self.best(table, 2)
        free = vocab - self.live
        choice = ("add", k1, s1, table[k1]) if free > 0 and s1 > 0 else None
        if self.recycle and self.body:
            for cost, k in rem[: self.tries]:
                sim = self.apply_remove(docs, k)
                saved = self.snapshot()
                self.remove_rule(k)
                simtable = self.scan(sim)
                (t1, c1), (t2, _) = self.best(simtable, 2)
                self.restore(saved)
                if c1 is None:
                    continue
                net = t1 - cost
                value = net + max(t2, 0) if free > 0 else net
                need = s1 if free > 0 else self.min_gain - 1
                if (net >= self.min_gain and value > need and ("replace", k, c1) not in self.banned_actions
                        and (choice is None or choice[0] == "add" or value > choice[2])):
                    choice = ("replace", (k, c1), value, simtable[c1])
        if self.recycle and self.crep:
            # Add r and remove one of its constituents, inlining what is left of it.
            costs = dict((k, c) for c, k in rem)
            before = self.length(docs)
            top = [(s, key) for s, key in self.best(table, self.tries + 1) if key is not None and s > 0]
            for s, key in top[: self.tries]:
                cands = [k for k in dict.fromkeys(key[1:3]) if not isinstance(k, str) and k >= NB
                         and key[0] != "count" and k in costs]
                if not cands:
                    continue
                other = max([t for t, kk in top if kk != key] + [0])
                saved, nid = self.snapshot(), self.next_id
                z = self.new_rule(key)
                added = self.apply_add(docs, z)
                freeze = table[key][1] - s               # the add's estimated future cost
                for k in cands:
                    inner = self.snapshot()
                    sim = self.apply_remove(added, k)
                    net = before - self.length(sim) - freeze
                    self.restore(inner)
                    value = net + other if free > 0 else net
                    need = s1 if free > 0 else self.min_gain - 1
                    if (net >= self.min_gain and value > need and ("crep", k, key) not in self.banned_actions
                            and (choice is None or choice[0] == "add" or value > choice[2])):
                        choice = ("crep", (k, key), value, table[key])
                self.restore(saved)
                self.next_id = nid
        return choice

    def apply(self, docs, choice):
        """Take the action; returns (docs, id of the added rule)."""
        k, key = choice[1] if choice[0] != "add" else (None, choice[1])
        if choice[0] == "replace":       # remove k, then add
            docs = self.apply_remove(docs, k)
            self.remove_rule(k)
            self.ops.append(("remove", k))
        z = self.new_rule(key)
        docs = self.apply_add(docs, z)
        self.ops.append(("add", z, key))
        if choice[0] == "crep":          # add, then remove what is left of the constituent k
            docs = self.apply_remove(docs, k)
            self.remove_rule(k)
            self.ops.append(("remove", k))
        self.stats[choice[0]] += 1
        return docs, z

    def train(self, docs, vocab, max_ops=None, log=None, start=0):
        self.vocab = vocab
        max_ops = max_ops or 4 * vocab
        if start == 0:
            self.stats = {"add": 0, "replace": 0, "crep": 0}
        for step in range(start, max_ops):
            choice = self.choose(docs)
            if choice is None:
                break
            before = self.length(docs)
            docs, z = self.apply(docs, choice)
            if log and step % 50 == 0:
                log(f"  step {step}: {choice[0]} {self.show_rule(z)}  live {self.live}  "
                    f"length {before} -> {self.length(docs)}")
        return docs

    def snapshot(self):
        return (dict(self.body), dict(self.kind), dict(self.key))

    def restore(self, s):
        self.body, self.kind, self.key = dict(s[0]), dict(s[1]), dict(s[2])

    # ------------------------------------------------------------------ encoding
    def encode(self, data):
        """Replay the op log on new text (bytes, or a list of documents, encoded independently
        and concatenated); returns the token stream (prefix order)."""
        g = Grammar(self.K, words=self.words)
        docs = [g.parse_text(d) for d in ([data] if isinstance(data, bytes) else data)]
        for op in self.ops:
            if op[0] == "add":
                docs = g.apply_add(docs, g.new_rule(op[2], op[1]))
            else:
                docs = g.apply_remove(docs, op[1])
                g.remove_rule(op[1])
        out = []
        for u in (u for d in docs for u in d["units"]):
            while isinstance(u, tuple):
                out.append(u[0])
                u = u[1]
            out.append(u)
        return out

    def decode(self, toks):
        out, pos = [], 0

        def unit():
            nonlocal pos
            t = toks[pos]
            pos += 1
            if t >= NB and self.arity[t] == 1:
                arg = unit()
                return (t, arg)
            return t

        while pos < len(toks):
            self.expand(unit(), out)
        return bytes(out)

    # ------------------------------------------------------------------ display
    def show_rule(self, r):
        def tb(t):
            b = []
            self.expand(t, b)
            return bytes(b).decode("utf-8", "backslashreplace").replace(" ", "·").replace("\n", "↵")
        if r < NB:
            return tb(r)
        def pat(p):
            if p == PARAM:
                return "␣"
            if not isinstance(p, tuple):
                return tb(p)
            return "".join(pat(self.subst(q, p[1])) if q != PARAM else pat(p[1]) for q in self.body[p[0]])
        if self.kind[r] == "count":
            return f"×{len(self.body[r])}"
        return "".join(pat(p) for p in self.body[r])


def load(corpus, name, kb, rng, sample, chunks=1):
    """A sample of data/{corpus}_{name}.txt as a list of documents.

    chunks = 1: one contiguous slice of kb KB (sample 0: the start of the file, else a random
    offset). chunks > 1: that many slices of kb/chunks KB at random offsets across the file, so
    the sample covers many files instead of a handful.
    """
    path = os.path.join(os.path.dirname(__file__), "..", "..", "data", f"{corpus}_{name}.txt")
    size, n = os.path.getsize(path), kb * 1024 // chunks
    out = []
    with open(path, "rb") as f:
        if chunks == 1:
            if sample:
                f.seek(rng.randrange(max(1, size - n)))
            return [f.read(n)]
        for o in sorted(rng.sample(range(0, max(1, size - n), n), chunks)):  # disjoint slices
            f.seek(o)
            out.append(f.read(n))
    return out


def main():
    sys.setrecursionlimit(100000)
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["code", "prose", "pycode"], default="code")
    ap.add_argument("--kb", type=int, default=64)
    ap.add_argument("--val-kb", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--configs", nargs="+",
                    default=["merge", "merge+rec", "merge+rec+gap", "merge+rec+count", "merge+rec+gap+count"],
                    help="'+'-joined: merge, rec, gap, count; nofreeze = ablation without the freeze cost; "
                         "outer = freeze cost counts the unit's outer pairs; rcut = mergeable threshold "
                         "accounts for replaces; dfM = a candidate must occur in >= M chunks; "
                         "ext = extension merges (unit with an argument + neighbour); fill = a rule "
                         "and its argument become one rule; crep = replaces that remove a constituent "
                         "of the added rule; nest = tokens inside holes are removable; ffreeze = freeze "
                         "cost only for arguments too rare to be filled; space = space rule; "
                         "full = ext fill crep nest ffreeze")
    ap.add_argument("--freeze", type=float, default=1.0, help="freeze cost weight (1 = one token per lost merge)")
    ap.add_argument("--words", action="store_true", help="merges never cross GPT-2 word boundaries")
    ap.add_argument("--sample", type=int, default=0,
                    help="which sample: 0 = the start of the files, s > 0 = at random offsets (seed s)")
    ap.add_argument("--chunks", type=int, default=1,
                    help="draw the sample as this many slices across the corpus (each its own document)")
    ap.add_argument("--show", type=int, default=24)
    args = ap.parse_args()
    rng = random.Random(args.sample)
    train = load(args.corpus, "train", args.kb, rng, args.sample, args.chunks)
    val = load(args.corpus, "val", args.val_kb, rng, args.sample, args.chunks)
    nt, nv = sum(map(len, train)), sum(map(len, val))
    print(f"{args.corpus}: train {args.kb} KB, val {args.val_kb} KB, vocab {args.vocab}"
          f"{', word boundaries' if args.words else ''}, sample {args.sample}"
          f"{f', {args.chunks} chunks' if args.chunks > 1 else ''}"
          f"  (val bytes/token, higher = better)")
    for cfg in args.configs:
        f = set(cfg.split("+"))
        t0 = time.perf_counter()
        g = make_grammar(f, args.words, args.freeze)
        docs = g.train([g.parse_text(d) for d in train], args.vocab)
        toks = g.encode(val)
        assert g.decode(toks) == b"".join(val), "roundtrip"
        assert g.length(docs) == len(g.encode(train)), "replay differs from the training parse"
        kinds = defaultdict(int)
        for r in g.body:
            kinds[g.kind[r]] += 1
        print(f"{cfg:30s} val {nv / len(toks):.3f}  train {nt / g.length(docs):.3f}  "
              f"live {dict(kinds)}  adds {g.stats['add']} replaces {g.stats['replace']} "
              f"constituent replaces {g.stats['crep']}  "
              f"[{time.perf_counter() - t0:.0f}s]")
        if args.show and cfg == args.configs[-1]:
            print("   ", "  ".join(g.show_rule(r) for r in sorted(g.body) if g.kind[r] != "merge")[:600])


def make_grammar(f, words, freeze):
    """Grammar from the set of '+'-joined config flags."""
    df = [int(x[2:]) for x in f if x.startswith("df") and x[2:].isdigit()]
    full = "full" in f
    return Grammar(gaps="gap" in f, counters="count" in f, recycle="rec" in f, words=words,
                   freeze_weight=0.0 if "nofreeze" in f else freeze,
                   outer_weight=float("outer" in f), rcut="rcut" in f, min_docs=df[0] if df else 1,
                   ext=full or "ext" in f, fill=full or "fill" in f, crep=full or "crep" in f,
                   nest=full or "nest" in f, ffreeze=full or "ffreeze" in f, space="space" in f)


if __name__ == "__main__":
    main()
