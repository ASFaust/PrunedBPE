"""The reference implementation (experiments/rules) against the claims of docs/actions.md."""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "rules"))
from rules import NB, Grammar  # noqa: E402


def corpus(seed):
    rng = random.Random(seed)
    names = ["x", "self", "arr", "i", "value", "n"]
    lines = []
    for _ in range(260):
        a, b = rng.choice(names), rng.choice(names)
        lines.append(rng.choice([f"f({a})", f"g[{a}]", f"({a}, {b})", f"if {a} == {b}:", f"    return {a}",
                                 f"{a} = [{b}]", f"print(({a}))", "aaaa" + a, f"h({a});"]))
    return "\n".join(lines).encode()


def heads(docs, z):
    n = 0
    for d in docs:
        for u in d["units"]:
            while isinstance(u, tuple):
                n += u[0] == z
                u = u[1]
            n += u == z
    return n


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_actions(seed):
    text = corpus(seed)
    g = Grammar(gaps=True, counters=True, recycle=True, freeze_weight=1.0, ext=True, fill=True, crep=True,
                nest=True, ffreeze=True)
    g.vocab = NB + 70
    g.stats = {"add": 0, "replace": 0, "crep": 0}
    docs = [g.parse_text(text)]
    kinds, cascades = set(), 0
    for step in range(160):
        # removal: the per-unit cost equals the simulated change in length, for every live rule,
        # including rules that sit in holes
        costs = g.removal_costs(docs)
        L = g.length(docs)
        for k, (cost, nested) in costs.items():
            sim = g.apply_remove(docs, k)
            assert g.length(sim) - L == cost
            assert cost >= 0
            cascades += nested and cost > 0
            saved = g.snapshot()
            g.remove_rule(k)                      # the text is unchanged without k
            out = []
            for u in sim[0]["units"]:
                g.expand(u, out)
            g.restore(saved)
            assert bytes(out) == text
        choice = g.choose(docs)
        if choice is None:
            break
        key = choice[1] if choice[0] == "add" else choice[1][1]
        kinds.add((choice[0], key[0]))
        if choice[0] == "add" and key[0] != "gap" and key[0] != "count":
            # rows 1, 3-6: the count is the exact gain
            docs2, z = g.apply(docs, choice)
            assert L - g.length(docs2) == choice[3][1]
        elif choice[0] == "crep":
            # a constituent replace: inlining the constituent neither creates nor destroys
            # occurrences of the new rule
            k = choice[1][0]
            z = g.new_rule(key)
            added = g.apply_add(docs, z)
            n = heads(added, z)
            docs2 = g.apply_remove(added, k)
            assert heads(docs2, z) == n
            g.remove_rule(k)
            g.ops += [("add", z, key), ("remove", k)]
            assert g.length(docs2) < L
        else:
            docs2, z = g.apply(docs, choice)
        docs = docs2
    toks = g.encode(text)
    assert g.decode(toks) == text
    assert len(toks) == g.length(docs)            # replaying the ops gives the training parse
    assert {k for _, k in kinds} >= {"merge", "gap", "fill"}
    assert any(a == "crep" for a, _ in kinds)
    assert cascades > 0                           # removals inside holes were exercised


def test_fill_body_is_one_unit():
    """Removing a fill leaves [G A] (one unit), so a template around it stays; removing a merge
    inside a hole unfolds the template around it."""
    g = Grammar(gaps=True, fill=True)
    A, B, x1, x2 = 40, 41, 120, 121               # "(", ")", "x", "y"
    G = g.new_rule(("gap", A, B))
    H = g.new_rule(("gap", 91, 93))               # "[ _ ]"
    m = g.new_rule(("merge", x1, x2))
    f = g.new_rule(("fill", G, x1))
    assert g.arity[f] == 0 and g.arity[G] == 1
    assert g.inline_unit((H, f), f) == [(H, (G, x1))]           # fill: still one unit
    assert g.inline_unit((H, m), m) == [91, x1, x2, 93]         # merge: H unfolds, +2 tokens
    assert g.inline_unit((H, (G, x1)), G) == [91, A, x1, B, 93]  # base gap in a hole: both unfold
    e = g.new_rule(("ext", G, 59, "R"))           # "( _ );"
    assert g.inline_unit((e, x1), e) == [(G, x1), 59]           # extension: [G x] C
    assert g.inline_unit((e, m), m) == [A, x1, x2, B, 59]       # cascade through the extension into G
    t = g.new_rule(("tfill", H, G))               # "[( _ )]"
    assert g.arity[t] == 1 and g.inline_unit((t, x1), t) == [(H, (G, x1))]
    out = []
    g.expand((t, m), out)
    assert bytes(out) == b"[(xy)]"
