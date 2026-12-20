"""How good is Q̂ for rules with an argument? Counterfactual rollouts in the reference MDP.

Train as usual. Whenever the policy adds a gap or a counter (action a, as an add or inside a
replace), fork the state: in the fork that candidate is banned, so the policy takes its next
choice (alt) instead, and training continues to the end with the same policy. With L = final
training length in tokens:

    advantage  A = L(fork) - L(main)          > 0: taking a was right (true Q of alt - true Q of a)
    immediate  I = gain(a) - gain(alt)        exact, known at decision time
    future     F = I - A                      what a costs later, relative to alt

Q̂ claims F = freeze_weight * frozen(a) (alt is nearly always a merge, with no future term).
The table shows whether that holds. Controls: the same fork at some merge adds, where Q̂ claims
F = 0. There the ban lasts one step only (the fork takes alt, then the merge), so the control
measures just the noise of the method: greedy training is chaotic.
A_val is the same advantage measured on held-out text (tokens, > 0: a was right).

    python experiments/rules/freeze_check.py --corpus code --kb 64 --sample 1 --workers 6
"""
import argparse
import copy
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from rules import Grammar  # noqa: E402

VAL = None


def finish(g, docs, step):
    docs = g.train(docs, g.vocab, start=step)
    return g.length(docs), len(g.encode(VAL))


def rollout(args):
    """Fork: ban `key`, take the policy's next choice, train to the end."""
    sys.setrecursionlimit(100000)
    g, docs, key, step, temporary = args
    g.banned.add(key)
    before = g.length(docs)
    choice = g.choose(docs)
    if choice is None:
        return before, len(g.encode(VAL)), 0, "none", 0
    docs, z = g.apply(docs, choice)
    alt = f"{choice[0]}:{g.kind[z]}:{g.show_rule(z)}"
    imm = before - g.length(docs)
    if temporary:
        g.banned.discard(key)
    L, Lv = finish(g, docs, step + 1)
    return L, Lv, imm, alt, choice[3][2]


def main():
    global VAL
    sys.setrecursionlimit(100000)
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["code", "prose"], default="code")
    ap.add_argument("--kb", type=int, default=64)
    ap.add_argument("--val-kb", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--config", default="merge+rec+gap+count")
    ap.add_argument("--freeze", type=float, default=1.0)
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--controls", type=int, default=12, help="merge adds to fork as controls")
    ap.add_argument("--workers", type=int, default=4, help="parallel rollouts (cap the cores from outside too)")
    args = ap.parse_args()
    root = os.path.join(os.path.dirname(__file__), "..", "..", "data")
    rng = random.Random(args.sample)

    def read(name, kb):
        path = os.path.join(root, f"{args.corpus}_{name}.txt")
        with open(path, "rb") as f:
            if args.sample:
                f.seek(rng.randrange(max(1, os.path.getsize(path) - kb * 1024)))
            return f.read(kb * 1024)

    train, VAL = read("train", args.kb), read("val", args.val_kb)
    f = set(args.config.split("+"))
    g = Grammar(gaps="gap" in f, counters="count" in f, recycle="rec" in f, words=args.words,
                freeze_weight=0.0 if "nofreeze" in f else args.freeze,
                outer_weight=float("outer" in f), rcut="rcut" in f)
    g.vocab = args.vocab
    g.stats = {"add": 0, "replace": 0}
    docs = [g.parse_text(train)]
    print(f"# {args.corpus} {args.kb} KB vocab {args.vocab} {args.config} freeze {args.freeze}"
          f"{' words' if args.words else ''} sample {args.sample}", flush=True)
    t0 = time.perf_counter()
    control_every = max(1, (args.vocab - 256) // max(1, args.controls))
    merges_seen = 0
    pending = []
    with mp.Pool(args.workers) as pool:
        for step in range(4 * args.vocab):
            choice = g.choose(docs)
            if choice is None:
                break
            key = choice[1][1] if choice[0] == "replace" else choice[1]
            fork = key[0] != "merge"
            if not fork and choice[0] == "add":
                merges_seen += 1
                fork = merges_seen % control_every == 0
            job = pool.apply_async(rollout, ((copy.deepcopy(g), docs, key, step, key[0] == "merge"),)) if fork else None
            before = g.length(docs)
            docs, z = g.apply(docs, choice)
            if job:
                pending.append(dict(step=step, op=choice[0], kind=key[0], rule=g.show_rule(z),
                                    occ=choice[3][0], frozen=choice[3][2], outer=choice[3][3], imm=before - g.length(docs),
                                    live=g.live, job=job))
        L, Lv = g.length(docs), len(g.encode(VAL))
        print(f"# main: train {len(train) / L:.3f} val {len(VAL) / Lv:.3f} bytes/token (higher = better), "
              f"L {L}, {g.stats}, {len(pending)} forks  [{time.perf_counter() - t0:.0f}s]", flush=True)
        print("step\top\tkind\trule\tocc\tfrozen\touter\tI\tA\tF\tA_val\talt\talt_frozen")
        for p in pending:
            Lf, Lvf, imm_alt, alt, alt_frozen = p["job"].get()
            A, I = Lf - L, p["imm"] - imm_alt
            p.update(A=A, I=I, F=I - A, A_val=Lvf - Lv)
            print(f"{p['step']}\t{p['op']}\t{p['kind']}\t{p['rule']}\t{p['occ']}\t{p['frozen']}\t{p['outer']}\t{I}\t{A}\t"
                  f"{I - A}\t{p['A_val']}\t{alt}\t{alt_frozen}", flush=True)
    print(f"# kind: n, mean I, mean frozen (= Q̂'s F at weight 1), mean true F, mean A, share A>0, mean A_val"
          f"  [{time.perf_counter() - t0:.0f}s]")
    for kind in ("gap", "count", "merge"):
        rows = [p for p in pending if p["kind"] == kind]
        if rows:
            m = lambda k: sum(p[k] for p in rows) / len(rows)
            print(f"# {kind:6s} n {len(rows):3d}  I {m('I'):+7.1f}  frozen {m('frozen'):6.1f}  outer {m('outer'):6.1f}  F {m('F'):+7.1f}  "
                  f"A {m('A'):+7.1f}  A>0 {sum(p['A'] > 0 for p in rows) / len(rows):.2f}  A_val {m('A_val'):+7.1f}")


if __name__ == "__main__":
    main()
