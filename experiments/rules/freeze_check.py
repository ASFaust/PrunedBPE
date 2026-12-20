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
from rules import load, make_grammar  # noqa: E402

VAL = None


def finish(g, docs, step):
    docs = g.train(docs, g.vocab, start=step)
    return g.length(docs), len(g.encode(VAL))


def rollout(args):
    """Fork: ban `key`, take the policy's next choice, train to the end."""
    sys.setrecursionlimit(100000)
    g, docs, key, step, temporary = args
    action = key if key[0] in ("replace", "crep") else None   # ban one replace, not its added rule
    if action:
        g.banned_actions.add(action)
    else:
        g.banned.add(key)
    before = g.length(docs)
    choice = g.choose(docs)
    if choice is None:
        return before, len(g.encode(VAL)), 0, "none", 0, 0
    docs, z = g.apply(docs, choice)
    alt = f"{choice[0]}:{g.kind[z]}:{g.show_rule(z)}"
    imm = before - g.length(docs)
    if temporary:
        g.banned.discard(key)
    L, Lv = finish(g, docs, step + 1)
    return L, Lv, imm, alt, choice[3][2], choice[2]


def main():
    global VAL
    sys.setrecursionlimit(100000)
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["code", "prose", "pycode"], default="code")
    ap.add_argument("--kb", type=int, default=64)
    ap.add_argument("--val-kb", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--config", default="merge+rec+gap+count")
    ap.add_argument("--freeze", type=float, default=1.0)
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--controls", type=int, default=12, help="merge adds to fork as controls")
    ap.add_argument("--all", action="store_true",
                    help="calibrate every action type: fork at every add of a rule that is not a merge, and "
                         "at every --every-th replace (there the replace itself is banned, so the fork "
                         "shows whether replacing beat the best other action)")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4, help="parallel rollouts (cap the cores from outside too)")
    args = ap.parse_args()
    rng = random.Random(args.sample)
    train = load(args.corpus, "train", args.kb, rng, args.sample, args.chunks)
    VAL = load(args.corpus, "val", args.val_kb, rng, args.sample, args.chunks)
    nt, nv = sum(map(len, train)), sum(map(len, VAL))
    g = make_grammar(set(args.config.split("+")), args.words, args.freeze)
    g.vocab = args.vocab
    g.stats = {"add": 0, "replace": 0, "crep": 0}
    docs = [g.parse_text(d) for d in train]
    print(f"# {args.corpus} {args.kb} KB vocab {args.vocab} {args.config} freeze {args.freeze}"
          f"{' words' if args.words else ''} sample {args.sample} chunks {args.chunks}", flush=True)
    t0 = time.perf_counter()
    control_every = max(1, (args.vocab - 256) // max(1, args.controls))
    merges_seen = replaces_seen = 0
    pending = []
    with mp.Pool(args.workers) as pool:
        for step in range(4 * args.vocab):
            choice = g.choose(docs)
            if choice is None:
                break
            key = choice[1][1] if choice[0] != "add" else choice[1]
            fork = key[0] in ("gap", "count") or (args.all and key[0] != "merge" and choice[0] == "add")
            ban, temporary = key, False
            if key[0] == "merge" and choice[0] == "add":
                merges_seen += 1
                fork = merges_seen % control_every == 0
                temporary = True
            elif args.all and choice[0] != "add":
                replaces_seen += 1
                fork = replaces_seen % args.every == 0
                ban = (choice[0], choice[1][0], key)
            job = pool.apply_async(rollout, ((copy.deepcopy(g), docs, ban, step, temporary),)) if fork else None
            before = g.length(docs)
            docs, z = g.apply(docs, choice)
            if job:
                pending.append(dict(step=step, op=choice[0], kind=key[0], rule=g.show_rule(z),
                                    occ=choice[3][0], frozen=choice[3][2], outer=choice[3][3], imm=before - g.length(docs),
                                    value=choice[2],
                                    live=g.live, job=job))
        L, Lv = g.length(docs), len(g.encode(VAL))
        print(f"# main: train {nt / L:.3f} val {nv / Lv:.3f} bytes/token (higher = better), "
              f"L {L}, {g.stats}, {len(pending)} forks  [{time.perf_counter() - t0:.0f}s]", flush=True)
        print("step\top\tkind\trule\tocc\tfrozen\touter\tI\tA\tF\tA_val\talt\talt_frozen\tvalue\talt_value")
        for p in pending:
            Lf, Lvf, imm_alt, alt, alt_frozen, alt_value = p["job"].get()
            A, I = Lf - L, p["imm"] - imm_alt
            p.update(A=A, I=I, F=I - A, A_val=Lvf - Lv, Qd=p["value"] - alt_value)
            print(f"{p['step']}\t{p['op']}\t{p['kind']}\t{p['rule']}\t{p['occ']}\t{p['frozen']}\t{p['outer']}\t{I}\t{A}\t"
                  f"{I - A}\t{p['A_val']}\t{alt}\t{alt_frozen}\t{p['value']}\t{alt_value}", flush=True)
    print(f"# action: n | Q̂ gap = estimated advantage over the next choice | A = true advantage (tokens of the final "
          f"training encoding, > 0: the action was right) | share right | A_val (held-out)  [{time.perf_counter() - t0:.0f}s]")
    groups = {}
    for p in pending:
        groups.setdefault((p["op"], p["kind"]), []).append(p)
    for (op, kind), rows in sorted(groups.items()):
        m = lambda k: sum(p[k] for p in rows) / len(rows)
        print(f"# {op:8s}{kind:6s} n {len(rows):3d}  I {m('I'):+7.1f}  frozen {m('frozen'):6.1f}  Q̂gap {m('Qd'):+7.1f}  "
              f"F {m('F'):+7.1f}  A {m('A'):+7.1f}  A>0 {sum(p['A'] > 0 for p in rows) / len(rows):.2f}  "
              f"A<0 {sum(p['A'] < 0 for p in rows) / len(rows):.2f}  A_val {m('A_val'):+7.1f}")

if __name__ == "__main__":
    main()
