"""Matrix-layout pictures of the structure level (templates, repeats, long holes).

    MEM=6G CPUS=4 bench/run_limited.sh python experiments/structure/viz_structure.py \\
        --corpus code --templates 400 --out viz_code.html

Trains level 1 + level 2 (or loads them with --load, saves with --save), picks held-out lines
that show long holes, repeats and nested templates (or takes --text), and draws each line twice:
level 1 alone and level 1 + structure.
"""
import argparse
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from structure import Structure, load, pieces  # noqa: E402

from prunedbpe import Tokenizer, viz  # noqa: E402


def kinds(st, seq):
    """Which level-2 features a unit sequence uses."""
    found = set()
    stack = list(seq.tolist())
    while stack:
        u = stack.pop()
        if u < st.V1:
            continue
        info = st.info[u - st.V1]
        if info[0] == "R":
            found.add("repeat")
            stack.append(info[1])
        else:
            found.add("long hole" if len(info[2]) > 1 else "template")
            if any(c >= st.V1 and st.info[c - st.V1][0] == "T" for c in info[2]):
                found.add("nested")
            stack.extend(info[2])
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["code", "prose"], default="code")
    ap.add_argument("--mb", type=float, default=10)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--templates", type=int, default=400)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--load")
    ap.add_argument("--save")
    ap.add_argument("--text", action="append", default=[])
    ap.add_argument("--per-kind", type=int, default=2)
    ap.add_argument("--out", default="structure.html")
    args = ap.parse_args()

    if args.load:
        with open(args.load, "rb") as f:
            st = pickle.load(f)
    else:
        train = load(f"data/{args.corpus}_train.txt", args.mb)
        tok = Tokenizer.train(train, args.vocab - 2 * (args.K - 1) - args.templates, pretokenize="gpt2")
        st = Structure(tok, args.K)
        st.train(tok.encode(train), args.templates)
        if args.save:
            with open(args.save, "wb") as f:
                pickle.dump(st, f)

    lines = list(args.text)
    if not lines:
        val = load(f"data/{args.corpus}_val.txt", None).decode("utf-8", "replace").splitlines()
        cand = [l for l in val if 30 <= len(l) <= 75 and l.strip()]
        random.Random(0).shuffle(cand)
        want = {"long hole": [], "repeat": [], "nested": [], "template": []}
        for l in cand[:3000]:
            f = kinds(st, st.encode(st.tok.encode(l.encode())))
            for k in ("long hole", "repeat", "nested", "template"):
                if k in f and len(want[k]) < args.per_kind:
                    want[k].append(l)
                    break
            if all(len(v) >= args.per_kind for v in want.values()):
                break
        lines = [l for k in want for l in want[k]]

    figs = []
    for l in lines:
        d1, p1 = viz.token_pieces(st.tok, l)
        d2, p2 = pieces(st, l)
        figs.append((f"level 1 only: {l!r}", viz.svg_matrix_pieces(d1, p1)))
        figs.append((f"level 1 + structure: {l!r}", viz.svg_matrix_pieces(d2, p2)))
    title = (f"{args.corpus}: level 1 = BPE with gpt2 pretokenization ({st.V1}), "
             f"structure = {len(st.templates)} templates + {2 * (st.K - 1)} count tokens (K={st.K})")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(viz.html_page(figs, title=title))
    print(f"wrote {args.out}: {len(lines)} lines")


if __name__ == "__main__":
    main()
