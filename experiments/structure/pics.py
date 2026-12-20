"""One PNG per matrix picture of the variable-hole structure level.

    python experiments/structure/pics.py --model var_code.pkl --corpus code --out pics/ [--text ...]

Picks held-out lines that use templates with holes longer than one unit (and some with nested
templates), unless --text is given. Writes <out>/<corpus>_NN.png (structure) and, with --level1,
<corpus>_NN_level1.png. Rendering: headless Chrome on the SVG, resource-capped by the caller.
"""
import argparse
import os
import pickle
import random
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from structure import load  # noqa: E402
from structure_var import Structure, pieces  # noqa: E402,F401  (Structure needed for unpickling)

from prunedbpe import viz  # noqa: E402


def to_png(svg: str, path: str, profile: str):
    w, h = (int(float(x)) for x in re.search(r'width="([\d.]+)" height="([\d.]+)"', svg).groups())
    src = path[:-4] + ".svg"
    with open(src, "w", encoding="utf-8") as f:
        f.write(svg)
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={profile}",
                    "--hide-scrollbars", "--force-device-scale-factor=1.5", f"--window-size={w},{h}",
                    f"--screenshot={os.path.abspath(path)}", "file://" + os.path.abspath(src)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    os.remove(src)


def features(st, seq):
    found, stack = set(), seq.tolist()
    while stack:
        u = stack.pop()
        if u < st.V1:
            continue
        info = st.info[u - st.V1]
        if info[0] == "R":
            found.add("repeat")
            stack.append(info[1])
            continue
        if st.templates[info[1]][2] > 1:
            found.add("long")
        if any(c >= st.V1 and st.info[c - st.V1][0] == "T" for c in info[2]):
            found.add("nested")
        found.add("template")
        stack.extend(info[2])
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", choices=["code", "prose"], required=True)
    ap.add_argument("--text", action="append", default=[])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--level1", action="store_true", help="also draw level 1 alone")
    ap.add_argument("--out", default="pics")
    args = ap.parse_args()
    with open(args.model, "rb") as f:
        st = pickle.load(f)
    os.makedirs(args.out, exist_ok=True)
    lines = list(args.text)
    if not lines:
        val = load(f"data/{args.corpus}_val.txt", None).decode("utf-8", "replace").splitlines()
        cand = [l for l in val if 30 <= len(l) <= 72 and l.strip()]
        random.Random(1).shuffle(cand)
        long_, nested = [], []
        for l in cand[:4000]:
            f = features(st, st.encode(st.tok.encode(l.encode())))
            if "long" in f and len(long_) < args.n - args.n // 3:
                long_.append(l)
            elif "nested" in f and len(nested) < args.n // 3:
                nested.append(l)
            if len(long_) + len(nested) >= args.n:
                break
        lines = long_ + nested
    profile = os.path.join(args.out, ".chrome")
    for k, l in enumerate(lines):
        d, p = pieces(st, l)
        to_png(viz.svg_matrix_pieces(d, p), os.path.join(args.out, f"{args.corpus}_{k:02d}.png"), profile)
        if args.level1:
            d, p = viz.token_pieces(st.tok, l)
            to_png(viz.svg_matrix_pieces(d, p), os.path.join(args.out, f"{args.corpus}_{k:02d}_level1.png"), profile)
        print(f"{args.corpus}_{k:02d}: {l!r}")


if __name__ == "__main__":
    main()
