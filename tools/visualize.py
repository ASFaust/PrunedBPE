"""Draw how a learned tokenizer splits lines of text (SVG or one HTML page).

Examples:
    # train on the code corpus (with gap tokens) and draw two lines in both layouts
    python tools/visualize.py --train data/code_train.txt --vocab 4096 --gaps \\
        --save /tmp/tok.json --text "for i in range(len(xs)):" --text "print(f(x), g[y])" -o viz.html

    # reuse a saved tokenizer, lines from a file, only the matrix layout, one SVG per line
    python tools/visualize.py --load /tmp/tok.json --lines snippet.py --layout matrix -o out/

Output: a .html path gives one page with every figure; a directory (or a path ending in /)
gets one .svg per line and layout.
"""
import argparse
import os
import sys

from prunedbpe import Tokenizer, viz


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--load", help="tokenizer JSON saved with Tokenizer.save")
    src.add_argument("--train", help="text file to train on")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--gaps", action="store_true", help="train with gap (template) tokens")
    ap.add_argument("--no-recycle", action="store_true")
    ap.add_argument("--pretokenize", default=None, help="e.g. gpt2")
    ap.add_argument("--max-bytes", type=int, default=None, help="train on a sample of this size")
    ap.add_argument("--save", help="save the trained tokenizer here")
    ap.add_argument("--text", action="append", default=[], help="a line to draw (repeatable)")
    ap.add_argument("--lines", help="file with lines to draw (one figure per non-empty line)")
    ap.add_argument("--layout", choices=["rows", "matrix", "both"], default="both")
    ap.add_argument("-o", "--out", default="tokenization.html")
    args = ap.parse_args()

    if args.load:
        tok = Tokenizer.load(args.load)
    else:
        tok = Tokenizer.train(args.train, args.vocab, recycle=not args.no_recycle, gaps=args.gaps,
                              pretokenize=args.pretokenize, max_bytes=args.max_bytes, verbose=True)
        if args.save:
            tok.save(args.save)

    lines = list(args.text)
    if args.lines:
        with open(args.lines, encoding="utf-8", errors="surrogateescape") as f:
            lines += [l.rstrip("\n") for l in f if l.strip()]
    if not lines:
        sys.exit("nothing to draw: give --text and/or --lines")

    layouts = ["rows", "matrix"] if args.layout == "both" else [args.layout]
    draw = {"rows": viz.svg_rows, "matrix": viz.svg_matrix}
    figs = [(f"{lay}: {line!r}", draw[lay](tok, line), i, lay) for i, line in enumerate(lines) for lay in layouts]

    if args.out.endswith(".html"):
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(viz.html_page([(h, s) for h, s, _, _ in figs], title=f"PrunedBPE tokenization ({tok!r})"))
        print(f"wrote {args.out} ({len(figs)} figures)")
    else:
        os.makedirs(args.out, exist_ok=True)
        for _, s, i, lay in figs:
            path = os.path.join(args.out, f"line{i:03d}_{lay}.svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write(s)
        print(f"wrote {len(figs)} SVGs to {args.out}")


if __name__ == "__main__":
    main()
