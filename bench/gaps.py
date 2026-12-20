"""Gap tokens: compression vs plain BPE, and which templates are learned.

Usage (resource-limited): bench/run_limited.sh python bench/gaps.py --corpus code --vocab 4096
"""
import argparse
import json
import time
from pathlib import Path

from prunedbpe import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def gap_ids(tok):
    """Internal ids created by GAP ops."""
    return {z for kind, _a, _b, z in tok.ops if kind == 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="code", choices=["code", "prose"])
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--prose-mb", type=int, default=32)
    ap.add_argument("--show", type=int, default=60, help="templates to print")
    ap.add_argument("--gap-after", type=float, nargs="+", default=[0.0],
                    help="fractions of the vocab after which gaps may compete")
    ap.add_argument("--gap-scale", type=float, nargs="+", default=[1.0])
    ap.add_argument("--recycle", type=int, nargs="+", default=[0, 1], help="gap runs without/with recycling")
    ap.add_argument("--freeze", type=float, nargs="+", default=[1.0],
                    help="gap_freeze_weight values (1 = full estimated cost; 0 = ablation)")
    ap.add_argument("--space-prefix", default="off", choices=["off", "word", "strict"],
                    help="space rule; off (as in the recorded results), word (library default) or strict")
    args = ap.parse_args()
    args.space_prefix = {"off": False, "word": "word", "strict": True}[args.space_prefix]

    train = (DATA / f"{args.corpus}_train.txt").read_bytes()
    if args.corpus == "prose":
        train = train[: args.prose_mb * 2**20]
    val = (DATA / f"{args.corpus}_val.txt").read_bytes()

    configs = [("plain", dict(recycle=False)), ("recycle", dict(recycle=True))]
    for rec in args.recycle:
        for fa in args.gap_after:
            for sc in args.gap_scale:
                for fw in args.freeze:
                    name = f"gaps after={fa:g}" + (f" scale={sc:g}" if sc != 1 else "") + \
                        (f" freeze={fw:g}" if fw else "") + (" +recycle" if rec else "")
                    configs.append((name, dict(recycle=bool(rec), gaps=True, gap_after=fa, gap_scale=sc,
                                               gap_freeze_weight=fw)))
    res = {}
    for name, kw in configs:
        t0 = time.perf_counter()
        tok = Tokenizer.train([train], args.vocab, **{"space_prefix": args.space_prefix, **kw})
        secs = time.perf_counter() - t0
        ids = tok.encode(val)
        assert tok.decode_bytes(ids) == val
        res[name] = dict(val_bpt=len(val) / len(ids), train_s=secs, tok=tok)
        n_gap = sum(op[0] == 2 for op in tok.ops)
        n_del_t = sum(op[0] == 1 and op[1] in gap_ids(tok) for op in tok.ops)
        live_t = sum(tok.is_template(i) for i in range(tok.vocab_size))
        print(f"{name:40s} gap ops {n_gap:4d}, gap tokens deleted {n_del_t:4d}, final templates {live_t:4d} |", end=" ")
        print(f"val bytes/token {len(val) / len(ids):.3f} (higher = better)  train {secs:.1f}s", flush=True)

    best = max((n for n in res if n.startswith("gaps")), key=lambda n: res[n]["val_bpt"])
    tok = res[best]["tok"]
    gain = res[best]["val_bpt"] / res["plain"]["val_bpt"] - 1
    print(f"\nbest gap config: {best}")
    templates = [i for i in range(tok.vocab_size) if tok.is_template(i)]
    print(f"gap vs plain: {gain:+.1%}; {len(templates)} of {tok.vocab_size - 256} learned tokens are templates")

    # how often each template is used on held-out data
    ids = tok.encode(val)
    uses = {}
    for i in ids:
        if i in templates:
            uses[i] = uses.get(i, 0) + 1
    share = sum(uses.values()) / len(ids)
    print(f"templates are {share:.1%} of held-out tokens\n")
    print("most used templates on held-out data (\u2423 = hole):")
    for i, c in sorted(uses.items(), key=lambda kv: -kv[1])[: args.show]:
        print(f"  {c:7d}  {json.dumps(tok.show(i), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
