"""Fetch / assemble the benchmark corpora into data/ (gitignored).

prose_train.txt / prose_val.txt : WikiText-103 (raw)   -- HF hub, Salesforce/wikitext
code_train.txt  / code_val.txt  : Python stdlib sources of the running interpreter

Usage: python bench/prepare_data.py [--prose-mb 200]
"""
import argparse
import random
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def prose(max_mb: int) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def fetch(name):
        path = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/{name}", repo_type="dataset")
        return "".join(pq.read_table(path, columns=["text"]).column("text").to_pylist())

    train = fetch("train-00000-of-00002.parquet")[: max_mb * 2**20]
    (DATA / "prose_train.txt").write_text(train, encoding="utf-8")
    (DATA / "prose_val.txt").write_text(fetch("validation-00000-of-00001.parquet"), encoding="utf-8")


def code(stdlib=None) -> None:
    # The corpus depends on the Python version (results in docs: Python 3.12.3 on Linux).
    stdlib = Path(stdlib or sysconfig.get_paths()["stdlib"])
    print(f"code corpus from {stdlib} (Python {sys.version.split()[0]})", file=sys.stderr)
    files = sorted(p for p in stdlib.rglob("*.py") if "site-packages" not in p.parts)
    random.Random(0).shuffle(files)
    n_val = len(files) // 20
    for name, part in (("code_val.txt", files[:n_val]), ("code_train.txt", files[n_val:])):
        with open(DATA / name, "w", encoding="utf-8") as out:
            for p in part:
                try:
                    out.write(p.read_text(encoding="utf-8"))
                    out.write("\n")
                except (UnicodeDecodeError, OSError):
                    pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prose-mb", type=int, default=200)
    ap.add_argument("--stdlib", help="stdlib directory to use for the code corpus (default: this Python's)")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    code(args.stdlib)
    prose(args.prose_mb)
    for p in sorted(DATA.glob("*.txt")):
        print(f"{p.name:20s} {p.stat().st_size / 2**20:8.1f} MB", file=sys.stderr)
