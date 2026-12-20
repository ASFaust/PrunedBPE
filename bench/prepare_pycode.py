"""A larger code corpus: the Python sources of popular PyPI packages -> data/pycode_*.txt.

pycode_train.txt   95% of the files of the training packages
pycode_val.txt     the other 5% of those files (held-out files of known projects)
pycode_valnew.txt  all files of the held-out packages (projects never seen in training)

Source distributions are downloaded from PyPI and only read: nothing is installed or executed.
The first run resolves the latest version of each package and writes
bench/pycode_manifest.json (name, version, url, sha256); later runs use the manifest, so the
corpus is reproducible.

Usage: python bench/prepare_pycode.py
"""
import hashlib
import io
import json
import random
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "pycode_sdists"
MANIFEST = Path(__file__).with_name("pycode_manifest.json")

TRAIN = """numpy scipy pandas matplotlib scikit-learn sympy networkx django flask sqlalchemy requests
urllib3 pip setuptools pytest tornado twisted aiohttp jinja2 werkzeug click rich pygments docutils
sphinx mypy black pylint astroid ipython jupyter-client notebook celery ansible-core salt boto3
botocore pillow nltk scrapy beautifulsoup4 pyyaml attrs hypothesis fastapi starlette httpx
pydantic poetry-core mako babel paramiko fabric dask xarray statsmodels""".split()
NEW = "bokeh trio pyramid luigi mercurial cherrypy peewee zope.interface kombu".split()
MAX_FILE = 1 << 20  # skip generated monsters


def resolve(name):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=60) as r:
        info = json.load(r)
    for f in info["urls"]:
        if f["packagetype"] == "sdist":
            return dict(name=name, version=info["info"]["version"], url=f["url"], sha256=f["digests"]["sha256"])
    return None


def fetch(entry):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / entry["url"].rsplit("/", 1)[1]
    if not path.exists():
        with urllib.request.urlopen(entry["url"], timeout=300) as r:
            path.write_bytes(r.read())
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise SystemExit(f"sha256 mismatch for {path.name}")
    return path.name, blob


def py_files(name, blob):
    """(path, text) of the .py members of an sdist, read in memory (never extracted to disk)."""
    out = []
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            members = [(i.filename, i.file_size, lambda i=i: z.read(i)) for i in z.infolist()]
            out = _read(members)
    else:
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            members = [(m.name, m.size, lambda m=m: t.extractfile(m).read()) for m in t if m.isfile()]
            out = _read(members)
    return out


def _read(members):
    out = []
    for path, size, read in sorted(members, key=lambda m: m[0]):
        if not path.endswith(".py") or size == 0 or size > MAX_FILE:
            continue
        try:
            out.append((path, read().decode("utf-8")))
        except UnicodeDecodeError:
            pass
    return out


def main():
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
    else:
        manifest = {"train": [], "new": []}
        for part, names in (("train", TRAIN), ("new", NEW)):
            for n in names:
                try:
                    e = resolve(n)
                except Exception as ex:  # noqa: BLE001
                    e = None
                    print(f"  {n}: {ex}", file=sys.stderr)
                if e:
                    manifest[part].append(e)
                else:
                    print(f"  {n}: no sdist, skipped", file=sys.stderr)
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    seen = set()  # identical files (vendored copies) only once

    def collect(entries):
        files = []
        for e in entries:
            name, blob = fetch(e)
            n0 = len(files)
            for path, text in py_files(name, blob):
                h = hashlib.sha1(text.encode()).digest()
                if h not in seen:
                    seen.add(h)
                    files.append(text)
            print(f"  {e['name']:20s} {e['version']:12s} {len(files) - n0:6d} files", file=sys.stderr)
        return files

    train = collect(manifest["train"])
    new = collect(manifest["new"])
    random.Random(0).shuffle(train)
    random.Random(0).shuffle(new)
    n_val = len(train) // 20
    for fname, part in (("pycode_val.txt", train[:n_val]), ("pycode_train.txt", train[n_val:]),
                        ("pycode_valnew.txt", new)):
        with open(DATA / fname, "w", encoding="utf-8") as out:
            for text in part:
                out.write(text)
                out.write("\n")
        print(f"{fname:20s} {(DATA / fname).stat().st_size / 2**20:8.1f} MB  {len(part)} files")


if __name__ == "__main__":
    main()
