"""Continuations from a saved model, as text: tokenizes the prompts with the model's tokenizer,
runs sample.py (PyTorch lives in another environment) and decodes. End a prompt inside a line, after
a whole word: a prompt that ends in a newline ends in a token the tokenizer would not produce
before an indented line, and the model continues as if a top-level statement followed.

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=python python experiments/lm/show_samples.py \\
        --data data/lm/prose_v16384 --name standard --model data/lm/models/prose_standard.pt \\
        --prompt "The city was founded in" --prompt-file prompt.txt
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders

from prunedbpe import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--prompt", action="append", default=[])
ap.add_argument("--prompt-file", action="append", default=[])
ap.add_argument("--tokens", type=int, default=150)
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--torch-python", default="/shared/work/venv/bin/python")
a = ap.parse_args()
data = Path(a.data)
if a.name in ("standard",):
    hf = HFTokenizer.from_file(str(data / "standard.json"))
    hf.decoder = decoders.ByteLevel()
    enc, dec = (lambda t: hf.encode(t).ids), (lambda ids: hf.decode(ids))
else:
    tok = Tokenizer.load(data / f"{a.name}.json")
    enc, dec = tok.encode, tok.decode
prompts = a.prompt + [Path(p).read_text() for p in a.prompt_file]
with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
    json.dump([enc(p) for p in prompts], f)
    f.flush()
    out = subprocess.run([a.torch_python, str(Path(__file__).parent / "sample.py"), "--model", a.model, "--prompts", f.name,
                          "--tokens", str(a.tokens), "--temperature", str(a.temperature), "--seed", str(a.seed)],
                         check=True, capture_output=True, text=True).stdout
for p, line in zip(prompts, out.splitlines()):
    print("=" * 30 + " prompt")
    print(p)
    print("-" * 30 + f" continuation ({a.name}, {a.tokens} tokens)")
    print(dec(json.loads(line)["ids"]))
