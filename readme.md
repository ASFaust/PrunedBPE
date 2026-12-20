# PrunedBPE

Tokenization learned as a sequential decision problem. Tokens are rules in Polish (prefix)
notation (merges, and experimentally templates with a hole and counters), and training is a
Markov decision process: at every step take the action (add, remove or replace a token) with
the least estimated cost, where cost is the change in encoded length now plus estimated effects
on future steps. See [docs/framework.md](docs/framework.md).

The core case is byte-level BPE whose tokens are not frozen once created. When a vocab slot can be put to better
use, a token is **recycled**: its occurrences are expanded back into its parts and the slot
holds a new token. The criterion is the one BPE greedily optimizes anyway: the encoded length of
the training corpus at a fixed vocab size. A recycle happens only if it shortens the encoding
more than spending a fresh slot would, and once the vocab is full training keeps recycling as
long as that still shortens the encoding.

Example: `th` is created early. Later almost every `th` is followed by `e`, so `th` is turned
into `the` and the few remaining `th` are spelled `t h` again. Plain BPE would keep both.

C++ core (pybind11), Python API.

## Install

```
pip install .            # or: pip install -e .  (development)
```

## Usage

```python
from prunedbpe import Tokenizer

tok = Tokenizer.train("corpus.txt", vocab_size=8192, pretokenize="gpt2", verbose=True)
ids = tok.encode("def __init__(self):")
text = tok.decode(ids)
tok.save("tok.json")
tok = Tokenizer.load("tok.json")
```

`train` takes paths, `str`/`bytes`, or an iterable of those (one document each; pairs never
cross documents). Options:
- `pretokenize="gpt2"` (or your own regex): split into words first, so tokens never cross word
  boundaries. Training then runs on the unique words weighted by count. The GPT-2 pattern runs in
  C++ (an exact, multithreaded reimplementation of the Python regex): 200 MB of text trains in
  under 3 s with 0.3 GB of memory (4 threads, vocab 32768). Custom regexes use Python's `re`.
- `threads`: threads for pretokenization (0 = all cores).
- `recycle=False` for plain BPE.
- `min_count`: every token covers at least this many occurrences when created.
- `max_bytes` / `chunk_bytes` / `seed`: train on a random sample.
 Encoding replays the training history, so it reproduces exactly what training
did to the training text. `encode_batch` runs on several threads.

## Results

Held-out **bytes per token** (higher = better compression), same vocab size. Code: Python
stdlib, 9.9 MB. Prose: WikiText-103, first 32 MB. Reproduce with `bench/prepare_data.py`
and `bench/compare.py` (run it through `bench/run_limited.sh`).

**With word pretokenization (like for like with HF `tokenizers`):**

| corpus | vocab | HF BPE | PrunedBPE, plain | PrunedBPE, recycle | gain over HF |
|---|---|---|---|---|---|
| code  | 4096  | 3.387 | 3.386 | 3.451 | +1.9% |
| code  | 16384 | 3.827 | 3.827 | 3.833 | +0.2% |
| prose | 4096  | 3.564 | 3.564 | 3.634 | +2.0% |
| prose | 16384 | 4.448 | 4.446 | 4.494 | +1.0% |

Plain mode reproduces HF's BPE almost exactly, so the gain comes from recycling alone. On the full
200 MB of prose at vocab 32768: 4.776 → 4.817 (+0.9%).

**Without pretokenization** (tokens may span words, e.g. indentation + keyword):

| corpus | vocab | HF BPE (regex pretok.) | plain BPE | PrunedBPE | gain over plain |
|---|---|---|---|---|---|
| code  | 1024  | 2.576 | 2.939 | 3.042 | +3.5% |
| code  | 4096  | 3.387 | 4.470 | 4.593 | +2.8% |
| code  | 16384 | 3.827 | 6.268 | 6.642 | +6.0% |
| prose | 1024  | 2.580 | 2.637 | 2.689 | +2.0% |
| prose | 4096  | 3.564 | 3.827 | 3.882 | +1.4% |
| prose | 16384 | 4.448 | 5.250 | 5.255 | +0.1% |

"Plain BPE" is this library with `recycle=False`. The HF column is pretokenized and included only
for scale: without pretokenization, tokens can be much longer.
Training takes 3–5 s on the code corpus and 10–19 s on prose (one core); recycling adds little.

## Gap tokens (experimental)

`Tokenizer.train(..., gaps=True)` also learns 1-gap **templates** such as `(␣)`, `[␣]`, `"␣"`,
`len(␣)` or `for ␣ in`. An occurrence `( x )` becomes the template token followed by the
tokens of `x` (prefix order), and one template collapses any nesting depth. Recycling can
delete templates again, which releases their hole content. Held-out code, vocab 4096,
bytes/token (higher = better): plain 4.470, recycling 4.593, **gaps + recycling 4.666 (+4.4%)**.
Prose is unchanged by gaps. Gaps compete only once the vocab is 90% full (`gap_after`); allowed
from the start they make compression much worse (see
[docs/algorithm.md](docs/algorithm.md#gap-tokens-experimental)). `gap_freeze_weight=1` instead
charges each gap for the merges it blocks: gaps from the start then reach the same 4.67, without
the threshold (2–3× slower training, so off by default).
`tok.show(id)` prints a token with `␣` for the hole; `tok.is_template(id)` tells them apart.

## Visualizing a tokenization

`prunedbpe.viz` draws how a line of text is split: pastel colours per token, orthogonal
connectors from each piece of text to its token (two connectors for a template: prefix and
suffix). Two layouts: `svg_rows` (text above, token sequence below) and `svg_matrix` (text along
the top, one token per row).

```bash
python tools/visualize.py --train data/code_train.txt --vocab 4096 --gaps --save tok.json \
    --text "assert isinstance(value, (int, float))" -o viz.html   # or -o dir/ for SVG files
python tools/visualize.py --load tok.json --lines snippet.py --layout matrix -o viz.html
```

## How it works

[docs/framework.md](docs/framework.md): the model behind everything (tokens as rules in Polish
notation; learning as an MDP with a least-estimated-cost policy; the cost terms). [docs/algorithm.md](docs/algorithm.md): incremental exact pair counting, the recycling rule,
encoding by replaying the op log, file format. [docs/plan.md](docs/plan.md): status and next
steps.

## Layout

```
csrc/          C++ core: trainer (incremental engine), encoder (op-log replay), pretokenizer, bindings
tools/         visualize.py (tokenization pictures), Unicode table generator
python/        the prunedbpe package (Tokenizer, corpus loading/sampling)
tests/         pytest suite (plain mode is checked op by op against a naive reference)
bench/         data preparation, benchmarks, run_limited.sh (resource caps), results/
experiments/   research prototypes: rules/ (reference implementation of the full action set:
               merges, gaps, counters), structure/ (structure rules on word-bounded BPE)
docs/          framework (the model), algorithm (the engine), plan (status, next steps)
```
