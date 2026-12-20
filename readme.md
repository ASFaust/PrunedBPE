# PrunedBPE

Tokenization learned as a Markov decision process.

- **Tokens are rules in Polish (prefix) notation.** A token has an arity: a merge `A B` has none,
  a template `( x )` takes one argument (the unit in its hole), a counter `x x x` takes one. An
  encoding is a token sequence in which every token is followed by its arguments, so it decodes
  uniquely without brackets or delimiters.
- **Learning is an MDP.** The state is the current vocabulary together with the parse of the
  training corpus. An action adds a token, removes one (its occurrences are expanded back), or
  replaces one (remove + add, reusing the slot). The cost of an action is the change in encoded
  length.
- **The policy takes the least estimated cost.** Each step scores a small, filtered set of
  candidate actions by `Q̂ = exact immediate cost + estimated future cost` (the value of a vocab
  slot, merges a template blocks or releases, generalization) and takes the cheapest.

Plain BPE is the special case with only "add merge" actions and no future-cost estimate. The
full model, with the cost terms and the filtering, is in [docs/framework.md](docs/framework.md).

C++ core (pybind11), Python API.

## What is implemented

| actions | where | status |
|---|---|---|
| add merge | library | stable; reproduces plain BPE exactly |
| replace / remove (recycling) | library | stable, on by default |
| add gap template, remove / replace templates | library (`gaps=True`) | experimental |
| add counter, full action set with exact simulated replaces | `experiments/rules/` | research reference, small data |

**Recycling** example: `th` is created early. Later almost every `th` is followed by `e`, so
`th` is replaced by `the` and the few remaining `th` are spelled `t h` again. Plain BPE keeps
both. A replace is taken only if its estimated cost beats spending a fresh slot; once the vocab
is full, training keeps replacing as long as that still shortens the encoding.

## Install

```
pip install .                  # library
pip install -e ".[test,bench]" # development: tests, benchmarks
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

`train` takes paths, `str`/`bytes`, or an iterable of those (one document each; tokens never
cross documents). Options:
- `recycle=False`: only "add merge" actions, i.e. plain BPE.
- `pretokenize="gpt2"` (or your own regex): merges never cross word boundaries. Training then
  runs on the unique words weighted by count. The GPT-2 pattern runs in C++ (an exact,
  multithreaded reimplementation of the Python regex): 200 MB of text trains in under 3 s with
  0.3 GB of memory (4 threads, vocab 32768). Custom regexes use Python's `re`.
- `gaps=True`: also allow gap actions (templates, see below). Not combinable with
  `pretokenize` yet.
- `min_count`: a new token must cover at least this many occurrences (the current
  generalization term).
- `max_bytes` / `chunk_bytes` / `seed`: train on a random sample. `threads`: pretokenization
  threads (0 = all cores).

Encoding replays the training actions on the new text, so on the training text it reproduces
exactly the training parse. `encode_batch` runs on several threads.

## Results

Held-out **bytes per token**, higher = better, at equal vocab size. Code: Python 3.12 stdlib,
9.9 MB. Prose: WikiText-103, first 32 MB. Reproduce with `bench/prepare_data.py` and
`bench/compare.py`, run through `bench/run_limited.sh`.

**With word pretokenization (like for like with HF `tokenizers`):**

| corpus | vocab | HF BPE | PrunedBPE, plain | PrunedBPE, recycling | gain over HF |
|---|---|---|---|---|---|
| code  | 4096  | 3.387 | 3.386 | 3.451 | +1.9% |
| code  | 16384 | 3.827 | 3.827 | 3.833 | +0.2% |
| prose | 4096  | 3.564 | 3.564 | 3.634 | +2.0% |
| prose | 16384 | 4.448 | 4.446 | 4.494 | +1.0% |

Plain mode reproduces HF's BPE almost exactly, so the gain comes from the replace actions alone.
On the full 200 MB of prose at vocab 32768: 4.776 → 4.817 (+0.9%).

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
for scale. Training takes 3–5 s on the code corpus and 10–19 s on prose (one core).

## Gap tokens (experimental)

With `gaps=True` the policy may also add 1-gap **templates** such as `(␣)`, `[␣]`, `"␣"`,
`len(␣)` or `for ␣ in`. An occurrence `( x )` is written as the template token followed by the
tokens of `x`, and nesting collapses: `((x))` is `G G x`. Templates can be removed or replaced
again, which releases their hole content.

A template freezes the unit in its hole: that unit can no longer merge with its neighbours. Its
estimated cost therefore includes a **freeze cost** (the merges it blocks, one token each), and
removing a template gets the matching **unlock gain** (`gap_freeze_weight`, default 1). Scored
without it, gaps look as good as merges now and ruin compression later.

Held-out bytes/token (higher = better), vocab 4096, no pretokenization:

| | code | prose |
|---|---|---|
| plain BPE | 4.470 | 3.827 |
| recycling | 4.593 | 3.882 |
| + gaps, scored with the freeze cost (default) | **4.676** | **3.887** |
| + gaps, immediate gain only (`gap_freeze_weight=0`) | 2.698 | 3.138 |

Training with gaps takes about 4× longer (15 s on the code corpus). An older hand-set rule,
`gap_after` (gap actions cost infinity until a fraction of the vocab is used), reaches about the
same (4.666 at 90%) and remains only for comparison. `tok.show(id)` prints a template with `␣`
for the hole; `tok.is_template(id)` tells templates apart.

## Visualizing a tokenization

`prunedbpe.viz` draws how a line of text is split: a pastel colour per token and orthogonal
connectors from each piece of text to its token (two for a template: prefix and suffix). Two
layouts: `svg_rows` (text above, token sequence below) and `svg_matrix` (text along the top, one
token per row).

```bash
python tools/visualize.py --train data/code_train.txt --vocab 4096 --gaps --save tok.json \
    --text "assert isinstance(value, (int, float))" -o viz.html   # or -o dir/ for SVG files
python tools/visualize.py --load tok.json --lines snippet.py --layout matrix -o viz.html
```

## Research status

The next rule type is the **counter** (`R_n(x) = x … x`, a learned run-length token). It lives in
the reference implementation `experiments/rules/rules.py`: the full action set (merges, gaps,
counters; add and exact simulated replace), slow and for small data, and the future test oracle
for the engine. Current state, results and next steps: [docs/plan.md](docs/plan.md).

## Documentation

- [docs/framework.md](docs/framework.md): the model. Polish-notation tokens, learning as an MDP
  with a least-estimated-cost policy, the cost terms, the action space and how it is filtered.
- [docs/algorithm.md](docs/algorithm.md): the C++ engine. Incremental exact counting, the
  decision rule, gap tokens, encoding by replaying the actions, file format.
- [docs/plan.md](docs/plan.md): status, results, next steps.

## Layout

```
csrc/          C++ core: trainer (incremental engine running the policy), encoder (replays the
               actions), pretokenizer (exact GPT-2 regex), bindings
python/        the prunedbpe package: Tokenizer, corpus loading/sampling, pretokenization, viz
tests/         pytest suite (plain mode checked op by op against a naive reference BPE)
bench/         data preparation, benchmarks, run_limited.sh (resource caps), results/
experiments/   rules/ (reference implementation of the full MDP: merges, gaps, counters),
               structure/ (earlier prototypes: structure rules on word-bounded BPE)
tools/         visualize.py (tokenization pictures), Unicode table generator
docs/          framework (the model), algorithm (the engine), plan (status, next steps)
```
