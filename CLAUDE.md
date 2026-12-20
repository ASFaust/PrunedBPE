# PrunedBPE: notes for Claude Code sessions

Byte-level BPE whose tokens can be recycled (deleted and their slot reused when that shortens the
encoding), plus gap (template) tokens, word pretokenization, and research prototypes of further
rule types (counters). Revived in Dec 2026 from a 2023 prototype.

## Read first
- `docs/framework.md`: **the agreed model**. Tokens are production rules with an arity (merge,
  gap, counter, long gap), encodings are in prefix order, training is add / remove / replace,
  and every decision is scored as an exact token gain plus *stated* heuristic costs. Frame new
  features this way (rule type + candidate pattern + cost terms) before writing code; avoid
  side passes outside the action space (that is how the structure prototype went astray).
- `docs/plan.md`: status of every phase, results, **current state and next steps** (top).
- `docs/algorithm.md`: how the C++ engine computes things (incremental counts, recycling
  rule, gap tokens, encoding by op-log replay, file format).

## Setup
```bash
python -m venv venv && . venv/bin/activate
pip install -e ".[test,bench]"                  # builds the C++ extension (pybind11)
python setup.py build_ext --inplace -j 4        # dev rebuild after changing csrc/ (.so lands in python/prunedbpe/)
python bench/prepare_data.py                    # data/: WikiText-103 prose (HF download) + Python stdlib code
PYTHONPATH=python:tests python -m pytest -q     # ~125 tests, ~2 s
```
The code corpus is the stdlib of the Python that runs `prepare_data.py`; all results in the
docs used Python 3.12.3. A different version gives different numbers (use `--stdlib` to point
at a 3.12 stdlib for comparability). On the original PC the venv was `/home/andi/venv`.

## Rules
- **Cap every heavy job**: `MEM=8G CPUS=4 bench/run_limited.sh python ...` (systemd scope, or a
  ulimit fallback). An uncapped benchmark once froze the user's PC. Start small, watch the
  output, never pipe a long run through `tail`. Long runs go in the background.
- **Always state the metric direction**: held-out bytes/token, *higher = better*.
- Don't rebuild the `.so` while a process using it is running.
- Commit only when asked. `master` is the main branch.
- The user prefers the length-based recycling criterion (recycle only if the encoding gets
  shorter) over a frequency threshold (the old idea on branch `origin/just_freq_thresh`).
- Python 3.9+ compatible library code; experiments may be rougher.

## Layout
```
csrc/                 C++ core: trainer.cpp (incremental engine), encoder.cpp (op-log replay),
                      pretokenize.cpp (exact GPT-2 regex in C++), bindings.cpp
python/prunedbpe/     Tokenizer API (tokenizer.py), corpus loading, pretokenize, viz (SVG pictures)
tests/                test_core.py (vs reference BPE, pretok, viz), test_gaps.py (gaps, recycling)
bench/                prepare_data, compare (vs HF tokenizers), gaps sweep, run_limited.sh, results/
experiments/rules/    reference implementation of the full action set (merge/gap/counter,
                      add/replace, exact simulated replace); slow, small data; future test oracle
experiments/structure/ earlier prototypes: structure rules on top of word-bounded BPE
tools/                visualize.py (tokenization pictures), Unicode table generator
docs/                 framework, algorithm, plan
```
