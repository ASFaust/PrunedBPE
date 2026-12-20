# PrunedBPE: notes for Claude Code sessions

Tokenization as an MDP: tokens are rules in Polish (prefix) notation, and training takes the
least-estimated-cost action (add / remove / replace a token) at every step. Implemented: byte-level
BPE whose tokens can be recycled, gap (template) tokens, word pretokenization; research
prototypes of further rule types (counters). Revived in Dec 2026 from a 2023 prototype.

## Read first
- `docs/framework.md`: **the agreed model**. Tokens are rules with an arity (merge, gap,
  counter, long gap) written in **Polish notation**; learning the tokenization is an **MDP**
  (state = rule set + parse of the corpus, actions = add / remove / replace a rule, cost =
  change in encoded length) solved by a **least-estimated-cost policy**:
  `Q̂(s, a) = exact immediate cost + stated estimates of future cost` (slot value, freeze cost /
  unlock gain, generalization, ...). Frame every new feature as rule type + candidate pattern +
  its full Q̂ terms before writing code. Compare action types only with their full Q̂ (e.g. a gap
  without its freeze cost is scored with a wrong Q̂). No side passes outside the action space.
- `docs/actions.md`: **every action with its exact cost and estimated future cost**, and its
  status in the engine and the reference. A new rule type or action gets a row there first.
- `docs/plan.md`: status of every phase, results, **current state and next steps** (top).
- `docs/algorithm.md`: how the C++ engine computes things (incremental counts, recycling
  rule, gap tokens, encoding by op-log replay, file format).

## Setup
```bash
python -m venv venv && . venv/bin/activate
pip install -e ".[test,bench]"                  # builds the C++ extension (pybind11)
python setup.py build_ext --inplace -j 4        # dev rebuild after changing csrc/ (.so lands in python/prunedbpe/)
python bench/prepare_data.py                    # data/: WikiText-103 prose (HF download) + Python stdlib code
python bench/prepare_pycode.py                  # data/pycode_*: 317 MB of Python from PyPI sdists (pinned in bench/pycode_manifest.json)
PYTHONPATH=python:tests python -m pytest -q     # ~125 tests, ~2 s
```
The code corpus is the stdlib of the Python that runs `prepare_data.py`; all results in the
docs used Python 3.12.3. A different version gives different numbers (use `--stdlib` to point
at a 3.12 stdlib for comparability). On the original PC the venv was `/home/andi/venv`. On the research server:
`uv venv --python 3.12.3 venv`, then `uv pip install -e ".[test,bench]"`; its code corpus is a
different sample than the PC's (other stdlib file set), so compare code numbers only within a run.

## Rules
- **Cap every heavy job**: `MEM=8G CPUS=4 bench/run_limited.sh python ...` (systemd scope, or
  ulimit + taskset pinning; `CPULIST=40-43` pins to given cores). `threads=0` in the library means
  `$PRUNEDBPE_THREADS`, else the usable cores, at most 16; never the whole machine. On the shared
  research server never use all cores or all GPUs. An uncapped benchmark once froze the user's PC. Start small, watch the
  output, never pipe a long run through `tail`. Long runs go in the background.
- **Always state the metric direction**: held-out bytes/token, *higher = better*.
- Don't rebuild the `.so` in place while a process using it is running. If one is: build without
  `--inplace`, copy the new `.so` next to the old one under a temporary name and `mv` it over
  (new inode; running processes keep the old file).
- Commit and push regularly (after each tested unit of work or finished experiment). `master` is the main branch.
- The user prefers the length-based recycling criterion (recycle only if the encoding gets
  shorter) over a frequency threshold (the old idea on branch `origin/just_freq_thresh`).
- Python 3.9+ compatible library code; experiments may be rougher.

## Layout
```
csrc/                 C++ core: trainer.cpp (incremental engine), encoder.cpp (op-log replay),
                      segment.h (shortest-segmentation encoder), refine.cpp (refinement under it),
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
