# Plan and status

Goal: make PrunedBPE usable (clean API, fast training) and explore tokens beyond merges, all
within one formulation ([framework.md](framework.md)): Polish-notation tokens, learned as an MDP
with a least-estimated-cost policy.

## Current state and next steps (2026-12-20, on the research server)

Done and on `master`: fast incremental engine with recycling, Python API, gap tokens (+ freeze
cost), native multithreaded GPT-2 pretokenizer, visualization, structure-level prototypes, and
the agreed framing in [framework.md](framework.md).

Server setup: `venv/` is a uv-managed Python 3.12.3 (`uv venv --python 3.12.3 venv`). CPU caps
work without systemd (`bench/run_limited.sh` pins with taskset; `threads=0` never means all
cores). **The code corpus here differs from the original PC's**: it is a shuffle of the
interpreter's stdlib files, and uv's 3.12.3 ships another file set than Ubuntu's. Prose
reproduces exactly (merge: 1.988); code numbers from before the move (e.g. 2.081) are a
different sample. Compare only within one run.

In progress: **counters as learnable rules** (`R_n(x) = x … x`, n <= K), developed in the
reference implementation `experiments/rules/rules.py` (Python, full recount per step, exact
simulated replace; plain BPE matches the C++ engine exactly).

### Result: reference, 64 KB, vocab 512, 5 samples (step 1, done)

Freeze cost on for every arity-1 rule. `--sample 0..4` (0 = start of the files, others random
offsets), logs in `bench/results/rules_ref_samples/`. Change in held-out bytes/token relative to
merges + recycling on the same sample, mean ± sd over the 5 samples (higher = better):

| | code | code, words | prose | prose, words |
|---|---|---|---|---|
| merges only | −1.1 ± 1.5% | −1.0 ± 1.5% | −1.4 ± 0.9% | −1.2 ± 0.6% |
| + gaps | −0.2 ± 0.4% | −0.7 ± 1.0% | +0.1 ± 0.2% | +0.2 ± 0.3% |
| + counters | +0.1 ± 0.2% | +0.4 ± 0.4% | 0.0 ± 0.0% | 0.0 ± 0.1% |
| + gaps + counters | −0.1 ± 0.5% | −0.4 ± 0.9% | +0.1 ± 0.2% | +0.2 ± 0.3% |

- Gaps and counters do not beat merges + recycling at this size: all within the spread.
- Counters are barely learned (<= 2 live on code, ~0 on prose). `R_2` on a one-token unit has
  gain 0, so counters only pay for n >= 3 or nested units.
- Gaps on plain code make the *training* encoding longer too (−0.4%): more actions should not
  make a least-cost policy worse on its own objective, so Q̂ for gaps is still too optimistic
  there (freeze cost underestimates).
- Gaps on code with word boundaries: training +2.5%, held-out −0.7% (18–35 live gaps): a
  generalization / parse-mismatch problem, not a freeze-cost one.
- Absolute held-out numbers vary 1.49–2.28 across code samples: only paired comparisons count.

Next steps, in order:
1. ~~Rerun the reference with the fixed configs~~ (done, above). Open: one round at 256 KB to see
   whether counters appear with more data.
2. Settle the scoring in the reference: check the freeze-cost estimate against the true effect
   (simulate both ways, compare the length a few steps later), starting from the two cases
   above; add the missing terms (edge pairs of counter runs, document frequency instead of min
   count); compare a sampled unlock estimate with the exact simulated one.
3. Only then the efficient implementation in the engine: a run histogram `H[x][L]` gives the
   exact gain of every `R_n` in O(K) per step and stays consistent with run-aware `(x, x)` pair
   counts; removal cost as a running sum per counter; freeze cost at run edges and unlock gain
   sampled like for gaps; then encoder / decoder / file format. Use the reference as a test
   oracle (identical op sequences on small corpora).
4. Later: extension rules (merging a unit that has arguments with a neighbour, e.g.
   `([R3 A], B)`), long gaps, document frequency.

## Phase 0: harness (done)
- `bench/prepare_data.py`: WikiText-103 (prose) and the Python stdlib (code), with held-out splits, in `data/`.
- `bench/compare.py`: held-out bytes/token and training time vs HF `tokenizers`.
- `bench/run_limited.sh`: run benchmarks with memory/CPU caps.

## Phase 1: fast core (done)
- Incremental engine with exact run-aware pair counts, lazy heaps, per-op length assertion.
- Recycling over arbitrary pairs; decision rule in [algorithm.md](algorithm.md).
- Encoding by heap-based replay of the op log.

## Phase 2: interface (done)
- `Tokenizer.train / encode / encode_batch / decode / save / load`, pickling.
- Sampling via `max_bytes` / `chunk_bytes`.
- Tests: `pytest` (plain mode checked op by op against a naive reference BPE).

Pretokenization (done): GPT-2-style regex (lossless on arbitrary bytes), training on unique
words weighted by count, streamed counting (bounded memory), cached per-word encoding. Plain mode
then matches HF `tokenizers` to 3 decimals; recycling adds +0.2% to +2.0%.

Native pretokenizer (done): the GPT-2 pattern as a hand-written scanner in C++, character classes
generated from Python's `re` (tools/gen_unicode_tables.py), invalid UTF-8 handled like
surrogateescape. Verified piece-for-piece against the Python regex (fuzzing + full corpora).
Counting runs on parallel regions cut where no piece can span. 200 MB prose: 17.5 s → 2.9 s total.

Open: a shortest-segmentation encoder as a comparison; a persistent (shared) piece cache for
encode_batch on many small documents.

## Phase 3: gap tokens (v1 done, experimental)

Results (held-out bytes/token, higher = better, vocab 4096, `recycle=False`):

| corpus | plain | gaps from the start | gaps after 90% of vocab |
|---|---|---|---|
| code  | 4.470 | 2.603 (-42%) | 4.535 (+1.5%) |
| prose | 3.827 | – | 3.829 (+0.1%) |

Learned templates on code: `(␣)`, `[␣]`, `"␣"`, `<␣>`, `__␣__`, `self.␣.`, `isinstance(␣, `;
on prose: `was ␣ed by`, `a ␣of`, `the ␣of the`. Discounting gap counts (`gap_scale` < 1) did
not help on top of the late start.

Gaps + recycling (done). Held-out code, vocab 4096, bytes/token (higher = better):

| | without recycling | with recycling |
|---|---|---|
| no gaps | 4.470 | 4.593 (+2.8%) |
| gaps after 90% | 4.535 (+1.5%) | 4.666 (+4.4%) |
| gaps after 50% | 4.497 (+0.6%) | 4.663 (+4.3%) |
| gaps from the start | 2.606 (−42%) | 2.698 (−40%) |

The effects stack, and recycling repairs moderately early gaps (from 50%: ~2000 gap ops, ~1900
gap tokens deleted again). It cannot repair gaps from the start: byte-level templates have huge
counts, and the score of a deletion does not see what it unlocks. Released hole content can
merge again, but those pairs have count 0 at decision time.

Freeze cost / unlock gain (done; `gap_freeze_weight`, see algorithm.md). Held-out bytes/token,
higher = better, vocab 4096, all with recycling:

| | code | prose |
|---|---|---|
| recycling, no gaps | 4.593 | 3.882 |
| gaps from the start | 2.698 | 3.138 |
| gaps from the start, freeze=1 | 4.676 | 3.887 |
| gaps from the start, freeze=2 | 4.659–4.690 | |
| gaps after 50%, freeze=1 | 4.673 | |
| gaps after 90% (default) | 4.666 | 3.887 |
| gaps after 90%, freeze=1 | 4.666 | 3.888 |

The freeze cost fixes gaps from the start without the `gap_after` heuristic, but it does not
beat that heuristic. Differences of ±0.2% are noise from sampling and cache staleness. Cost:
churn (~1,400–2,000 gap ops, most of them deleted again), and training time ×2–3 on code. So
the option is off by default. Possible follow-ups: score unlock gains by the merges' value
rather than one token per occurrence, and update the estimates incrementally.

Next for gaps:
- Holes longer than one unit (would need a closing marker, which costs a token).

Original design notes:
Tokens become templates with holes; an encoding is a tree written in prefix order.
- Gap merge `A _ B`: units `A x B` become the node `G(x)`, serialized `G x...`; saves one token
  per occurrence, like a pair merge, so both compete in one heap.
- An applied gap is one unit of the working sequence, so merges and gaps nest (`((x))` = `G G x`).
- Decoding: each token reads `arity` subtrees after it.
- Candidates: skip-pairs `(u[i], u[i+2])` over units. v1: arity <= 1, gap tokens not recycled.

Decisions made while implementing v1:
- A hole holds exactly one unit (the "1-gap"). A unit placed in a hole is frozen: it has no
  neighbours any more, so it never merges again. Content longer than one token only fits once it
  has become a single token.
- Pair merges may involve one template: `f` + `(_)` gives `f(_)`. Two templates would give arity 2: not allowed.
- Skip-pair counts include overlapping occurrences (`A A B B`), so they are an upper bound on what
  the merge achieves; pair counts stay exact. Gap merges apply left to right, in training and encoding alike.
- v1 had gaps and recycling mutually exclusive; resolved since (see "Gaps + recycling" above).

## Phase 4: evaluation
Compression vs plain BPE and recycling-only at several vocab sizes; which gap tokens are
learned on code; training throughput; optionally LM perplexity per byte.

## Phase 5: structure rules (in progress)

Framing agreed: [framework.md](framework.md). Every feature is a rule type with an arity; every
step is add / remove / replace, scored by an exact gain plus stated heuristic costs.
- Prototype on word-bounded BPE: `experiments/structure/structure.py` (separate counts, counts
  built into templates), `structure_var.py` (hole length as part of the template), `pics.py`.
  Results in `bench/results/structure_*.txt` and framework.md.
- Next: counters as learnable rules (`x x … x`) in the same candidate table; then long gaps.

## Ideas queue (from discussion, not started)

Order: ~~3 (pretokenization)~~ done → ~~1 (gaps + recycling)~~ done → ~~2 (gap freeze cost)~~ done → document frequency → count tokens.

- **Document frequency instead of raw count.** One long text repeated inside a single document
  (the "bee movie" problem) can reach any count threshold. Requiring a token to occur in
  >= m documents/chunks targets generalization directly. Under a two-part code (dictionary +
  data), a token used ~twice pays for its own dictionary entry, which is why the raw
  count only matters near `min_count`.
- **Count tokens (run-length).** `x ×n`: variable-length runs (indentation, nesting) with
  fewer vocab entries than BPE's `xx`, `xxxx`, ... tokens.
- **Gaps with length.** Train gaps on 1-unit holes, encode `( x y z )` as `G3 x y z`. With the
  length in the template token (`G3`) this saves one token; with a separate count token
  (`G 3 x y z`) it breaks even with `( x y z )`. The saving of each variant is known before
  encoding, so the encoder only uses a form where it actually shortens the output.
