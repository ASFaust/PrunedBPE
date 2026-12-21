# Plan and status

Goal: make PrunedBPE usable (clean API, fast training) and explore tokens beyond merges, all
within one formulation ([framework.md](framework.md)): Polish-notation tokens, learned as an MDP
with a least-estimated-cost policy.

## Current state and next steps (2026-12-21, on the research server)

**Where the tokenizer stands** (held-out bytes/token, higher = better; 32 MB samples):
`Tokenizer.train(..., refine=True)` = merges + recycling + space rule + refinement under the
shortest parse. Against standard word-bounded BPE at the same vocab: prose +15 / +26 / +33%,
code +31 / +55 / +68% at 4096 / 16384 / 32768. Linear in corpus size (1.4 s and 60 MB of
memory per MB at vocab 65536). All results below, newest near the end of the results block.

**What worked** (in the order found): recycling (+0.3–3%), shortest-parse encoder (+3–4%),
refinement (+0.3–0.5%, +0.8% with the space rule), space rule on prose (+2–3%).

**What did not** (each measured, see its section): counters; gaps beyond about +1% on code
(replay encoder only); the complete one-argument action set (fills, extensions, constituent
replaces, removable arguments) at 64 KB; the fill-aware freeze cost; a position-consistency
cost; exact add gains in refinement; overshoot + prune on the training text; chunk frequency;
further edge conventions beyond the space; trials in refinement (work, too slow).

**Language-model comparison (2026-12-21, first round): the standard tokenizer makes the better
model.** `experiments/lm/` (`prepare.py`, `train.py`), results in `bench/results/lm/`. GPT with
8 layers, width 512, context 512 tokens, 34M parameters; vocab 16384; 200 MB of text;
tokenizers trained on a 32 MB sample; one seed. Held-out **bits per byte, lower = better**,
relative to the standard in brackets. "Equal data" = 4 passes over the text (fewer steps for
longer tokens); "equal compute" = the standard's number of steps.

| tokenizer | prose bytes/token | prose bits/byte | code bytes/token | code bits/byte | code, unseen projects |
|---|---|---|---|---|---|
| standard: BPE inside GPT-2 words (HF) | 4.45 | **1.121** | 3.40 | **0.698** | **0.824** |
| plain BPE, tokens span words | 5.23 | 1.247 (+11.3%) | 5.04 | 0.769 (+10.2%) | 0.886 (+7.5%) |
| + recycling + space rule (replay) | 5.39 | 1.230 (+9.7%) | 5.03 | 0.764 (+9.5%) | 0.879 (+6.6%) |
| the same vocabulary, shortest parse | 5.55 | 1.199 (+7.0%) | 5.23 | 0.769 (+10.3%) | 0.885 (+7.3%) |
| + refinement (`refine=True`) | 5.59 | 1.210 (+8.0%) | 5.26 | 0.771 (+10.5%) | 0.884 (+7.3%) |
| `refine=True`, equal compute | 5.59 | 1.174 (+4.7%) | 5.26 | 0.713 (+2.2%) | 0.836 (+1.4%) |

- Fewer tokens do not give a better model here: the tokens are 26% / 55% longer, and harder to
  predict by a little more than that.
- **The loss comes with dropping word boundaries** (plain BPE across words is already +10–11%),
  not from recycling, the space rule, the shortest parse or refinement: those are neutral on
  code and recover a third of the loss on prose.
- More steps help the long-token models more (equal compute closes 40% of the gap on prose, 80%
  on code): their tokens are rarer and need more training. Whether the curves meet with longer
  training or a larger model is open.
- What the long tokens do give: 20–33% fewer steps for the same text, and more text per context.

Second round (same setup, one seed):

| | prose | code | code, unseen projects |
|---|---|---|---|
| standard, 3x the steps (12 passes) | **1.039** | **0.638** | **0.791** |
| `refine=True`, the same steps (15 / 18 passes) | 1.068 (+2.8%) | 0.660 (+3.4%) | 0.799 (+1.1%) |
| standard, 4 passes | 1.121 | 0.698 | 0.824 |
| word boundaries + recycling (`pretokenize="gpt2"`), 4 passes | 1.118 (−0.3%) | 0.696 (−0.2%) | 0.828 (+0.4%) |

- At equal compute the gap does not close with longer training: prose +4.7% → +2.8%, code
  +2.2% → +3.4% (unseen projects +1.4% → +1.1%). Tokens spanning words stay 1–3% behind.
- Recycling inside words is a tie with the standard (1% longer tokens on prose, same model).
- **Conclusion so far: bytes/token is not a proxy for model quality.** Bits per byte hardly
  depends on the tokenizer; tokens across words cost a few percent, and buy 20–35% fewer
  tokens (compute per byte, text per context).

**Open decisions for the user:**
1. **Language-model comparison.** Bytes/token on merges is close to what these move sets give;
   the open question is whether fewer tokens make a better model. Suggested next: a small LM on
   one GPU, ours (`refine=True`) against standard BPE at equal vocab, compared in bits per byte.
2. **Gaps.** No evidence at small scale that the complete action set helps, the freeze cost is
   uncalibrated, and templates cannot use the shortest parse. Options: stop; or build a
   shortest-derivation encoder with templates (large) to test them where merges are strong.
3. **Token selection on unseen text** (+1% on unseen code projects, −0.2–0.5% prose): keep as
   a script, or make it an option.

Server setup: `venv/` is a uv-managed Python 3.12.3 (`uv venv --python 3.12.3 venv`). CPU caps
work without systemd (`bench/run_limited.sh` pins with taskset; `threads=0` never means all
cores). **The small code corpus (`code`) here differs from the original PC's**; the larger
`pycode` corpus (`bench/prepare_pycode.py`) is pinned and reproducible.

Earlier (2026-12-20): 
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

### Result: is the freeze cost right? Counterfactual rollouts (step 2, first part)

`experiments/rules/freeze_check.py`: at every gap/counter add, fork the state, ban that rule in
the fork, train both to the end. Totals over 3 samples (64 KB, vocab 512), in tokens of the
training encoding; advantage > 0 = taking the rule made the final encoding shorter. Logs in
`bench/results/freeze_check/`.

| | gaps taken | estimated freeze cost | true future cost | advantage, training | advantage, held-out |
|---|---|---|---|---|---|
| code | 31 | 42 | +883 | −849 | −126 |
| code, words | 87 | 100 | −1346 | +1486 | −995 |
| prose, words | 29 | 46 | +177 | −81 | +35 |

- Plain code: the gaps taken cost ~20x their estimate; most were chosen with an estimated freeze
  cost of 0 and an immediate edge of ~1 token over the next merge.
- Code with word boundaries: gaps help training and hurt held-out by almost as much. The worst
  ones are templates from one table-like file (`·LATIN␣·LETTER`, `·->␣·C`): the bee-movie
  problem, not a freeze-cost problem.
- Counters: 5 decisions only; on code with words +458 tokens held-out over 3 decisions.
- Control (defer a merge by one step): final length unchanged in 96 of 97 cases, so the method
  is not noisy.
- Two holes in the estimate: (a) a unit with an argument never merges with its neighbours in
  the reference (the engine allows token + template), but only argument–constant pairs are
  counted; (b) "would still be merged" uses the count of the last merge given the free slots,
  which becomes the largest count when the vocab is full, so the freeze cost vanishes in the
  replace phase. Both exist as config flags `outer` / `rcut` (off by default).

### Result: pricing the dead end vs removing it (64 KB, vocab 512, contiguous samples)

Held-out bytes/token relative to merges + recycling, mean ± sd over 5 samples (higher = better);
all rows are merges + recycling + gaps + counters with the freeze cost.
Logs: `bench/results/rules_ref_variants/`, `rules_ref_ext/`, `freeze_check/*_outer_rcut_*`, `*_ext_*`.

| | code | code, words | prose | prose, words |
|---|---|---|---|---|
| baseline | −0.1 ± 0.5% | −0.4 ± 0.9% | +0.1 ± 0.2% | +0.2 ± 0.3% |
| `outer` (count the unit's outer pairs) | −0.1 ± 0.4% | +0.1 ± 1.0% | 0.0 ± 0.1% | +0.4 ± 0.1% |
| `ext` (extension merges) | 0.0 ± 0.4% | +0.2 ± 0.9% | +0.1 ± 0.3% | +0.3 ± 0.3% |
| `ext` + `outer` | −0.1 ± 0.4% | +0.3 ± 0.7% | 0.0 ± 0.1% | +0.4 ± 0.2% |

Rollouts for the gaps the policy takes (totals over 3 samples, tokens; advantage > 0 = right):

| | gaps | true future cost | advantage, training | advantage, held-out |
|---|---|---|---|---|
| code, baseline | 31 | +883 | −849 | −126 |
| code, `outer` + `rcut` | 27 | +285 | −330 | −57 |
| code, `ext` | 31 | −123 | +187 | +157 |
| code + words, baseline | 87 | −1346 | +1486 | −995 |
| code + words, `outer` + `rcut` | 82 | −896 | +1081 | −248 |
| code + words, `ext` | 78 | −769 | +822 | +1227 |

- `rcut` changes nothing (identical results in 3 of 4 groups).
- `outer` removes two thirds of the unpredicted cost on code by selection, but the estimate is
  still 21 tokens against a true 285: the cost is chains of future merges, which current pair
  counts do not show.
- **`ext` turns gap decisions from net losses into net gains, on training and on held-out text.**
  With extensions the dead end is gone and the future cost of a gap is negative on average.
  Up to 20 extension rules are learned on code with word boundaries, few elsewhere.
- End to end against merges + recycling everything is still within the spread at this size.
- Reference limitation: removing an `ext` rule inlines it flat (not back to head + neighbour),
  so its removal cost is pessimistic.

### Result: chunked samples and chunk frequency (64 KB as 32 chunks)

`--chunks 32`, configs with `dfM` (a candidate must occur in >= M chunks). Logs:
`bench/results/rules_ref_chunks/`. Held-out relative to merges + recycling, mean ± sd, 5 samples:

| | code | code, words | prose | prose, words |
|---|---|---|---|---|
| merges + recycling, df2 | +0.1 ± 0.4% | +0.1 ± 0.1% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| + gaps + counters | −0.2 ± 0.5% | +0.4 ± 1.4% | +0.1 ± 0.2% | +0.3 ± 0.2% |
| + gaps + counters, df2 | 0.0 ± 0.5% | +0.4 ± 1.3% | +0.1 ± 0.2% | +0.3 ± 0.2% |
| + gaps + counters, df4 | 0.0 ± 0.4% | +0.5 ± 0.9% | +0.1 ± 0.2% | +0.3 ± 0.2% |

- Chunk frequency is not a lever at this size: it lowers the training fit on code (up to −4%)
  without helping held-out; on prose every candidate already occurs in several chunks.
- Chunked samples are less erratic (held-out code 1.95–2.24 across samples instead of
  1.49–2.28) and should be the default for small-sample experiments.
- Code at 64 KB overfits regardless: training is 16–21% above held-out (prose: 1–2%). The
  reference regime is too small to settle generalization on code.

### Result: decision experiment in the engine (step 3)

`bench/decide.py`, logs in `bench/results/decide/`. 5 random samples per corpus (code 5 MB,
prose 32 MB), full held-out files. Held-out bytes/token relative to recycling on the same
sample, mean ± sd over 5 samples (higher = better); gaps always with freeze cost 1:

| corpus | vocab | recycling (abs.) | plain | recycling + gaps | recycling + gaps after 90% |
|---|---|---|---|---|---|
| code | 1024 | 2.875 | −3.5 ± 0.5% | +0.8 ± 0.1% | +1.0 ± 0.1% |
| code | 4096 | 4.253 | −2.6 ± 0.4% | +1.1 ± 0.5% | +1.4 ± 0.1% |
| code | 16384 | 5.846 | −2.9 ± 1.0% | +0.7 ± 0.5% | +1.0 ± 0.2% |
| code | 32768 | 6.487 | −1.4 ± 0.9% | +0.8 ± 0.4% | +0.8 ± 0.2% |
| prose | 1024 | 2.687 | −1.9 ± 0.2% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| prose | 4096 | 3.868 | −1.4 ± 0.3% | +0.1 ± 0.0% | +0.1 ± 0.0% |
| prose | 16384 | 5.249 | −0.5 ± 0.3% | +0.3 ± 0.0% | +0.3 ± 0.0% |
| prose | 32768 | 5.962 | −0.3 ± 0.2% | +0.4 ± 0.0% | +0.4 ± 0.0% |

- **Gaps beat recycling in every one of the 40 code and 30 prose (vocab >= 4096) runs**, so
  the effect is real. It is small: about +1% on code, +0.1–0.4% on prose.
- Recycling over plain BPE is the larger step on code (+1.4–3.5%); on prose it shrinks with the
  vocab (+1.9% at 1024, +0.3% at 32768), where gaps then add about as much again.
- The hand-set `gap_after=0.9` is still as good as or better than the freeze cost alone on code,
  with fewer templates (e.g. 160 vs 204 at 4096) and less time: Q̂ for early gaps is still too
  optimistic, as the reference rollouts showed.
- Cost: training time x3–5 with gaps (still seconds to two minutes), and Polish-notation
  encodings.
- Open question this does not answer: gaps together with word boundaries. The engine cannot
  combine them (`pretokenize` trains on unique words), and that is where the reference and the
  structure prototypes see the largest effects.

### Decisions after the decision experiment (user, 2026-12-20)

- **No word boundaries.** The target is the tokenizer without pretokenization; gaps + word
  boundaries in the engine is not pursued.
- **Optimize held-out bytes/token first.** The language-model comparison comes later, as
  "this tokenizer vs a standard one", with ablations after that.

### Result: measurement round, where is the headroom? (engine, no gaps, no word boundaries)

`bench/measure.py`, logs in `bench/results/measure/`; 3 samples (code 5 MB, prose 32 MB unless
stated), full held-out files, bytes/token, higher = better.

**Parse.** Vocabulary fixed (recycling); the encoder's op-log replay against the shortest
segmentation into the same tokens (dynamic program) and greedy longest match:

| corpus | vocab | replay | shortest segmentation | longest match |
|---|---|---|---|---|
| code | 4096 | 4.249 | 4.364 (+2.7%) | 4.175 (−1.8%) |
| code | 16384 | 5.819 | 6.032 (+3.7%) | 5.738 (−1.4%) |
| code | 32768 | 6.442 | 6.724 (+4.4%) | 6.369 (−1.1%) |
| prose | 4096 | 3.865 | 3.970 (+2.7%) | 3.901 (+0.9%) |
| prose | 16384 | 5.245 | 5.420 (+3.3%) | 5.308 (+1.2%) |
| prose | 32768 | 5.954 | 6.158 (+3.4%) | 6.023 (+1.2%) |

The gain is consistent (sd over samples <= 0.5 points), grows with the vocab, and is larger for
recycled vocabularies than for plain ones (plain: +2.2–3.5%), so it stacks with recycling.

**Minimum count** (2, 3, 5, 10, 20, 50): not a lever. Held-out is unchanged up to 5–10 and falls
beyond, because the vocab can no longer be filled. Best case +0.3% (code, 32768, min_count 3),
within the spread.

**Training sample size** (recycling, held-out):

| corpus | vocab | smallest | | | largest |
|---|---|---|---|---|---|
| code (1.25 / 2.5 / 5 / 10 MB) | 4096 | 4.032 | 4.180 | 4.249 | 4.264 |
| | 16384 | 4.967 | 5.494 | 5.819 | 5.966 |
| | 32768 | 5.164 | 5.818 | 6.442 | 6.737 |
| prose (4 / 16 / 32 / 128 MB) | 4096 | 3.819 | 3.864 | 3.865 | 3.878 |
| | 16384 | 5.095 | 5.214 | 5.245 | 5.285 |
| | 32768 | 5.665 | 5.903 | 5.954 | 6.018 |

- Code is data-limited: 5 → 10 MB gives +2.5% at vocab 16384 and +4.6% at 32768, and training
  is still 16–23% above held-out at 10 MB, which is all the code we have. Large-vocab code
  numbers need a larger corpus.
- Prose: 32 → 128 MB gives +0.3% / +0.8% / +1.1%, about what gaps give.
- Training has no op limit by default and runs until no action helps; nothing to sweep there.

Ranking of the levers for held-out bytes/token: shortest-segmentation parse (+2.7–4.4%), more
training data (code: several % at large vocab), gaps (+1% code, +0.1–0.4% prose), gap score
(~0.3), minimum count (0).

### Shortest parse: encoder done, training prototyped (user: go for both, 2026-12-20)

**Encoder** (`Tokenizer.encode(..., shortest=True)`, `csrc/segment.h`): done, tested against a
reference DP, ~3x faster than replay. Merge-only vocabularies.

**Code corpus** `pycode` (`bench/prepare_pycode.py`): 317 MB of Python from 56 PyPI sdists,
`pycode_val` = held-out files (16 MB), `pycode_valnew` = 9 held-out projects (23 MB).

**Training under the shortest parse** (`experiments/shortest/train.py`, logs in
`bench/results/shortest_train/`): vocabulary as state, re-parse after every batch of actions,
adds / replaces by their guaranteed bounds, then trial replaces judged by the true re-parse.
8 MB samples, 3 seeds, all numbers with the shortest-parse encoder; held-out bytes/token
(higher = better) and change relative to the engine's recycling vocabulary:

| corpus | vocab | engine plain | engine recycling | grown from bytes under the shortest parse | engine recycling, then refined under the shortest parse |
|---|---|---|---|---|---|
| prose | 4096 | 3.877 (−1.9%) | 3.954 | 3.921 (−0.8%) | 3.971 (+0.4%) |
| prose | 16384 | 5.282 (−1.1%) | 5.340 | 5.284 (−1.0%) | 5.379 (+0.7%) |
| pycode | 4096 | 3.779 (−2.4%) | 3.871 | 3.878 (+0.2%) | 3.893 (+0.6%) |
| pycode | 16384 | 4.990 (−1.6%) | 5.069 | 5.067 (0.0%) | 5.111 (+0.8%) |

- Refining the engine's vocabulary helps in all 12 runs, by +0.4–1.0% held-out, in 1–6 minutes
  of Python per run. Growing from bytes under the shortest parse (adds only, then replaces) is no
  better than the engine: the engine's interleaved recycling finds the better vocabulary.
- The bounds are conservative but sufficient: true gains are 25–50% above them, and the trial
  phase (replaces with a non-positive bound) adds only another ~10–25% of the refinement's gain.
- So the shortest parse is mostly an **encoder** gain (+2.7–4.4%); as a training transition it
  adds under 1% with this policy. A rewrite of the engine around it is not justified by this; a
  refinement phase after normal training is cheap and worth having.
- Recycling keeps its advantage over plain BPE under the shortest parse (+1–2.4%).

### Result: refinement in the engine (`refine=True`) and the larger code corpus

`Tokenizer.train(..., refine=True)` (`csrc/refine.h`, algorithm.md): exact shortest parse kept by
local re-parsing between cuts; verified against a from-scratch parse after every replace in the
tests. Logs in `bench/results/refine/` (32 MB samples, 3 seeds, one core; held-out bytes/token,
higher = better):

| corpus | vocab | recycling, replay | recycling, shortest parse | + refined | training time |
|---|---|---|---|---|---|
| prose | 4096 | 3.865 | 3.970 | 3.985 (+3.1% over replay) | 19 s → 24 s |
| prose | 16384 | 5.245 | 5.420 | 5.442 (+3.8%) | 25 s → 34 s |
| prose | 32768 | 5.954 | 6.158 | 6.179 (+3.8%) | 30 s → 42 s |
| pycode | 4096 | 3.928 | 4.047 | 4.068 (+3.6%) | 15 s → 19 s |
| pycode | 16384 | 5.234 | 5.415 | 5.437 (+3.9%) | 19 s → 27 s |
| pycode | 32768 | 5.882 | 6.098 | 6.118 (+4.0%) | 22 s → 31 s |

Refinement itself adds +0.3–0.5% over the shortest-parse encoder for 25–40% more training time.
On unseen projects (`pycode_valnew`) the gains are the same size (e.g. vocab 16384: 5.169 →
5.353 → 5.367).

Variants measured (8 MB, vocab 16384, one seed; held-out gain over the shortest-parse encoder,
refinement time):

| | prose | pycode |
|---|---|---|
| cover bound for the removal cost | +0.29%, 1.4 s | +0.43%, 1.4 s |
| exact removal cost (default) | +0.34%, 1.7 s | +0.44%, 1.7 s |
| + trials, stop after 8 failures in a row | +0.36%, 1.9 s | +0.45%, 2.0 s |
| + trials, 32 | +0.51%, 6.9 s | +0.53%, 7.5 s |
| cover bound + trials, 128 | +0.61%, 65 s | +0.63%, 26 s |
| cover bound + trials, 512 | +0.63%, 176 s | +0.66%, 77 s |

The trial phase (apply, undo unless shorter) finds more, up to about +0.65%, but only 1–2% of
trials succeed, so it costs 4–100x the refinement time for +0.1–0.3 points. It is off by
default (`refine_trials`). What is left is on the add side: the true gain of a new token exceeds
its pair count wherever its string occurs with another segmentation; finding those candidates
cheaply would be the next step if this is pursued.

Gaps on the larger code corpus (`bench/results/decide/pycode*`, replay encoder): recycling + gaps
is +0.8–1.0% over recycling at 32 MB and 128 MB, on held-out files and on unseen projects alike,
with sd <= 0.1; plain BPE is −0.9 to −1.9%. With 128 MB, training and held-out differ by only
0–2% (the stdlib corpus: 10–23%), so `pycode` is the code corpus to use from now on.

Open: gaps and the shortest parse cannot be combined yet (shortest derivation with templates),
so today it is either +1% (gaps) or +3–4% (shortest parse + refinement).

### Result: calibration against SentencePiece, and the space rule (`space_prefix`)

`bench/calibrate.py`: vocabularies of SentencePiece (BPE and unigram, trained without splitting
on whitespace) get the same token budget and are scored with our shortest-parse encoder.
Held-out bytes/token, **higher = better**, 32 MB, mean of 2 samples (the samples agree within
0.3 points), relative to recycle + refine (absolute values in its row). Raw:
`bench/results/calibrate/`.

| | prose 4096 | 16384 | 32768 | pycode 4096 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| plain | −2.2% | −1.2% | −1.0% | −3.4% | −2.5% | −1.9% |
| recycle + refine | 3.984 | 5.439 | 6.175 | 3.977 | 5.302 | 5.946 |
| SentencePiece BPE | +0.4% | +0.8% | +0.8% | −7.9% | −7.5% | −6.5% |
| SentencePiece unigram | +0.1% | −3.9% | −6.9% | −11.6% | −9.5% | −8.5% |
| plain, `space_prefix=True` | +0.5% | +0.9% | +0.9% | −7.9% | −7.5% | −6.3% |
| recycle + refine, `space_prefix=True` | **+3.3%** | +2.6% | +2.2% | −5.8% | −5.3% | −4.4% |
| recycle + refine, `space_prefix="word"` | +3.0% | **+2.8%** | **+2.3%** | −1.6% | −0.9% | −0.8% |

- SentencePiece's plain BPE beat our best on prose. The whole difference is its rule that no
  piece ends in a space: our plain BPE with that rule (`space_prefix=True`: no merge may create
  a token ending in a space, except a run of spaces) reproduces its numbers on both corpora.
- On prose the rule stacks with recycling and refinement: +2.2–3.3% over the previous best, and
  the training score improves as well. Without it the greedy policy splits its budget between
  two conventions (`word ` and ` word`) for the same thing.
- On code the rule costs 4–6%. Restricted to spaces after a word byte (`"word"`: `word ` is
  forbidden, `, ` and newline + indentation are not) the prose gain stays and the code loss
  shrinks to 0.8–1.6%, but it remains a loss. So it is a per-corpus option, off by default.
- Top-down pruning (unigram) is behind everywhere except the smallest prose vocabulary: not
  the missing lever.
- The policy does **not** mix conventions (first reading, wrong): unconstrained, 10656 of
  16384 prose tokens end in a space and 22 start with one. Greedy merging always attaches the
  space to the end of words (`e`+space is the most frequent pair). The two conventions differ
  in value, by corpus (8 MB, vocab 16384, recycle + refine): space never starts a token +0.5%
  prose / −1.0% code; space never ends a token +2.65% / −4.9%.

### Result: the convention chosen by rollout (user: price it, don't forbid it)

A local Q̂ term cannot see the convention: it is fixed by the first merges and pays off
thousands of merges later. A position-consistency term (value of a merge discounted by how
much its edge bytes sit at the other token edge elsewhere) changed nothing (±0.3% at weights
0.1–1) and was removed. What works is estimating the value of the constraint by rollout
(`experiments/convention/search.py`): for the 8 most frequent bytes, train plain BPE on a 2 MB
sample with and without "byte c may not end / start a token" (`ban_end` / `ban_start`, general
form of `space_prefix`), score on other training text, keep the best if it gains ≥ 0.3%,
repeat. Then one normal training with the chosen bans. 32 MB, recycle + refine, held-out
bytes/token (**higher = better**), 2 samples; raw: `bench/results/convention/`.

| | prose 4096 | 16384 | 32768 | pycode 4096 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| free | 3.984 | 5.439 | 6.175 | 3.977 | 5.302 | 5.946 |
| bans chosen by rollout | 4.117 (+3.3%) | 5.582 (+2.6%) | 6.312 (+2.2%) | 3.977 (0) | 5.305 (+0.1%) | 5.948 (0) |
| search time (training time) | 20 s (20 s) | 25 s (28 s) | 32 s (33 s) | 10 s (17 s) | 20 s (23 s) | 25 s (28 s) |

Prose: "space never ends a token" chosen in 6 of 6 runs, the full gain of the hand-made rule.
Code: nothing chosen in 4 of 6 runs, `ban_end "i"` in 2 (+0.1%, noise level), so no loss. The
search works on a fixed-size sample, so its time does not grow with the corpus.

Follow-up (2026-12-21): the same search over the 14 most frequent bytes that are not letters
or digits (newline, `. , _ ( ) = : - "` …), with the default space rule in force, 32 MB, vocab
16384, 2 samples per corpus: no further convention. Best single candidates gain 0.0–0.2% in
the rollout (below the 0.3% threshold) and nothing is chosen on code. The space between words
is the only edge convention worth having on these corpora. Raw: `bench/results/convention/punct_*`.

**Decision (user, 2026-12-20):** no rollout search in `Tokenizer.train`. The convention is the
fixed rule "a space never ends a token" (`space_prefix=True`); the search stays an experiment
script (it is a side pass, outside the per-step Q̂). The default is the variant that loses
least on code, `space_prefix="word"` (prose +2.3–3.0%, code −0.8–1.6% at 32 MB). The bench
scripts keep the rule off unless asked (`--space-prefix`), so recorded results reproduce.

### Result: scale check (`bench/scale.py`, vocab 65536, recycle + refine + space rule "word", 8 threads)

| corpus | MB | time | peak memory | held-out bytes/token (higher = better) |
|---|---|---|---|---|
| prose | 64 | 96 s | 5.0 GB | 7.100 |
| prose | 200 | 282 s | 13.6 GB | 7.162 |
| pycode | 64 | 99 s | 4.5 GB | 6.611 |
| pycode | 128 | 190 s | 8.2 GB | 6.694 |
| pycode | 317 | 449 s | 18.4 GB | 6.706 |

Time and memory grow linearly: about 1.4 s and 60 MB of memory per MB of corpus, so 1 GB
would take about 25 minutes and 60 GB. Memory is the limit, not time (about 60 bytes per corpus
byte: the linked-list parse plus position lists). Refinement stays a small share (1.2–2.2k
replaces; the 2 GiB buffer limit was not reached). Held-out gains flatten beyond ~128 MB at this
vocab size. Raw: `bench/results/scale/`.

### Result: the complete one-argument action set in the reference (64 KB, vocab 512)

Actions of `docs/actions.md` in `experiments/rules/rules.py` (`ext`, `fill`, `nest`, `crep`,
`ffreeze`, `space`; `full` = the first five). 3 samples of 16 chunks, held-out bytes/token
relative to merge+rec (**higher = better**), per sample and mean. Raw:
`bench/results/rules_ref_full/`, rollouts `bench/results/freeze_check_full/`.

| config | pycode | prose |
|---|---|---|
| merge+rec+space | −1.4 −1.9 −1.6 (−1.7%) | +1.1 +1.0 +0.2 (+0.8%) |
| merge+rec+full (no gaps: constituent replaces only) | 0.0 0.0 −0.3 (−0.1%) | 0.0 +0.1 0.0 (+0.1%) |
| merge+rec+gap | +0.6 +0.5 −0.2 (+0.3%) | +0.1 +0.2 0.0 (+0.1%) |
| + ext | same (+0.3%) | same (+0.1%) |
| + ext + fill | identical to + ext | identical to + ext |
| + ext + fill + nest + crep | +0.6 +0.4 −0.3 (+0.2%) | +0.1 +0.4 0.0 (+0.2%) |
| + ffreeze (= gap+full) | +0.6 +0.6 −0.3 (+0.3%) | −0.9 −0.4 −0.9 (**−0.7%**) |
| gap+full+space | −1.5 −1.7 −1.2 (−1.5%) | −2.5 −5.4 −3.2 (**−3.7%**) |

- At this scale the new actions change nothing: 8 gap rules on code, 1–2 on prose; a fill is
  never worth a slot unless the freeze cost is lowered.
- **Fill-aware freeze cost (`ffreeze`) is refuted on prose**: it lowers the freeze cost, more
  gaps are taken (4 gaps, 13 fills) and the result is 0.7% worse, also on the training text
  (−1.1%). Arguments frequent enough to be filled are not free.
- **Space rule with templates is bad** (prose −3.7%, alone +0.8%): the policy routes around the
  forbidden `word·` merges with templates (`·␣·`, 7 extensions, 11 fills). The rule would have
  to cover templates differently; not pursued until templates pay at all.
- Rollouts on code (3 samples): old gap set and full set end at the same held-out value
  (2.014 / 2.061 / 2.120 vs 2.014 / 2.060 / 2.122). With the old set a gap add was right in
  88–100% of forks (mean advantage +10 to +30 tokens), i.e. no hidden cost on these chunked
  samples; the earlier +883 came from contiguous samples.
- **256 KB, vocab 1024, 32 chunks, 3 samples** (`bench/results/rules_ref_full_256k/`), relative
  to merge+rec: old gap set −0.04% pycode (32–37 gaps) / −0.01% prose (1–6 gaps); complete set
  without `ffreeze` +0.02% / −0.01% (0–1 fills, 0–3 extensions learned); with `ffreeze` −0.6%
  / −0.8% (19–51 fills). Four times the data and twice the vocab change nothing: gaps are a tie
  with merges + recycling in the reference, the new actions are hardly ever chosen, and
  lowering the freeze cost so that they are makes the result worse.

### Result: are the estimated costs calibrated? Rollouts per action type (64 KB, vocab 512)

`freeze_check.py --all`: at every add that is not a merge and at every replace, fork, ban that
action, let the policy take its next choice, train both to the end. A = true advantage of the
action in tokens of the final training encoding (> 0: it was right). 3 samples per corpus,
action set gap+ext+fill+nest+crep. Raw: `bench/results/calibration/`.

| action | forks | result |
|---|---|---|
| replace (constituent or unrelated), merges | 334 | A = 0 in 96% of the forks, mean within ±0.3 tokens. Which replace is taken when does not change where training ends. |
| add gap, pycode | 18 | A = +19.5, +9.7, −27.3 per sample (right in 67%, 83%, 50%); true future cost +1, +1, +34 against estimates 11, 5, 4 |
| add gap, prose | 7 | A = −28.5, −13.0 (right in 50%, 20%); true future cost +43, +16 against estimates 13, 1 |
| add ext / fill | 1 / 0 | too rare to say |

- **Slot value and the choice among replaces need no tuning**: banning a replace almost never
  changes the outcome, the policy reaches the same vocabulary another way.
- **The freeze cost is not calibrated and cannot be from this**: the true future cost of a gap
  varies between 0 and 10x the estimate from sample to sample, and the true advantage of adding
  a gap is scattered around zero (positive on two code samples, negative on one and on prose).
  At this scale a gap add is close to a coin flip.

### Result: against the standard setup (`bench/standard.py`)

Standard = byte-level BPE with GPT-2 pretokenization (merges stay inside words), trained with
HuggingFace `tokenizers` on the same 32 MB sample, each side with its own encoder. Held-out
bytes/token (**higher = better**), 2 samples, relative to the standard. Raw: `bench/results/standard/`.

| | prose 4096 | 16384 | 32768 | pycode 4096 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| standard (word-bounded BPE) | 3.562 | 4.444 | 4.742 | 2.990 | 3.384 | 3.520 |
| ours: plain BPE, no word boundaries | +7.3% | +17.8% | +25.4% | +25.4% | +48.1% | +60.1% |
| + recycling | +8.5% | +18.0% | +25.5% | +28.1% | +50.6% | +62.2% |
| + shortest parse + refinement | +11.9% | +22.4% | +30.2% | **+33.0%** | **+56.7%** | **+68.9%** |
| + space rule (the default) | **+15.3%** | **+25.8%** | **+33.2%** | +30.8% | +55.2% | +67.6% |

Most of the distance to the standard is the missing word boundary (tokens span words); our
own additions are worth 6–8 points on prose and 5–9 on code on top of it. This is the
comparison the later language-model test has to judge: fewer tokens are only worth it if the
model predicts them about as well. (`tokenizers` 1.0 has no trainers any more: pinned `< 1`.)

### Result: two refinement ideas that did not work (8 MB, vocab 16384, one sample)

- **Exact gain for the added token** (`exact_add`: dry-run re-parse for the top 4–64 pairs, take
  the best): identical results to taking the most frequent pair (prose +0.84% either way,
  pycode +0.45% vs +0.42% over the unrefined vocabulary). The pair count already is the gain;
  strings that also occur under another segmentation are too rare to matter. The earlier guess
  that the trial phase's extra gain sits on the add side was wrong.
- **Overshoot, then prune** (`overshoot`: train 1.25–3x the tokens, remove the cheapest under
  the shortest parse, refine): on the *training* text it ends slightly worse than training to
  the target size directly (prose 5.699 → 5.676 at 2x), so the larger vocabulary does not supply
  better candidates. Held-out: prose unchanged (+0.0–0.1%), pycode +0.5–0.7%: a
  generalization effect, followed up below.

### Result: selecting tokens on unseen text (`bench/generalize.py`, 32 MB, 3 samples)

Train 1.5x the tokens on half A of the sample, prune to the vocab size under the shortest parse
of half B (text the training did not see), refine on all of it. Held-out bytes/token
(**higher = better**) relative to normal training on all of it. Raw: `bench/results/overshoot/`.

| | 4096 | 16384 | 32768 |
|---|---|---|---|
| pycode, held-out files of the training projects | +0.2% | +0.2% | +0.1% |
| pycode, unseen projects | +0.4% | +0.9% | +0.9% |
| pycode, unseen projects, A and B from different projects | | +1.0% / +0.7% | +1.1% / +1.0% |
| prose | −0.5% | −0.2% | 0.0% |
| training text (pycode) | −0.4% | −1.9% | −3.8% |

The gain on unseen projects is consistent (17 of 18 runs at the two larger sizes positive,
+0.2 to +1.3%) while the fit to the training text drops by 2–4%: tokens chosen on unseen text
transfer better. It is small, limited to out-of-distribution code, and costs prose up to 0.5%.
A and B from different projects is not better than alternating chunks; 2.5x overshoot is not
better than 1.5x. Kept as `bench/generalize.py` (not in `Tokenizer.train`): a regulariser for
one situation, not a general improvement.

### Direction (agreed 2026-12-20)

Recycling is the only robust win so far; gaps are +1.5–2% at best (engine, vocab 4096) and a tie
in the reference. In order:

Status: 1 done (helps, see above), 2 done (chunks yes, chunk frequency no), 3 done (gaps win
consistently but by about 1% on code, less on prose). What follows from 3 is undecided.

1. **Extension merges in the reference**: a merge of a token with a unit that has an argument,
   keyed by the head (`[G x] C` → template `A x B C`, and `C [G x]`). Removes the dead end at
   the unit boundary instead of pricing it, and brings the reference in line with the engine.
   Recheck with `freeze_check.py`. (If the `outer` variant shows the boundary is not where the
   cost is, this drops in priority.)
2. **Generalization, for all rule types**: (a) draw training samples as many small chunks across
   the corpus instead of one contiguous slice (a 64 KB slice is a handful of files); (b) chunk /
   document frequency as a candidate condition (a rule must occur in >= m chunks).
   Class-restricted holes only if held-out still lags after that.
3. **Decision experiment in the engine** at realistic vocab sizes (4096+): do gaps (+ counters)
   beat recycling clearly? If not, structure rules do not pay for their complexity.
4. Open from before: the 256 KB round (running), then counters in the engine (run histogram
   `H[x][L]`, see git history of this file) only if 3 says yes.

Not now: back-references (saving is `c(x) − 1`, zero for argument-free units; a span copy would
be LZ77, a different design), case / space modifiers (only pay under a tight vocab), long gaps
(multiply a cost we cannot estimate for one hole), more counter work.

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
