# Algorithm

This document describes the C++ engine: an efficient implementation of the least-cost policy of
the MDP in [framework.md](framework.md), for the actions *add merge*, *add gap*, *remove* and
*replace* (= recycle). The decision rule below is its Q̂: the exact immediate change in length
plus the slot-value estimate (and, for gaps, the freeze cost / unlock gain).

PrunedBPE is byte-level BPE where a learned token can be **recycled**: deleted (its
occurrences are expanded back into the parts it was made of) so that its vocab slot can hold
a more useful token. The objective is the usual one, the length of the encoded training corpus
at a fixed vocab size, but unlike BPE the vocabulary is not frozen once a token is created.

## Operations

Training produces an op log; everything else (the vocabulary, encoding) is derived from it.

| op | effect on the corpus |
|---|---|
| `MERGE a b -> z` | every non-overlapping adjacent `a b` (greedy, left to right) becomes `z`; `z` is a fresh id |
| `DELETE k` | every remaining `k` is replaced by its *expansion*: its two parts, with parts that were deleted earlier expanded recursively |

Internal ids are never reused: a recycle is `MERGE a b -> z` followed by `DELETE k`, and costs
no vocab slot because one token appears and one disappears. The exported vocabulary numbers
the surviving tokens consecutively (bytes `0..255`, then learned tokens in creation order).

## Counting

The corpus is a doubly linked list over flat arrays. For every pair we keep an exact count and
a lazy list of positions; for every token a count and a lazy list of positions.

Exact means: `count(a, b)` is the number of merges `MERGE a b` would perform. For `a != b` that is
the number of adjacencies; for a run of `L` identical tokens it is `floor(L/2)`. Every edit
(merge of one occurrence, expansion of one occurrence) is a local *replace segment* operation:

1. extend the segment to the surrounding runs, subtract that stretch's contribution,
2. rewrite the segment,
3. add the stretch's contribution back, recording positions of adjacencies that are new.

Because counts are exact, the change in corpus length of every op is known before it is
applied, and the trainer asserts that the prediction holds. Pair-count maxima come from lazy
max-heaps (an entry is pushed whenever a count changes; stale entries are skipped on pop).

## Choosing the next op

This is the policy: every op's immediate cost is exact (the engine predicts and asserts the length
change), and the comparisons below add the slot-value estimate. Let `g(P)` be the count of pair `P`, `P1`/`P2` the best and second-best pair, and for a learned
token `k` with expansion length `len(k)`:

* deleting `k` costs `c(k) = (len(k) - 1) * count(k)` extra tokens;
* recycling `k` into `P` has net gain `net(k, P) = g(P) - (len(k) - 1) * (count(k) - m * g(P))`,
  where `m` is how often `k` occurs in `P` (occurrences swallowed by the merge are not expanded).

**Vocab full.** Spending a slot is impossible, so the only moves are recycles; take the one
with the largest `net`, as long as `net >= min_recycle_gain`. Every such op strictly shortens
the corpus, so this phase terminates.

**Vocab not full.** Compare two ways of spending one slot:

* new token `P1`: gain `g(P1)`;
* recycle `k` into `P`, then use the slot for the best remaining pair: gain `net(k, P) + g(best pair != P)`.

Recycle if that is larger. For `P != P1` this is simply `net > 0`. For `P = P1` it means
`g(P2) > c(k)`: `k` is worth less than the token the freed slot buys. (Recycling first is not
free: it uses up the best pair at a discount.)

Candidates are found without scanning the vocabulary:

* *replace*: the token with the smallest `c(k)` (min-heap), recycled into `P1` (or `P2` if `k`
  is part of `P1`);
* *extend*: recycle `k` into its most frequent left or right neighbour pair, i.e. turn `th` into
  `the` and expand the remaining `th`s. Per-token heaps give each token's best neighbour pair,
  and a heap over tokens gives the best extension overall.

Every pair a token is created from must have count `>= min_count`, recycled or not. Without
that, extensions memorize long unique strings one byte at a time (each step saves a token).

## Encoding

Encoding replays the op log on the input. Naively that costs `O(ops * n)`; instead a min-heap
holds pending events keyed by `(op index, byte offset)`:

* an adjacency `a b` created at time `t` schedules the first `MERGE a b` with index `> t`;
* an occurrence of a token that is deleted later schedules that `DELETE`.

Events are validated when popped. Within one op, events run left to right, which reproduces
greedy run handling. The result equals what training did to the same text (tested), in
`O(n log n)` independent of vocab size.

## Gap tokens (experimental)

With `gaps=True` the trainer also counts **skip-pairs** `(a, _, b)` over three consecutive units
and may perform a `GAP a b -> z` op: every `a x b` becomes the unit `z(x)`. `z` is a *template*
`a␣b` (arity 1), and the unit `x` sits in its hole. A unit is a token plus, for templates,
the unit in its hole. Encodings are trees written in prefix order, so `z(x)` is `z` followed by
the tokens of `x`. `a x b` → `z x` saves one token per occurrence, like a pair merge, so both
kinds of candidate compete on counts.

* **Hole = exactly one unit.** The unit in a hole is frozen: it has no neighbours, so it never
  merges again. Content becomes bracketable only once it has merged into a single token.
* **Templates combine with pairs:** `f` + `(␣)` gives `f(␣)`. Arity stays <= 1: a merge that would
  give a token two holes is not a candidate.
* **Fixpoint:** a gap op is applied repeatedly at the leftmost occurrence until none is left,
  including occurrences it creates itself. One `(␣)` token therefore collapses any nesting:
  `((x))` → `z z x`. The encoder schedules gap events with rank `>= t` (instead of `> t`) to
  reproduce this.
* **Counts:** skip-pair counts include overlapping occurrences (`a a b b`), so for gap ops the
  length change is only bounded, not predicted exactly. Pair counts stay exact.
* **Decoding:** a template emits its prefix and leaves its suffix pending; a plain token completes
  the unit and closes all pending holes of the chain.
* **Deleting templates (recycling).** A gap token expands to `[a, HOLE, b]`: deleting an occurrence
  `z(x)` releases `x` back into the sequence, unfrozen. A pair template like `f(␣)` expands to
  parts of which one is a template, and that part takes over the hole content.
* **Tokens inside holes.** Training never deletes a token that currently sits in a hole (it
  would put several units into one hole); such tokens are not recycling candidates, so length
  predictions stay exact. On unseen input the encoder can still meet that case. It then
  unfolds the enclosing templates, outermost first, one level at a time, until the occurrence
  is top-level, and expands it. This rule is deterministic, and on training text it never fires,
  so replay stays exact.

**Myopia, and `gap_after` (legacy).** In MDP terms ([framework.md](framework.md)), scoring a
gap by its immediate gain alone is a wrong Q̂. `gap_after` was the first fix: it sets the cost
of every gap action to infinity until a fraction of the vocab is used, a hand-set cost term with
no estimate behind it. The freeze cost below replaces it and is the default in the Python API
(`gap_after=0`, `gap_freeze_weight=1`); `gap_after` stays for comparison.

A gap merge and a pair merge both save one token now, but the gap
also freezes its middle unit and so blocks future merges. Greedy counting cannot see that.
Gaps allowed from the start pick byte-level patterns (` ␣ ` inside indentation, `obje␣t`) and
make held-out compression of code 42% *worse*. Letting gaps compete only once the vocab is 90%
full turned this into a gain, because units are then mostly words and identifiers; the freeze
cost gets the same result without the threshold.

**Freeze cost / unlock gain (`gap_freeze_weight`).** The estimated future-cost term of gap
actions (and of deleting templates), replacing `gap_after`.
Call a pair *mergeable* if its count is at least the cut: the estimated count of the last merge
that will still be made (the R-th largest pair count, R = free vocab slots; recomputed every 1024
ops). Then:

* A gap merge `a x b → G(x)` freezes `x`. For each occurrence, the mergeable pairs among `(a, x)`
  and `(x, b)` are lost. The value of the gap is reduced by `weight × count × mean lost pairs`,
  estimated from up to `gap_sample` occurrences. The raw count stays an upper bound, so only the
  top 4 gap candidates are scored.
* Deleting a template releases its hole contents. Each released `x` forms `(l, x)` and `(x, r)`
  with the template's parts around the hole. These pairs receive all released occurrences at
  once, so their counts are taken as current count plus the released share. The mergeable ones
  are credited as `weight × occurrences` on top of the deletion's net gain. Every live template
  is a recycling candidate.
* Both estimates are cached and refreshed every 32 ops. They change slowly, and recomputing
  them every step dominated training time.

These are estimates: they change which ops are chosen, but every op's effect on the sequence is
still exact (and verified in the tests).

## File format

JSON: `{"format": "prunedbpe", "version": 1, "meta": {...}, "ops": [[a, b], [k], [a, b, "gap"], ...]}`,
where `[a, b]` is a merge and `[a, b, "gap"]` a gap merge (ids assigned consecutively from 256 in
op order), and `[k]` a deletion, all in internal ids.

## Shortest-segmentation encoder

`Encoder::encode_shortest` (merge-only vocabularies): the fewest tokens of the final vocabulary
that cover the text. A trie over the tokens' byte strings (root children indexed directly, deeper
edges hashed by (node, byte)); `best[j]` = fewest tokens covering the first j bytes, relaxed from
every position i along the trie path of `text[i:]`; O(n · longest token). Ties: the longest last
token, then the lowest id (two tokens can have the same bytes, e.g. `(a, bc)` and `(ab, c)`; only
the lowest id is ever emitted). It needs the vocabulary only, not the op log, and runs about 3x
faster than the replay (11 vs 3.5 MB/s on code, vocab 16384, one thread).

## Refinement under the shortest parse (`refine=True`, `csrc/refine.h`)

After normal training, the vocabulary is improved with the parse the shortest-segmentation
encoder uses. State = vocabulary; parse = shortest segmentation of the training corpus, kept
exactly; action = replace token k by the concatenation of two adjacent tokens (a, b), taken while

    count(a, b) - count(k) * (cover(k) - 1)  >=  min_recycle_gain

(`count(a, b)`: adjacencies in the current parse, a guaranteed gain; `cover(k)`: the fewest other
tokens that spell k, so the second term is the most a removal can cost). By default the removal
cost is not this bound but exact: a dry-run re-parse, without k, of the segments that hold k's
occurrences (cheap, the candidates are rarely used tokens). With the exact cost a replace can in
principle fall short (removing k may break up some (a, b) adjacencies); it is then undone. k is
the cheapest of the 64 least used tokens, (a, b) the most frequent pair (lazy max-heap).
Optionally (`refine_trials`), once no replace is predicted to gain, the best candidate is applied
anyway and undone unless the parse got shorter; about 1–2% of such trials succeed, so this is
slow for what it finds. Undo works because the shortest parse is a function of the vocabulary:
the new token is removed, k re-inserted, the affected segments parsed again. Each replace is appended
to the op log as `DELETE k`, `MERGE (a, b)`, so the file format is unchanged; the tokenizer's
meta says `parse: shortest` and `encode` then defaults to the shortest parse.

Local updates. A position is a **cut** if no vocabulary token matches the text across it. Every
parse has a boundary at every cut, so the shortest parse is the concatenation of the shortest
parses of the segments between cuts, and these are short (6–16 bytes on average, measured on
prose and code at vocab 4096–32768). A replace therefore only re-parses the segments that contain
an occurrence of k in the parse (from per-token position lists, validated lazily) or of the new
token's string anywhere in the text (found by `memchr` on the string's rarest byte + `memcmp`;
the cuts inside such an occurrence are cleared first). Token counts, pair counts and the length
change by exactly the difference between the old and new tokens of those segments, including the
two pairs across the segment's ends. Cuts created by removals are not added back, which only
makes later segments a little longer. `Refiner::verify()` compares everything with a parse from
scratch; the tests call it after every single replace.

Cost: the initial shortest parse and pair count of the corpus (multithreaded parse), then per
replace one string search over the corpus and a few hundred small segments. Measured on 32 MB,
one core: +3–10 s on top of 15–30 s of training (vocab 4096–32768), for 60–450 replaces.


## Space rule (`space_prefix`)

A constraint on the merge actions, checked in the one predicate that says which pairs may merge
(`pair_ok`, and the same test on refinement's candidates). Default `"word"`: a merge may not
create a token that ends in a space following a word byte (letter, digit, `_`, non-ASCII), so
the space between words belongs to the next word. `True` forbids every token ending in a
space except runs of spaces; `ban_start` / `ban_end` are the general per-byte form. The rule
only restricts training: the vocabulary and the encoders are unchanged, old files load as before.
