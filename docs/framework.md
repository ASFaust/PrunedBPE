# Framework: tokens as rules, decisions as costs

This is the model every feature should fit into. It separates two questions:

1. **What actions are allowed?** (this document's first half: rules, arity, the action set)
2. **How are actions scored against each other?** (the second half: the cost of each decision,
   with the exact gain separated from the heuristic corrections, which are the tuning knobs)

How the engine computes these numbers efficiently is in [algorithm.md](algorithm.md).

## Tokens are production rules

The vocabulary is a grammar. Every token is a rule with an **arity** (number of parameters) and a
**body**: a short sequence of constants (tokens) and parameter occurrences.

| rule type | arity | body | generic over | status |
|---|---|---|---|---|
| byte | 0 | the byte | | always present |
| merge | 0 | `A B` | (specific to A, B) | engine |
| gap (template) | 1 | `A x B` | the filler x | engine |
| counter | 1 | `x x … x` (n times, n ≤ K) | the repeated unit x | prototype only |
| long gap | n | `A x₁ … xₙ B` | the n fillers | idea |

An encoding is written in **prefix order** (Polish notation): a token is followed by exactly as
many complete units as its arity. A *unit* is a token together with its arguments. Prefix order
with fixed arities is uniquely decodable, so no delimiters or scopes are needed:

    A A A B        with R3(x) = x x x          ->  R3 A B          units: [R3 A] [B]
    f ( a ) ;      with G(x) = "( x )"          ->  f G a ;         units: [f] [G a] [;]

**Arguments are frozen.** Rules apply to sequences of complete units. Once `A` is the argument
of `R3`, the pair `(A, B)` in `A A A B` is not a pair of units; the pair at that spot is
`([R3 A], B)`. This is what keeps every rule's scope unambiguous. Its price is the freeze cost
below.

**Word boundaries** (optional) constrain only arity-0 rules: merges never cross a pretokenization
boundary, so words stay intact. Rules with parameters may span words: their job is structure.

## The training state and the action set

The state is the current **parse** of the corpus under the live rules (a sequence of units), the
set of live rules, and the vocabulary budget V. Each step chooses one action:

- **add** a rule into a free slot;
- **remove** a rule (inline it everywhere: its occurrences are replaced by its body, arguments
  re-exposed) and free its slot;
- **replace** = remove + add in one step (recycling).

Candidates for *add* come from one count table over the current parse, with one entry kind per
rule type:

| pattern counted | candidate rule |
|---|---|
| adjacent units `(a, b)` | merge `a b` |
| skip pair `(a, _, b)` (any unit in between) | gap `a x b` |
| run of n equal units, for any unit, per n ≤ K | counter `R_n` |
| `(a, _ⁿ, b)` | long gap |

Merges and gaps are specific to their constants, so their counts are per pair. A counter is
generic: its count sums over all repeated units, which is why counters can be *learned* like
everything else instead of being preallocated or applied as a separate pass.

## The cost of each decision

All quantities are in tokens of the training encoding (the length L of the parse, counted in
tokens). An occurrence of a unit `u` costs `c(u)` tokens: 1 for its head plus its arguments.

### Exact part (what the action does to L now)

Adding rule r saves, per occurrence, the tokens of the matched units minus the new unit:

| rule | before | after | saved per occurrence |
|---|---|---|---|
| merge `A B` | 2 | 1 | 1 |
| gap `A x B` | 2 + c(x) | 1 + c(x) | 1 |
| counter `R_n`, on x | n·c(x) | 1 + c(x) | (n−1)·c(x) − 1 |
| long gap, arity n | 2 + Σc(xᵢ) | 1 + Σc(xᵢ) | 1 |

Removing rule k costs the reverse for each of its occurrences (an inlined body is longer by what
the rule saved). Occurrences of k that sit inside other rules' bodies or arguments are handled by
rewriting those (see [algorithm.md](algorithm.md)).

Interactions are part of the exact cost: removing k also changes the candidates that involve k
(a replace must not count occurrences that the removal destroys), and overlapping occurrences of
one pattern are counted as the number that can actually be applied.

### Heuristic part (what the action does to the future)

Greedy steps only see L now. Everything below estimates what an action changes about future
steps; these are the knobs to tune, and each should be stated as a cost in the same unit.

- **Slot value (opportunity cost).** A slot used now is not available later. While the vocab is
  growing, an add competes with the best alternative use of the slot; a replace must beat
  "add the best candidate into a fresh slot". Current estimate: the gain of the next-best
  candidate.
- **Freeze cost / unlock gain.** An argument cannot form pairs across the rule's body, so adding
  an arity ≥ 1 rule loses future merges its arguments would have made with their neighbours;
  removing it gives them back. Current estimate (`gap_freeze_weight`): the pairs that would
  still be merged before the budget runs out (count at least the estimated last merge's count).
- **Generalization.** A rule that only fits one stretch of text (the "bee movie" problem) pays
  off on the training parse but not on unseen text. Current knob: a minimum count
  (`min_pair_count`); candidate replacement: document frequency.
- **Parse mismatch.** The encoder parses unseen text by replaying rules in training order; it
  may parse differently than an optimal parse would. Not estimated yet.

## Lessons so far (held-out bytes/token, higher = better)

- Merges + recycling (remove/replace) beat plain BPE everywhere: [plan.md](plan.md).
- Gaps without the freeze cost hurt badly (code −42%); with a crude delay (`gap_after`) or with
  the freeze cost they help code by ~1.5–2% on top of recycling. The freeze cost replaces the
  delay without beating it.
- Prototype on top of word-bounded BPE (`experiments/structure/`): structure rules over whole
  words recover much of what word boundaries cost on code (3.45 → 4.14 at vocab 4096) and gain
  on prose (3.62 → 3.87). Counters as a separate pass outside the learning added almost nothing;
  hole lengths as separate rules mostly learned function-word frames (`the ␣3 of`), not
  delimiters. Both point to the same gap: counters and gaps need to be candidates scored inside
  one action space, with their side effects in the cost, not passes bolted on.
- Reference implementation (`experiments/rules/`): scored without the freeze cost, gaps and
  counters make the result 10–16% worse; with it they are at least neutral. So the freeze cost is
  not an optional extra but part of the cost of every rule with an argument, and comparisons of
  action types must always include it.
