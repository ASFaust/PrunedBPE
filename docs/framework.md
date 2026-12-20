# Framework: Polish-notation tokens, learned as an MDP

This is the model every part of PrunedBPE fits into. In one paragraph:

> A tokenization is a set of **rules** (tokens), each with an arity, and a text is encoded as a
> sequence of tokens in **Polish (prefix) notation**. Learning the tokenization is a
> **Markov decision process**: the state is the current rule set together with the current parse
> of the training corpus; an action adds, removes or replaces a rule; the transition rewrites
> the parse deterministically; the cost of an action is the change in encoded length. Training
> follows a **least-cost policy**: at every step it takes the action with the lowest *estimated*
> cost, the exact immediate cost plus estimates of its future cost.

Two questions are kept apart:

1. **What actions are allowed?** The rule types and the action set (sections 1–2).
2. **What does an action cost?** An exact immediate cost plus estimated future-cost terms
   (section 3). The estimates are the research and tuning surface.
3. **Which actions are looked at?** Bounds that cut the ~V³ actions down to a handful per step
   (section 4); a second place where the policy approximates.

How the C++ engine computes these numbers incrementally is in [algorithm.md](algorithm.md).

## 1. Tokens: rules in Polish notation

The vocabulary is a grammar. Every token is a rule with an **arity** (number of arguments) and a
**body**: a short sequence of constants (tokens) and argument uses.

| rule type | arity | body | generic over | status |
|---|---|---|---|---|
| byte | 0 | the byte | | always present |
| merge | 0 | `A B` | (specific to A, B) | engine |
| gap (template) | 1 | `A x B` | the filler x | engine |
| counter | 1 | `x x … x` (n times, n ≤ K) | the repeated unit x | reference |
| long gap | n | `A x₁ … xₙ B` | the n fillers | idea |

An encoding is written in **Polish notation**: every token is followed by exactly as many
complete units as its arity. A *unit* is a token together with its arguments. Polish notation
with fixed arities is uniquely decodable, so no delimiters, brackets or scopes are needed:

    A A A B        with R3(x) = x x x          ->  R3 A B          units: [R3 A] [B]
    f ( a ) ;      with G(x) = "( x )"          ->  f G a ;         units: [f] [G a] [;]

**Arguments are frozen.** Rules apply to sequences of complete units. Once `A` is the argument
of `R3`, the pair `(A, B)` in `A A A B` is not a pair of units; the pair at that spot is
`([R3 A], B)`. This keeps every rule's scope unambiguous; its price is the freeze cost below.

**Word boundaries** (optional) constrain only arity-0 rules: merges never cross a pretokenization
boundary, so words stay intact. Rules with arguments may span words: their job is structure.

## 2. Learning as a Markov decision process

| MDP | PrunedBPE |
|---|---|
| state `s` | the live rule set and the parse of the training corpus under it (a sequence of units) |
| actions `A(s)` | **add** a rule into a free slot; **remove** a rule (inline it everywhere: occurrences are replaced by its body, arguments re-exposed); **replace** = remove + add in one step |
| constraints | vocab budget V; minimum occurrence count; word boundaries for merges; K for counters |
| transition | deterministic: apply the action to the parse (an add rewrites its occurrences greedily left to right, nested ones from the inside out; a remove inlines) |
| cost `c(s, a)` | change in encoded length `L(s') − L(s)`, in tokens (negative = shorter) |
| episode | from the byte parse until no action has negative estimated cost (or an op limit) |
| objective | minimal final length of the training corpus, as a proxy for held-out length |
| policy | least estimated cost over the candidates that survive filtering: `a* = argmin_{a ∈ C(s)} Q̂(s, a)`, `C(s) ⊆ A(s)` (section 4) |

The optimal policy would minimize `Q(s, a) = c(s, a) + V(s')`, where `V(s')` is the best
achievable further change in length from the next state. Computing `V` is a tree search over
all future action sequences, so training uses an estimate:

    Q̂(s, a) = c(s, a)  +  Ĥ(s, a)
              exact      estimated future cost (sum of stated terms, in tokens)

and takes the least-cost action. Plain BPE is this MDP with only *add merge* actions and `Ĥ = 0`.

Actions are generated from one candidate table over the current parse, one pattern kind per
rule type:

| pattern counted over top-level units | candidate rule |
|---|---|
| adjacent units `(a, b)` | merge `a b` |
| skip pair `(a, _, b)` (any unit in between) | gap `a x b` |
| run of n equal units, for any unit, per n ≤ K | counter `R_n` |
| `(a, _ⁿ, b)` | long gap |

Merges and gaps are specific to their constants, so their counts are per pair. A counter is
generic: its count sums over all repeated units, which is why counters are learned actions like
everything else rather than preallocated tokens or a separate pass.

**Encoding unseen text** replays the training episode's actions in order on the new text: the
same deterministic transitions, applied to a different initial state. (Alternative: the shortest parse
with the final rule set, see "The transition" below.)

### The transition: replay or shortest parse

The MDP above leaves one thing open: how the parse follows from an action. Two choices, same
states' rule sets, same actions, same cost definition:

| | replay transition (engine today) | shortest-parse transition |
|---|---|---|
| parse after an action | the old parse, rewritten: an add replaces its occurrences greedily, a remove inlines | the shortest encoding of the corpus with the new rule set |
| state | rule set + parse (depends on the order of the actions) | rule set alone (the parse is a function of it) |
| encoding unseen text | replay the episode's actions | shortest encoding with the final rule set; no op log needed |
| immediate cost of an add | exact: −(occurrences) | **bounded**: at most −(occurrences in the current parse), since rewriting them is one valid parse and the shortest one is no longer |
| immediate cost of a remove | exact: inlining | bounded: at most the inlining cost |
| parse mismatch between training and encoding | exists, not estimated | none by construction |

This is still the same MDP with a least-estimated-cost policy; the dynamic program is how a
transition is computed, not how the MDP is solved. What it gives up is the exactness of the
immediate cost (and with it the simple incremental bookkeeping): `Q̂ = bound on the immediate
cost + estimated future cost`. Under the shortest parse a merge is no longer a rule that is
*applied*; a token is a string, and `A B` only records how it was found.

Status: the shortest parse exists as an **encoder** for merge-only vocabularies
(`Tokenizer.encode(..., shortest=True)`, +2.7–4.4% held-out bytes/token with the vocabulary
unchanged, see [plan.md](plan.md)). As a **training transition** it is being prototyped. Open:
the shortest encoding with rules that have arguments (a shortest derivation: the filler of a
hole must itself parse to one unit), which is where Polish notation and the shortest parse have
to be reconciled.

## 3. The cost of an action

All costs are in tokens of the training encoding. An occurrence of a unit `u` costs `c(u)`
tokens: 1 for its head plus its arguments.

### Immediate cost `c(s, a)` (exact)

Adding rule r changes, per occurrence, the matched units into one new unit:

| rule | before | after | cost per occurrence |
|---|---|---|---|
| merge `A B` | 2 | 1 | −1 |
| gap `A x B` | 2 + c(x) | 1 + c(x) | −1 |
| counter `R_n`, on x | n·c(x) | 1 + c(x) | −((n−1)·c(x) − 1) |
| long gap, arity n | 2 + Σc(xᵢ) | 1 + Σc(xᵢ) | −1 |

Removing rule k costs the reverse for each of its occurrences. A replace costs the removal plus
the add *in the state after the removal*: occurrences the removal destroys or creates count
exactly (the reference implementation simulates this; the engine tracks it incrementally).
Overlapping occurrences of one pattern count as the number that can actually be applied.

### Estimated future cost `Ĥ(s, a)`

Each term estimates how the action changes the cost of the steps that follow, in tokens. These
are the knobs; a new rule type is only correctly scored once all of its terms are present.

- **Slot value (opportunity cost).** A slot used now is not available later. While the vocab is
  growing, adding r competes with the best alternative use of the slot, and a replace must beat
  "add the best candidate into a fresh slot". Estimate: the gain of the next-best candidate.
- **Freeze cost (adds) / unlock gain (removes).** Arguments cannot form pairs across a rule's
  body, so adding an arity ≥ 1 rule loses the future merges its arguments would have made with
  their neighbours; removing such a rule gives them back. Estimate (`gap_freeze_weight`, `--freeze`):
  one token per frozen pair that would still be merged before the budget runs out (count at
  least the estimated count of the last merge). Required for every rule with arguments: without
  it, gaps and counters are scored with a wrong Q̂ (see the lessons).
- **Generalization.** A rule that only fits one stretch of text (the "bee movie" problem) lowers
  the training length but not the held-out length. Current knob: minimum count
  (`min_pair_count`); candidate replacement: document frequency.
- **Parse mismatch.** Encoding replays the actions on unseen text, which may parse it
  differently than the training corpus. Not estimated yet.

## 4. Action space and candidate filtering

The action space is large. With V live tokens and counters up to K:

| action class | actions | relevant |
|---|---|---|
| add merge `(a, b)` | V² | pairs that occur in the parse (≤ min(V², N)) |
| add gap `(a, _, b)` | V² | skip pairs that occur |
| add counter `R_n` | K − 1 | all (counters are generic) |
| remove k | V | never alone: a removal always costs tokens now, so it only pays as part of a replace |
| replace k → r | V · (2V² + K) ≈ 2V³ | see below |

The classes are operation (add / remove / replace) × type of the added rule (merge / gap /
counter). A counter is the cheap type: K − 1 generic candidates instead of V², and a live counter
is removable like any other token.

The policy never scores all of them. It scores a small candidate set `C(s)`, chosen by bounds that
follow from how a replace's cost decomposes:

    c(s, replace k → r) = c(s, remove k) + c(s_without_k, add r)

and `c(s_without_k, add r)` equals `c(s, add r)` up to two corrections: occurrences of r that
the removal **destroys** (r contains k) and occurrences it **creates** (inlining k forms new
adjacent pairs). The filters:

1. **Adds** are never enumerated: heaps over the exactly maintained counts give the best
   candidates in O(log). For gaps the raw count bounds Q̂ before the freeze cost, so only the
   top few are scored with it. Counters are K − 1 numbers.
2. **Replace, no created occurrences:** the best is (cheapest removals) × (best adds not
   containing k): a min-heap of removal costs and the top two adds.
3. **Bound on k:** an add saves at most g1 (the best add's gain), so a replace can only win if
   the removal costs less than g2 while the vocab grows (it must beat "add P1 now"), or less than
   g1 − min_gain when the vocab is full. Every token above that bound is out; usually almost all
   of them, because frequently used tokens are expensive to remove.
4. **Replace with created occurrences:** the main case is an **extension**: k merges with a
   frequent neighbour into r and its remaining occurrences are inlined (`th` → `the`). Covered
   by per-token heaps over left and right neighbours and a heap over each token's best
   extension. Other created occurrences are not searched.

So each step scores roughly 5–10 actions with Q̂, and all structures are updated incrementally
where the parse changes. The reference implementation uses the same filters (the cheapest two
removals) but computes their Q̂ by exact simulation.

**Filtering is part of the approximation**, next to Q̂: the policy can only pick what `C(s)`
contains. Today's known blind spot is replaces whose benefit comes from created occurrences
other than extensions. A filter is sound only if it is backed by a bound on Q̂ (filters 1–3); a
filter without one (4) is a heuristic like a future-cost term and should be stated as such.

### The complete action list for rules with one argument (agreed 2026-12-20)

The compact list of all actions and their costs is [actions.md](actions.md); this section has
the reasoning.

Earlier gap versions scored and offered only part of the actions; a rule type must integrate
with *everything* that exists. Two symbols in the Polish string stand in one of two relations,
and the counts for them are kept **separately**:

- **neighbours**: two consecutive complete units (counted by their heads), or two units with
  exactly one unit between them (skip pair);
- **head and argument**: a template and the head of the unit in its hole.

Adjacency in the written string is not enough: in `G A H x` the symbols `A` and `H` are adjacent,
but `A` is inside G's hole and `H` starts the next unit. The neighbour pair there is
(`[G A]`, `[H x]`), which would need two holes and is excluded (arity ≤ 1).

**Adds** (each saves exactly one token per occurrence):

| # | in Polish notation | relation | new rule | engine | reference |
|---|---|---|---|---|---|
| 1 | `A B` | neighbours, both plain | plain token | yes | yes |
| 2 | `A x B` | neighbours across one unit, both plain | template `A _ B` | yes | yes |
| 3 | `A G x` | plain A left of the unit `[G x]` | template (A glued on, same hole) | yes | `ext` |
| 4 | `G x B` | plain B right of the unit `[G x]` | template | yes | `ext` |
| 5 | `G A`, A plain | head and argument | **plain token** (the hole is closed) | **no** | **no** |
| 6 | `G H x`, H a template | head and argument | template (G around H, H's hole) | **no** | **no** |

**Replaces.** Every row exists in three forms: add the new rule into a free slot, or add it and
remove one of its two constituents (first or second), inlining that constituent's other
occurrences. That is 18 actions per candidate site; together with "replace an unrelated token"
(the cheapest removals) this is the full list.

#### Exact immediate cost

One principle covers every action. Order within a replace: the add is applied first, then
the removed token's *remaining* occurrences are inlined (as the engine's MERGE, DELETE).

- **Add rule r:** `ΔL = −n_r`, n_r = occurrences the transition applies. Rows 1, 3–6 are one
  occurrence per counted site, except when both constituents are the same token: then runs
  (`A A A`, `G G G x`) apply ⌊length/2⌋ times, as for merges today. Row 2 is the one exception:
  the gap transition also applies to occurrences it creates (nesting) and resolves overlaps, so
  its skip-pair count only estimates n_r; exact means simulating (the reference does).
- **Inlining one occurrence of k** replaces it by its body (its two children; dead children
  inlined further, as now): cost `parts(k) − 1`. **Legality:** a hole holds exactly one unit.
  Whether k's body is one unit depends on the row that made k:

  | k made by | body | one unit? |
  |---|---|---|
  | row 1 (merge) | `A B` | no (2) |
  | row 2 (base gap), with argument y | `A y B` | no (3) |
  | row 3 / 4 (extension) | `A [G y]` / `[G y] B` | no (2) |
  | row 5 (fill) | `[G A]` | **yes** |
  | row 6 (template fill) | `[G [H y]]` | **yes** |

  If the occurrence sits in the hole of a template F and the body is not one unit, F is inlined
  at that occurrence as well (`parts(F) − 1` more), and the check repeats one level up, since F's
  occurrence may sit in a hole too. Inlining a template frees its argument only for a base gap;
  for an extension the argument stays in the child template.
- **Replace (add r, remove constituent k):** `ΔL = −n_r + Σ cost(o)` over k's occurrences o not
  swallowed by r (each applied occurrence of r swallows one occurrence of k, two if both
  constituents are k). Exact: since r contains k, inlining k and the cascades cannot create
  or destroy occurrences of r.
- **Replace an unrelated token u by r:** as above with u's occurrences, plus the occurrences of r
  that inlining u creates or destroys (the existing blind spot: only extensions are searched).

This replaces today's rule that a token in a hole cannot be removed (infinite cost).

#### Estimated future cost

| term | applies to | estimate |
|---|---|---|
| slot value | every add / replace while the vocab grows | gain of the next-best candidate (unchanged) |
| freeze | row 2 | per occurrence, the frozen pairs (A, x), (x, B) that would still be merged, **counted only for arguments x whose fill (row 5 / 6) would not be made** (fill count below the cut) |
| unlock | removing a template | released arguments' pairs, only for base gaps (extensions keep the argument frozen) |
| none | rows 1, 3, 4, 5, 6 | rows 3–6 freeze nothing new |

Why the fill changes the freeze cost: unfrozen, `A x B` → 1 token takes two merges (two slots);
with the gap it takes G (one slot shared by every argument) plus fill (G, x) (one slot). So for
an argument frequent enough to be filled nothing is lost; the loss is the frozen pairs of the
rare arguments. **Hypothesis**, to be checked with rollouts (true future cost vs estimate) before
the engine. Under the shortest-parse transition the parse is re-optimized after every action,
so nothing is frozen and this term disappears altogether.

**Constraints that apply to every row:** minimum count; arity ≤ 1; the space rule on the bytes
of the resulting rule, for a template on each side of the hole separately. Whether the space
rule helps with templates is to be ablated (on / off), not assumed.

**Order of work:** reference implementation first (exact counts, small data, rollouts), then
the engine, and with it a shortest-derivation encoder, since the shortest parse, refinement
and gaps must work together.

## 5. Lessons so far (held-out bytes/token, higher = better)

- Merges + recycling (remove/replace) beat plain BPE everywhere: [plan.md](plan.md).
- Gaps scored with their immediate gain only hurt badly (code −42%). A hand-set cost term,
  `gap_after` (gap actions cost infinity until 90% of the vocab is used), or the estimated
  freeze cost both turn them into +1.5–2% on code on top of recycling. The freeze cost is the
  default now; `gap_after` remains for comparison.
- Prototype on top of word-bounded BPE (`experiments/structure/`): structure rules over whole
  words recover much of what word boundaries cost on code (3.45 → 4.14 at vocab 4096) and gain
  on prose (3.62 → 3.87). Counters as a separate pass outside the learning added almost nothing;
  hole lengths as separate rules mostly learned function-word frames (`the ␣3 of`), not
  delimiters. Both point to the same gap: counters and gaps need to be candidates scored inside
  one action space, with their side effects in the cost, not passes bolted on.
- Reference implementation (`experiments/rules/`): with Q̂ missing the freeze cost, gaps and
  counters make the result 10–16% worse; with it they are at least neutral. The freeze cost is
  not an optional extra but part of Q̂ for every rule with arguments: comparing action types
  only makes sense when each is scored with its full Q̂.
