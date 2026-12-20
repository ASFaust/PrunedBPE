# Actions and their costs

The reference list of every action the policy can take, with its exact immediate cost and its
estimated future cost. The policy picks the action with the least `Q̂ = c + Ĥ`. A new rule type
or action is not done until it has a row here with both parts, and it is not compared with
other actions until every part of its Ĥ is present. Reasoning and history:
[framework.md](framework.md); how the engine computes things: [algorithm.md](algorithm.md).

All costs are in tokens of the training encoding, negative = shorter. The transition is replay
(apply the action to the current parse); under the shortest-parse transition see the last section.

## Notation

- A *unit* is a token with its arguments, written in Polish notation: `[G x]` is the template G
  holding the unit x.
- Two relations between symbols, counted **separately**:
  **neighbours** (two consecutive complete units, or two units with exactly one unit between them)
  and **head–argument** (a template and the head of the unit in its hole). Adjacency in the
  written string is not enough: in `G A H x`, A and H are not neighbours.
- `n_r`: occurrences of rule r that the transition applies.
- `parts(k)`: tokens in k's body after inlining (dead children inlined further).
- `cut`: estimated count of the last add that will still be made (the R-th largest candidate
  count, R = free slots).

## Adds

Every add saves one token per applied occurrence except the counter.

| # | pattern | relation | new rule | exact c | Ĥ | engine | reference |
|---|---|---|---|---|---|---|---|
| 1 | `A B` | neighbours, both plain | merge (plain) | −n | slot value | yes | yes |
| 2 | `A x B` | neighbours across one unit, A and B plain | base gap `A _ B` | −n (simulated: nesting creates occurrences, overlaps resolve) | slot value + **freeze** | yes | yes |
| 3 | `A [G x]` | plain left neighbour of a template unit | left extension (template) | −n | slot value | yes | `ext` |
| 4 | `[G x] B` | plain right neighbour of a template unit | right extension (template) | −n | slot value | yes | `ext` |
| 5 | `[G A]`, A plain | head–argument, at every depth | fill (plain) | −n | slot value | **no** | `fill` |
| 6 | `[G [H x]]` | head–argument, argument a template | template fill (template) | −n | slot value | **no** | `fill` |
| 7 | `x x … x` (n times) | repeated unit | counter `R_n` | −n_r·((n−1)·c(x) − 1) | slot value + **freeze** | no | yes |

When both constituents are the same token, runs apply ⌊length/2⌋ times. Rows 3–6 need the
other side to be plain: two templates side by side would make a rule with two holes (arity ≤ 1).

## Removal of a token k (part of every replace)

Each remaining occurrence of k is replaced by its body: cost `parts(k) − 1`. A hole holds exactly
one unit, so if the occurrence sits in the hole of a template F and k's body is not one unit,
F is inlined there too (`parts(F) − 1` more), and the check repeats in both directions: one
level up (F may sit in a hole itself), and into F's own body (an extension's body is
`A [G y]`, so its child template G now holds several units and is inlined as well, down to the
base gap). A rule inlined on the way may contain k among its own constants; those are inlined
too. The reference computes all of this by simulation (`removal_costs`, `inline_unit`);
`tests/test_rules_ref.py` checks it against a full re-parse for every live rule at every step.

| k made by | body | one unit? | frees an argument? |
|---|---|---|---|
| byte | — (never removed) | | |
| 1 merge | `A B` | no | |
| 2 base gap, holding y | `A y B` | no | yes, y |
| 3 / 4 extension | `A [G y]` / `[G y] B` | no | no (y stays in G) |
| 5 fill | `[G A]` | yes | |
| 6 template fill | `[G [H y]]` | yes | no |
| 7 counter, holding y | `y y … y` | no | yes, y |

Engine today: a token sitting in any hole has infinite removal cost (cannot be removed). The
table above replaces that (reference: `nest`).

## Replaces

| action | exact c | Ĥ | engine | reference |
|---|---|---|---|---|
| add r, remove constituent k (first or second), for every add row | −n_r + Σ removal cost over k's occurrences not swallowed by r (each applied r swallows one k, two if both constituents are k); exact, since inlining k cannot create or destroy r | slot value of r; unlock if k is a template that frees its argument | row 1 (= extension), rows 3/4 partly | `crep`: top candidates × both constituents, by simulation |
| add r, remove an unrelated token u | −n_r + removal cost of u + occurrences of r that inlining u creates or destroys | slot value; unlock if u frees an argument | cheapest two removals (created occurrences only for extensions) | by simulation |
| remove k alone | removal cost (always > 0) | — | never taken alone | never taken alone |

## Future-cost terms

| term | on | estimate | status |
|---|---|---|---|
| slot value | every add / replace while the vocab grows | gain of the next-best candidate | engine, reference |
| freeze | rows 2, 7 | per occurrence, frozen pairs (A, x), (x, B) whose count is at least `cut`; **with fills available: only for arguments x whose fill count is below `cut`** | old form in engine (`gap_freeze_weight`); the fill-aware form (`ffreeze` in the reference) made prose 0.7% worse at 64 KB / vocab 512: not adopted |
| unlock | removing a base gap or counter | released arguments' pairs with count at least `cut` (counts extrapolated from a sample) | engine |
| generalization | every add | minimum count (`min_pair_count`) | engine, reference |
| parse mismatch | every add | not estimated | open |

## Constraints (all actions)

- minimum count; vocab budget; arity ≤ 1
- space rule (`space_prefix`, default `"word"`): no rule may end in a space that follows a word
  byte; for templates on each side of the hole separately. Whether it helps with templates is
  to be ablated (on / off).

## Under the shortest-parse transition

After every action the parse is the shortest segmentation of the corpus under the new rule set,
so nothing is frozen and the freeze / unlock terms disappear. The immediate cost is no longer
exactly the count: an add gains at least its pair count, a removal costs at most
`count(k) · (cover(k) − 1)` (cover: fewest other tokens spelling k), and refinement uses the
exact cost by re-parsing. Merge-only today; templates need a shortest-derivation encoder.
