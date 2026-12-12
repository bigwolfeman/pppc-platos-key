# Experiment: Mirrored boundary audit

Status: refuted

Date proposed: 2026-12-11
Owner: PPPC home · mirrored comparison

## Question

When an intermediate fact is verified, does the actor still misroute values just above a closed interval more often than equally distant values below it after clause position and comparison syntax are balanced?

## Hypothesis

The reader sometimes checks the lower half of a two-sided condition without adequately enforcing the upper half. If this goes beyond a display artifact, the upper-side excess will persist under direction and clause-order counterbalancing. The [exploratory signal](../../spikes/shift-decomposition/NOTES.md) confounded upper with last; the new study must break that link.

## Predictions

Main prediction: averaged over the preregistered balanced displays, miss rate at high+1 exceeds miss rate at low−1 for verified values in native chat, with paired family interval above zero.

Other prediction: the excess is smaller with two explicit comparisons joined by AND than with a chained comparison.

If supported, test a rule-structure-specific error predictor on future tasks after reset, not a blanket bias vector. If reversed, test for primacy or syntax dependence. If inconclusive, distinguish cancellation across views from weak signal before spending more. No model change on this evidence alone.

## Method

```
use new verified scalar tasks with fresh ranges, actions and language, never the observed cases
generate the same distance above and below each range; include exact endpoints and farther negatives as controls
mirror value y to M-y and bounds [l,h] to [M-h,M-l]; interchange low/high routing so the required action is preserved
cross outer-clause order, ascending/descending comparisons, and chained/explicit conjunction syntax
balance action names and clause positions so last, numeric high and any specific name do not coincide systematically
use native chat, no thinking, verified y, standalone prompts, earliest canonical tie; never show paired answers
average within family before testing; resample independent families in pairs, 10000 draws seed 0
```

Use full permutations of three clauses or a balanced Latin design that covers every clause in every position, locked before collection. Hold digit length, signs, widths and tokens as comparable as possible. Use independent validation for each equivalence; check semantic stability under reflection and sensitivity to genuine changes separately. Include cases where the center is a singleton, cases where it is not, and equivalent coding-style predicates outside the routing template. Freeze count, sources, tie rules, stimulus hash, sensitivity and cost before running. Observed asymmetries are not evidence for a learned skill. For deployment a deterministic checker on an available scalar is the serious reference, not another model call.

### Method lock · 2026-12-11, before measurement

[Shared protocol](../../why/PROTOCOL.md). Use all six clause permutations, two directions and two predicate forms. 48 fresh positive two-digit scalar scenarios, 24 prose and 24 code, half singleton. Primary comparison uses 96 repeated measurements per family, graded by **displayed numeric side** after reflection. Endpoint and far probes are separate.

## Results

[All clause permutations, controls and raw rows](../results/2026-12-11-mirrored-boundary-audit/summary.md). Errors one above 840/2,304 vs one below 1,081/2,304. The high side was harder only in the two orders with middle first. Chained minus conjunction gap −0.78 points [−4.08, +2.52]. The model got both members of 922/2,304 semantically equivalent mirror pairs right.

## Verdict

not supported: high minus low miss rate −10.46 percentage points [−16.28, −4.90], paired by 48 scenarios. The sign reversed under the locked design.

## Updated hypothesis

The earlier upper-edge error is not a transferable numeric prior. Clause position and the placement of a competing middle condition interact with the side being tested. Use fixed-fact perturbations before attributing errors to deficient numerical understanding. Do not write an upper-only correction.
