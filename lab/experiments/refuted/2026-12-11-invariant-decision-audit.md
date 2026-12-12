# Experiment: Invariant decision audit

Status: refuted

Date proposed: 2026-12-11
Owner: PPPC home

## Question

Can balanced presentation reduce incidental decision bias without making the reader less sensitive to a genuinely different situation?

## Hypothesis

Giving each action each label once cancels a stable additive letter preference. Other order effects remain. The [self-cue study](../refuted/2026-12-11-self-cued-rule-application.md) suggested a three-order cycle could be enough; reused questions are not confirmation.

## Predictions

Main prediction: at equal three-pass cost, balanced pooled logits yield more matched pairs with both decisions correct than unbalanced pooled logits (paired interval above zero across independent families).

Other prediction: disagreement across semantically equivalent presentations predicts more errors than unanimity on a separate presentation.

If supported, try natural action ranking in future coding tasks. If not, distinguish lexical instability from position dependence. If inconclusive, collect independent families, not more permutations of the same problem.

## Method

```
freeze new situations with an external checker and matched pairs whose correct actions must differ
for each pair, choose one seeded initial order independent of the answer; apply it to both requests
compare a full three-cycle vs the initial order and two different single swaps with one common pivot
map scores back to action identities, sum, decide once per request, require both members right
separately test renamed actions, clause reorderings and different viewpoints where truth must not change
reserve an unused presentation to check whether disagreements predict failure
resample independent families as paired units; count useful changes, stale choices and confident mistakes
```

Lock sample size, independent source checks, tie handling, exact prompts and budget before any measurements. Test the pinned host without training. Never score all six permutations and choose a subset for the main result. Maintain the real project gate separately.

### Method lock · 2026-12-11, before measurement

Use the [prospective protocol](../../invariance/PROTOCOL.md): 64 new synthetic functions, three verified pairs each, a prospectively selected three-cycle and pivot control. Primary outcome: 192 pair successes possible per arm, summarized by 64 family means. Rewordings and the held-out prediction check are separate. This tests constrained decisions, not deployment or the independent real-project cohort.

## Results

[Results, runtime and exact rows](../results/2026-12-11-invariant-decision-audit/summary.md). Each arm solved 14/192 pairs (three gains and three losses). Individual correctness was 153/384 vs 152/384. Balanced choices stayed unchanged across 157/192 necessary input changes. Held-order errors: 95/151 on disagreement vs 140/233 on unanimity. Reversing equivalent clauses changed 155/384 decisions.

## Verdict

can't tell: balanced minus pivot pair success 0.00 percentage points, paired 95% interval [−2.60, +2.60] across 64 functions. Neither a positive result nor proof of equality.

## Updated hypothesis

A reader can stabilize its answer without computing the relevant change. Factor execution from choice: the larger [conditioned order audit](../planned/2026-12-11-conditioned-order-audit.md) compares fresh unaided and checked-intermediate conditions. Do not extrapolate from the earlier retrospective cycle.
