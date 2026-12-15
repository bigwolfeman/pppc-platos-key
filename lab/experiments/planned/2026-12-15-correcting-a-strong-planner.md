# Experiment: Correcting a strong planner

Status: planned

Date proposed: 2026-12-15 UTC
Owner: PPPC home · verified exceptions

## Question

Can a small neural correction learned from a strong planner's own verified alternatives improve it without increasing the number of plans constructed at inference?

## Hypothesis

[Resource-aware arithmetic](../refuted/2026-12-15-resource-aware-farm-challenge.md) beat the learner trained behind weaker rules. Replaying the strong policy's own errors could expose specific exceptions to its assumptions about future cash and land use. Retaining three unmodified proposals limits, but does not eliminate, harm.

## Predictions

Main prediction: replacing one predetermined expert proposal by its practice-corrected version improves mean executed relative score on a new harder Farm sample versus all four unmodified expert proposals, paired whole-task interval above zero.

Other predictions: the targeted correction beats a crop-only learned correction; the targeted correction beats substituting the same head trained behind the earlier weak prior.

If supported, test sequential updates and retention with permanently separated public audit streams. If not, inspect how many true improvements were available at the chosen forks before increasing capacity. If inconclusive, estimate necessary independent schedules from the fraction of changed profits and stop if the attainable gain is too small to justify practice.

## Method

```
lock disjoint catalogs and a fixed proposal slot before observing any new outcomes
on practice only, intervene at a decision within that strong proposal, then finish with that same policy
compare final returns including the three retained alternatives as the fallback for every intervention
teach a bounded adjustment from differences in best available return; no directional credit on ties
match all practice and inference budgets to controls, log verified opportunities and cost of admission
freeze weights, restart, construct three original schedules plus one corrected schedule without retrieval
submit once per method, charge full denominator, report regressions where the removed schedule mattered
```

The fallback is part of the learning target: improving a weak proposal below an already better available action has no value. This is an adaptation, not the official RSI schedule. Lock prior scaling, regularization of unchanged actions, training and test sizes, simulation budget, costs, controls and gates before execution. Do not reuse either archived test set to fit or select weights. No claim about neural language models or retention from this proposal alone.
