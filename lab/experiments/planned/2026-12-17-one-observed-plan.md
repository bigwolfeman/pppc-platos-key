# Experiment: One observed plan

Status: planned

Date proposed: 2026-12-17 UTC
Owner: PPPC · reduced supervision

## Question

When only one plan is executed per practice job, can randomized action feedback teach the address of a useful correction on independent jobs?

## Hypothesis

A known randomization probability makes an unbiased estimate of the relative cost of the two expert policies possible even with no counterfactual execution. A cheap control variate for gross work can reduce variance. It cannot remove exploration cost. Without a baseline the chosen plan's absolute cost could dominate the sign of the desired contrast.

## Predictions

Main prediction: at 32 single-plan observations per stream the centered estimator reduces all-case regret vs the inherited gate, paired stream interval above zero on practiced wording.

Other predictions: centering beats the uncentered estimator; spending the same 32 plan executions on 16 paired comparisons is better than centering.

If supported, compare learning against actual cost of exploration, not just hypothetical saved replays. If not, inspect signal-to-noise before scaling. If inconclusive, determine how often the two choices disagree and how much performance is even attainable.

## Method

```
fix one uniform random expert on each individual job, using known probability 1/2
mask every counterfactual action outcome, retain only cost of chosen plan and logged propensity
on disagreements form signed inverse-probability target, with or without action-independent baseline
fit a centered linear address, compile and seal one choice per independent held-out decision
compare to paired observation and fixed no-learning gates, include exploration spend
```

[Exact design](../../one_return/PROTOCOL.md) before new paid workload outcomes. This simulated logging policy uses precomputed SQLite outcomes under no carry-over; not an off-policy estimator from a deterministic live system.
