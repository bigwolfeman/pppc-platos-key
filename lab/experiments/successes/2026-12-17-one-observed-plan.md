# Experiment: One observed plan

Status: success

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

## Results

[Full curves](../results/2026-12-17-one-observed-plan/summary.md). On the practiced forms 688/1,024 optimal actions vs 639 frozen, 637 without centering, and 816 for 16 paired comparisons. Savings vs plain estimator 2.72 pp [1.27,4.28]; vs paired −5.46 pp [−7.50,−3.48]. Centering helps but does not replace direct comparisons. Unpracticed expression benefit uncertain.

## Verdict

supported — 32 randomized single-plan observations reduced excess work vs frozen by 1.41 pp [0.09,2.72], 162 cases improved and 113 worsened out of 1,024 (21/32 streams better). A narrow conditional gain under one simulation, not evidence of learning from arbitrary nonrandom actions.

## Updated hypothesis

Model the predictable component of the reward when only the chosen plan can be observed. If both alternatives are cheap enough and truth can be checked independently, paired feedback is much more informative here. Study when to pay for the second outcome.
