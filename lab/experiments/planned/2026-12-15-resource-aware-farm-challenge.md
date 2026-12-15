# Experiment: Resource-aware Farm challenge

Status: planned

Date proposed: 2026-12-15 UTC
Owner: PPPC home · budget matched robustness

## Question

Does the frozen contextual correction beat a purpose-built planner that accounts for resource scarcity and harvest timing, at the same four-trajectory budget?

## Hypothesis

The [first construction test](../successes/2026-12-15-farm-proposal-construction.md) may have beaten simple crop rankings by recovering a rule that a careful planner could encode by hand. A learner may still handle interactions among time, capital and land better than four fixed formulas.

## Predictions

Main prediction: on 128 new difficulty-5 farms the frozen 64-task contextual policy has higher mean executed relative score than the new arithmetic challenger with the paired task interval above zero.

Other predictions: the advantage over the original four fixed heads remains positive on d5; the contextual correction beats the static learned correction on a new difficulty-6 cohort.

If supported, use the expert as the minimum comparator when testing on-policy practice. If not, identify which hand-engineered assumptions the learner should not be credited with discovering. If inconclusive, measure how often they produce the same final profit before expanding. No redesign of either policy after examining results.

## Method

```
freeze old weights byte for byte and independent arithmetic challenger before any audit execution
use deterministic new catalogs, disjoint from all registered training and earlier audit tasks
construct four full proposals per method from public inputs, same legal masks, deadline, and action format
pick by predicted cash, seal all submissions, then grade once per method using upstream FarmBenchmark.play
compare paired official relative score, reference success, scheduled profit, wins and regressions per difficulty
```

[Execution lock](../../farm_challenge/PROTOCOL.md). Adaptation, not a new official benchmark run. The only changed factor in the challenger is the rule used to rank affordable legal crops. No neural updates, more trials or different search allowance.
