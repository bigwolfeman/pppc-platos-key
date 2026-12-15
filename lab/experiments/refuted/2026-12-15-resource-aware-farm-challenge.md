# Experiment: Resource-aware Farm challenge

Status: refuted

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

## Results

[Per-difficulty results and complete schedules](../results/2026-12-15-resource-aware-farm-challenge/summary.md). On 128 newly generated d5 tasks the original neural correction earned more than the new arithmetic challenger on 12, less on 99 and tied on 17. The challenger reached 100 references versus 54. The learned score still beat the original four priorities by +0.25810 [0.23220, 0.28414], 121 better with none worse. On the d6 extension it beat the crop-only learned control by +0.27552 [0.22375, 0.32756], 60 better, 3 worse and one tie.

## Verdict

not supported: mean paired d5 relative score was −0.19219 [−0.22092, −0.16363] versus resource-aware arithmetic (0.95899 vs 1.15117). The direction is opposite to the prediction. Quicker CPU decisions did not matter for this endpoint. No change to the already frozen network or original task schedule.

## Updated hypothesis

Experience can teach useful conditional priorities without beating a carefully designed prior. Test whether a small residual on the **strong** controller can learn its particular mistakes with verified alternatives and abstain on its successes. Measure collateral damage and benefit per additional practice simulation. A learner that merely reconstructs the strong prior is not the goal.
