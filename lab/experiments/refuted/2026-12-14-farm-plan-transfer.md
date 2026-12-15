# Experiment: Farm plan transfer

Status: refuted

Date proposed: 2026-12-14
Owner: PPPC home · external decision pilot

## Question

Can a frozen 9B model use learning-time views to select more profitable complete plans on harder unseen SelfImprove-Bench Farm instances, with no additional inference views?

## Hypothesis

Comparing actual plans and execution scores may produce a more transferable rule than correcting isolated token choices. On the other hand, the trade between reinvesting scarce money and maximizing land use may change with difficulty. Learning a static strategy preference could mimic generalization.

## Predictions

Main prediction: four-view writing with one-view reading beats single-view writing and reading on mean official Farm relative score on the harder difficulty-5 holdout, paired task interval above zero.

Other predictions: the same effect is positive on the difficulty-3 holdout; four-write one-read beats always choosing the per-plot-day planner on the harder holdout.

If supported, test in a fresh full method lifecycle with one rollout and natural refinement. If not, prefer a fixed planner when that suffices, otherwise distinguish learned selection from plan construction. If inconclusive, obtain more independent task schedules before investing in a general agent. Never replace a weak test with a favorable in-sample comparison.

## Method

```
use the pinned official Farm schedule to construct training and holdout tasks
build two deterministic complete plans from each public input; never reveal simulated rewards when choosing
execute both plans on training tasks and give their paired ranking to a fresh fast learner
save no task records in the reader; freeze every selector before running holdout simulations
run the unmodified upstream Farm executor on both complete holdout plans after all choices are sealed
join recorded choices to exact upstream profit, success and relative score, bootstrap paired holdout tasks
```

[Protocol and budget](../../field_views/PROTOCOL.md). This is an adaptation with paired trajectories and a two-proposal selector, not an official RSI submission, not unconstrained planning, and not a relaxed rerun of the retired one-offer tasks. Report both fixed alternatives and the ceiling among them. Tests on both difficulty groups remain untouched by fitting. No cross-game or recursive improvement claim.

## Results

[Complete plan returns](../results/2026-12-14-farm-plan-transfer/summary.md). Both writers at one read picked the better schedule on all 20 hard tasks, compared with 7/20 for the unassisted parent. Always using the return-rate planner or the word-count learner also got 20/20. Only two of those better schedules reached the reference. With four-view writing the d3 difference was +0.00662 [0, +0.01985], one gain and zero losses. The d5 comparison with the plot-day planner was +0.35418 [+0.24913, +0.46822], but that was the weaker planner.

## Verdict

can't tell: four-write versus one-write paired relative score difference 0.00000 [0.00000, 0.00000] at one read, all 20 d5 tasks tied. Zero empirical dispersion because both methods already chose the better available plan every time. This is a measured tie without headroom, not a population equivalence result or evidence for rehearsal.

## Updated hypothesis

These decisions reward identifying a reliable strategy; they do not require learning when to switch. The next experiment, **Farm proposal construction**, should change the plans an agent can produce and measure whether practice expands their attainable profit. Use a fresh schedule separate from the published test cases, and compare against accurate execution and arithmetic before crediting learned planning.
