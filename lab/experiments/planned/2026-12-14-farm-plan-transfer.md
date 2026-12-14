# Experiment: Farm plan transfer

Status: planned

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
