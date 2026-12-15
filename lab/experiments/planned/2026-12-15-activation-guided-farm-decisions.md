# Experiment: Activation guided Farm decisions

Status: planned

Date proposed: 2026-12-15 UTC
Owner: PPPC home · frozen neural action policies

## Question

Can a small persistent scorer on a frozen language model's contextual activations make better single interventions than a scorer that knows only the candidate crop?

## Hypothesis

The [numerical planner](../successes/2026-12-15-farm-proposal-construction.md) benefited from directly encoded situation features. The [earlier neural selector](../refuted/2026-12-14-archived-banking-consolidation.md) changed its recommendation little within matched reversals. Giving a separate full contextual vector to each action could make that interaction easier to learn without hand-calculated ratios, even with one forward pass per candidate.

## Predictions

Main prediction: a ridge preference readout on layer-15 final-token activations beats the same readout on layer-15 pre-situation crop activations in mean executed relative score on new difficulty-5 farms, paired task interval above zero.

Other predictions: the contextual readout improves over continuing the original arithmetic policy without intervention; exchanging the sign of its feedback reduces mean score on the harder tasks.

If supported, test transfer under a strong starting policy. If not, identify whether the frozen vectors or the linear readout lost the context, comparing a nonlinear readout and direct numerical inputs. If inconclusive, measure the attainable improvement and decision overlap before adding fresh tasks. Never choose the best depth on this audit as the primary.

## Method

```
hold a return-rate planner's past fixed, branch at a legal planting choice, complete with the original planner
verify each practice alternative by playing its entire schedule in unmodified Farm
read only candidate facts followed by the situation; save two frozen representations without hidden scores
fit persistent weights from practice comparisons alone; after restart select one candidate without other tasks
freeze all choices; only then grade candidate continuations on evaluation tasks and report actual profits
compare to the best available intervention, unchanged plan, explicit controls and matched reversals
```

[Public schedule, controls and gates](../../farm_voice/PROTOCOL.md). CPU fits on one frozen 9B extraction. Offline adaptation, not online continual learning, a full RSI protocol, unassisted generation or a parent weight edit.
