# Experiment: Activation guided Farm decisions

Status: refuted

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

## Results

[Complete counts and comparison intervals](../results/2026-12-15-activation-guided-farm-decisions/summary.md). The layer-15 context reader reached the reference on 13/128 d5 tasks vs 14/128 crop-only. Against the original return-rate policy it improved 103, worsened five and tied 20 (+0.14107 [0.12278, 0.15983]). Negating its feedback was worse on 115, better on 13 (+0.14205 [0.12513, 0.15946] for the real readout). A nonlinear reader on raw numbers attained 22 references; the tested contextual MLP got 14. On d3 the primary comparison was inconclusive (+0.01014 [−0.01113, 0.03330]).

## Verdict

not supported: context minus crop-only was −0.00812 [−0.01519, −0.00096] mean relative score on d5. Twenty better, 36 worse and 72 tied. Context-dependent rankings are measurable but not necessarily reliable enough to improve the decision. The change in pooling position also prevents attributing this solely to the presence of more information.

## Updated hypothesis

In a structured task, directly available operational quantities may be a better input than a single pooled text representation. Compare both with an explicit interaction between action and situation, and require new blind cases when choosing a different layer. The linear interface can be updated incrementally; that engineering result is separate from this negative primary.
