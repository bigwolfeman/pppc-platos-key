# Experiment: SQLite conditional reader

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC overnight · practical activation test

## Question

With the same verified query-plan costs, can learning on *changes* in the value of an index improve both-correct on selectivity reversals over ordinary regression on the identical frozen Qwen states?

## Hypothesis

A global action prior cannot select the right plan in opposite worlds. Loss on a matched change cancels this prior in the gradient, potentially teaching the sidecar sensitivity to the changed fact. This does not supply absolute decision thresholds. Holding the two actions fixed removes the repeated crop-identity shortcut from [the previous study](../successes/2026-12-16-structured-versus-latent-readouts.md). This is a new executable workload, not a benchmark score.

## Predictions

Main prediction: with identical worlds and raw frozen states, emphasizing payoff changes improves the rate of solving both sides of a verified reversal, paired 95% stream interval above zero.

Other predictions: fitting a reward-free coordinate map before change-based regression beats raw change-based learning; changed-world practice beats fully independent practice at equal calls for ordinary regression.

If supported, test on a fresh SQL operation. If not, measure threshold calibration and representation failures separately. If inconclusive, inspect counts, error overlap and exact-quantity controls, not new seeds on the same data.

## Method

```
generate new synthetic SQLite tables and independent ungraded states, vary fraction matching, keep query and alternatives fixed
fit operational coordinates only from public observations, no costs
collect exactly two executed plans and verify equal answers per practice situation
compare ordinary learning and a contrast-weighted loss on the same matched worlds, include shuffled matches
seal all evaluation margins on both prompt wordings before executing any audit query
run both plans on identical fresh tables and compare both-correct, single accuracy, false switches and cost
```

[Registered design](../../query_voice/PROTOCOL.md). Include native label exchange, raw and compressed activation controls, fixed and supervised quantity-based controls. Do not omit unchanged winners from economics. No changes to parent or automated database access.
