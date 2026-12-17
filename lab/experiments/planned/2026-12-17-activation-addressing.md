# Experiment: Local activation addressing

Status: planned

Date proposed: 2026-12-17 UTC
Owner: PPPC · action branching

## Question

Can a single learned direction switch between two affine activation readers without a manually supplied style label, when a one-word change reverses a quantity's meaning?

## Hypothesis

The offset between opposite prompts may be reliable enough for a gate even if raw distance to a template is not. A read path that explicitly interacts a gate with a value can represent a change of sign. A single linear map on pooled states cannot, unless the frozen host already supplies that interaction.

## Predictions

Main prediction: routing between two state readers by the mean paired difference direction reduces regret compared with a single pooled linear reader trained on the **same** positive and negative examples, paired 95% interval above zero.

Other predictions: the gate generalizes to `do not match` without seeing it; the same method admits fewer incorrect switches on `satisfy` than a random direction. Compare gate classification at fixed zero threshold, chance 50% for the negative generalization prediction, and matched decision cost vs pooled on unseen verbs.

If supported, try a new schema with multiple simultaneous changes and a strong baseline. If not, diagnose learning the switch vs learning per-regime slopes. If inconclusive, count actions changed before considering a larger study.

## Method

```
use the previously locked new SQL workloads before the test grades open; no new calls
learn only from match and violate anchors plus the semantically paired standard-number targets
fit one pooled reader vs gated per-sense affine and per-sense raw maps using exactly the same supervision
compile to two activation scoring vectors and one direction, test fitted forms vs deployment path
seal before opening the other studies' physical costs; use same unchanged family definitions
```

[Detailed protocol](../../paired_route/PROTOCOL.md). This is a known two-regime switching task, not an unsupervised discovery claim.
