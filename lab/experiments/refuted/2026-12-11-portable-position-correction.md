# Experiment: Portable position correction

Status: refuted

Date proposed: 2026-12-11
Owner: PPPC home · one-pass calibration

## Question

Can an unlabeled estimate of the frozen host's label preference from earlier tasks improve single-pass decisions on new tasks with different content?

## Hypothesis

A component of order sensitivity is an additive, shared response preference. Balanced historical options average out action identity, leaving a nuisance term that can be subtracted without evaluating multiple orderings on the next problem.

## Predictions

Main prediction: the calibrated first pass solves more new requests than the unmodified first pass, with the paired family interval above zero.

Other prediction: subtracting the bias beats adding it.

If supported, test transfer across other templates, output alphabets and time. If not supported, retain the multi-read reference and investigate context-dependent biases. If inconclusive, test on new independent domains. Do not retune a correction on the scored set.

## Method

```
freeze mean centered A/B/C logits on the previous self-cue base outputs, without reading answers
for the new audit, use the single seeded starting order on each request
choose first maximum of raw, raw minus bias and raw plus bias; decode by displayed order
count gains and harms; resample whole functions, 10,000 draws at seed zero
```

Use the [shared prospective grid](../../invariance/PROTOCOL.md), 384 original requests in 64 families. It is not independent replication of the balanced-order experiment. The three stored scalars are calibration state, not a weight update. Check that changing old labels leaves the estimate fixed. Exclude every new audit score from the estimate.

## Results

[Full counts, offsets and shared scores](../results/2026-12-11-portable-position-correction/summary.md). The frozen historical subtraction solved 141/384 vs 147/384 without calibration: 32 fixes and 38 regressions. Addition solved 142/384. Although the correct answer was A on only 128 requests, subtraction selected it 271 times vs 169 before. The test used the same grid as the order audit, not an independent replication.

## Verdict

can't tell: historical correction minus unmodified first pass −1.56 percentage points, paired 95% interval [−4.95, +1.82] across 64 functions. This does not support adoption.

## Updated hypothesis

The historical offset is not an invariant property we can rely on across tasks. The larger [local reference transfer](../refuted/2026-12-11-local-reference-transfer.md) plan repeats this comparison on independent domains and separately tests task-local history. No recalibration on the scored grid.
