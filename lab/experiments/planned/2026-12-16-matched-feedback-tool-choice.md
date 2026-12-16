# Experiment: Matched feedback tool choice

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC home · out-of-project acquisition

## Question

Does the size-only preference writer make better compression decisions on a new language than a simple table trained from exactly the same paired outcomes?

## Hypothesis

The earlier size-only comparison gave a trained reader 538 practice files versus a calibration table with only 128 files. A learned continuous trend and sharing strength across file sizes could help at bin boundaries, or apparent improvement could come from extra feedback rather than the estimator.

## Predictions

Main prediction: the frozen size-only gap reader saves more on mean encoded fraction than a matched empirical size-bin gain table on unseen Go non-test source, with paired package interval above zero.

Other predictions: the size-only gap reader saves over an identically exposed sign-only writer on non-test source; uniform exploration beats selecting the strongest calibration rival per size bin with the same size-only feature map.

If supported, compare online fitting against an equally budgeted smooth predictor on an independent workload. If not, default to the simpler table for this workload until a different objective warrants complexity. If inconclusive, measure practical headroom under both total-byte and file-weighted accounting. Do not relabel secondary findings as primary.

## Method

```
use the sealed old CPython practice outcomes, not the prior evaluation files or labels
compute a per-codec observed advantage over the same reference in each log2 bin
fit sign and runner-up controls on the same practice assignments, keep original size reader unchanged
apply the frozen policies to previously unexamined Go files, then seal and execute all three methods
check each round trip and compare by complete package resampling; report time and total bytes separately
```

[Data, controls, gates and costs](../../codec_transfer/PROTOCOL.md). Leave out the earlier cross-stream question. CPU only. Since the candidate was chosen after the first study, this is new evidence on Go only.
