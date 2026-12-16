# Experiment: Matched feedback tool choice

Status: refuted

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

## Results

[Matched-reader results](../results/2026-12-16-matched-feedback-tool-choice/summary.md). The learner picked a smallest output 2,029/2,414 times on Go source versus 2,022 for the matched table, but the table saved more. The reader saved +0.0363 percentage points [0.0116, 0.0586] versus sign labels (while **costing** 2,152 total bytes), and +0.8379 [0.6926, 0.9830] versus the runner-up design. The latter was 1,042 smaller, 240 larger and 1,132 tied.

## Verdict

not supported: the frozen size-only reader saved −0.01317 percentage points [−0.02438, −0.00233] versus the matched table on Go source. Thirty smaller, 46 larger and 2,338 ties; 2,778 extra bytes. The difference is detectable in this sample but small in absolute terms.

## Updated hypothesis

The quality of the practice contrasts may matter more than the estimator here. The matched table wins the main comparison; no reason to pay additional modeling cost for the observed size regimes. A fixed-frequency allocation check can separate the global action mix from the states where alternatives were tried.
