# Experiment: Learning attempt order

Status: planned

Date proposed: 2026-12-17 UTC
Owner: PPPC · evidence acquisition

## Question

When one correct choice is guaranteed, can earlier paid feedback guide which alternative to verify first, so that a fixed verification budget teaches more new work?

## Hypothesis

The [sparse-label study](../refuted/2026-12-17-sparse-deadline-feedback.md) found early stopping a strong control. A small continuously updated set of four vectors may further reduce the number of attempts required per job by reusing acquired feedback. However it may overweight the most frequent early label, and verified coverage is not equivalent to held-out quality.

## Predictions

Main prediction: at 1,232 binary feedback calls per workspace, centroid-guided verification improves new-request acceptance over random order with the same stop rule and same deployed learner, paired interval above zero.

Other predictions: more source requests are fully determined; the learned order beats random for the first action on the stream as well as at test.

If supported, replicate on nonstationary mixtures of costs, including an independent test of biased refusal feedback. If not, prioritize strong cheap rules and direct supervision. If inconclusive, separate the impact of extra data coverage on task accuracy from the incremental cost.

## Method

```
freeze same activation bank and local policies; randomly reorder practice with no category information
sequentially ask for one date at a time, stop on yes or on three no answers
update four action sums on a resolved request only; no alternate labels for an unfinished case
fit identical pointwise ridge policies on the available prefix, seal presentations and evaluate at matched total attempts
```

[Protocol](../../attempt_order/PROTOCOL.md). Same independent corpus as the full-information test. No new paid extraction.
