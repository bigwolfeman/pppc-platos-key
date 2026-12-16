# Experiment: Watcher verification payback

Status: refuted

Date proposed: 2026-12-16 UTC
Owner: PPPC overnight · value of verification

## Question

Does the watcher repay **both** the extra rival execution and replay of two plans per accepted comparison after 1,200 new jobs per stream?

## Hypothesis

The first watcher trial improved over a frozen prior, but a trial gate changed after exposure. Its reported verification column charges the rival only. 20 times the horizon may not suffice after charging the actual verifier. This independent holdout is a new test, not a repair of the earlier blindness.

## Predictions

Main prediction: positive mean net tick saving at 1,200 held-out jobs vs frozen across 32 streams after rival and replay charges, paired interval above zero.

Other predictions: before verifier cost the watcher reduces mean test ticks over frozen; the hand expert without practice still has lower total cost.

If supported, test a less favorable workload mix. If not, favor fewer verified queries, amortizing across larger populations, or cheaper independent checks. If inconclusive, identify whether over-spending or low downstream gain is at fault. No extra measurements on the same data.

## Method

```
reuse the watcher runner unchanged except log selected rival identities and sum of replay costs, count every genuine receipt
reserve all earlier official, development and smoke keys, fix disjoint new validation and evaluation cases
100 practice jobs as before, no eligibility changes, no refit on evaluation jobs
execute all 1,200 new jobs under both plans; measure final frozen-reader savings less all verification ticks
bootstrap whole streams and check every selected verification cost from independent saved grades
```

Use [watcher](../../sql_watch/README.md) five job families, 20 practice and 240 test per family, 32 streams from base seed 20261224. New disjoint 2-stream smoke at seed 20261223, 10 practice and 4 test per family. Use the amended replay gate from the start, no CPU bounds, one execution per plan for observations and one independent replay, no timing claim. No validation on test tasks. Require disjoint keys, reference prior ≥95% tick winners, genuine receipts accepted, shuffled receipts rejected, restart identity, unaltered read decisions and exact accounting. Stop on failure. Primary T_frozen−T_watch−rival−replay, in ticks (same held-out jobs, exclude practice serving costs for both). Replay is sum of both original plans on each selected comparison, not every experiment control. Excludes Python, signing, fitting and setup costs so this is optimistic relative to end-to-end. 10,000 bootstrap 32-stream means NumPy seed 0 percentile 95%, overlap inconclusive, negative contrary. Report gains, losses, number repaid, strongest fixed rule, random policy; avoid conflating VM work with runtime. Local CPU only, no external requests or paid services. A single run; disjointness enforced against recorded cohorts; earlier discarded development dry run is not available for exhaustive cross-check.

## Results

[Tables and logs](../results/2026-12-16-watch-payback/summary.md). The watcher's gross benefit replicated, 10.7% [8.8%,12.4%] less held-out SQLite work vs frozen, 28/32 streams better, 7,048/38,400 jobs improved, 1,623 worse. But the incremental rival and replay cost absorbed almost all of it. The strong expert without practice saved 607,740 [548,528,671,490] more ticks per stream net. Random verification, a descriptive comparator, paid back in 30/32 streams, not 19/32.

## Verdict

can't tell — after 1,200 new jobs per stream, mean net watcher saving 18,701 ticks [−45,663,77,941], 19/32 streams repaid. The primary interval crosses zero even without charging CPU-side learning costs. This study used an independent fresh schedule after the earlier gate amendment, not a second interpretation of the original 48 streams.

## Updated hypothesis

Use a transparent rule if available. Otherwise test uniform verification and a smaller budget against the conservative admission gate, and measure the marginal cost of validation itself. Reversal learning is not sufficient: the cost of acquiring the correction can dominate.
