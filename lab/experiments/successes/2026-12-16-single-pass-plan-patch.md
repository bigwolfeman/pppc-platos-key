# Experiment: Single-pass plan patch

Status: success

Date proposed: 2026-12-16 UTC
Owner: PPPC overnight · conditional activation sidecar

## Question

Does a single-pass activation branch taught by 24 verified query workloads beat a calibrated global action bias on new workloads, while retaining the frozen parent's two-label output head?

## Hypothesis

A useful write must respond to the current situation rather than the prevailing plan. Learn the adjustment to pre-vocabulary states, not just a separate policy score. A global bias, independently fitted scalar calibration of the parent, and discarding the parent margin all deserve explicit controls. This is a constrained token decision and offline replay of real hidden states, not a claim of open-ended code-generation improvement.

## Predictions

Main prediction: a raw layer-15 residual patch reduces all-case mean fractional excess instruction count vs an intercept-only residual patch on the original phrasing, paired stream interval above zero for saved cost.

Other predictions: replacing raw features by a basis taught to predict public coordinates improves over the raw patch; the raw patch lowers regret vs intercept-only on changed wording too.

If supported, require the same benefit on a native free-choice tool context and test live hook parity. If not, check if native behavior already suffices, if a standalone ranker does better, and if the direction is right but the scale is wrong. If inconclusive, report intervention agreement and uncertainty, no retuning.

## Method

```
use the first ordering of the frozen SQL bank; no second call per decision
train a residual on observed binary preference with a fixed native margin offset; match intercept-only and standalone controls
compile a vector and constant; in a new process add the predicted correction to the real BF16 pre-vocabulary state along the two-head difference
require baseline parity and zero identity; seal original and paraphrase choices before grading; evaluate same paid outcomes
```

[Protocol and constants](../../query_patch/PROTOCOL.md). Same annotated schedules as the [paired trial](../refuted/2026-12-16-sqlite-conditional-reader.md), separate prediction, not a replication.

## Results

[Tables](../results/2026-12-16-single-pass-plan-patch/summary.md). Raw vs constant 1,165/1,536 optimal vs 930. Translated 1,304 vs raw 1,165, saving 2.82 pp [1.93,3.83] excess; standalone translated 1,299. Same workloads reworded: raw 739 vs bias 863; 442 corrected vs 566 damaged. Reworded raw minus bias regret saved −13.36 pp [−17.51,−9.23].

## Verdict

supported — raw reduced mean excess instruction cost by 4.73 pp [2.39,7.67] vs bias on the registered original format. 337 better and 102 worse across 1,536 (25/32 streams up). The reversed conclusion on the changed format precludes a general claim. A standalone classifier without native margin was competitive, and known arithmetic decisively better.

## Updated hypothesis

The branch can implement a conditional action prior, but consistent reads across paraphrases are unresolved. Before live hook validation test whether cross-format translation can be stabilized on fresh workloads. This is not a reason to attach the patch to arbitrary SQL traffic.
