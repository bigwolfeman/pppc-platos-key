# Experiment: Unseen project routing

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC home · transfer to new work

## Question

Can the same frozen, verified tool selector save bytes on another project's source without target feedback or recalibration?

## Hypothesis

The [lossless test](2026-12-16-lossless-tool-routing.md) compares against a size-only learner. A calibrated size bucket lookup is a more direct alternative to a trained sidecar. Content signals from one project's source might transfer across publishers, or provide too little additional information to justify feature extraction.

## Predictions

Main prediction: content-aware learning from CPython reduces mean encoded fraction on Django package source versus the original calibrated size-bin rule, paired group interval above zero for savings.

Other predictions: the contextual reader beats the same size-only learner on Django source; it also saves versus calibrated bins on Django documentation.

If supported, test end-to-end cost under explicit latency and storage budgets. If not, keep the simpler tool unless another objective justifies learning. If inconclusive, quantify how often the calibrated selector already picks the best codec before expanding.

## Method

```
freeze the original readers and size-bin rule with no examination of measured results on either project
exclude files already present in the CPython cohort; include public Django package source and documentation
choose a single codec for each unseen file with neither repository identity nor trial compression as input
seal every choice before collecting any evaluation outcomes in either study
compare decoded bytes and achieved sizes within files; resample whole package families by domain
```

[Shared protocol](../../codec_choice/PROTOCOL.md). A new test corpus conditional on the same training draw. Not an aggregate across publishers, not a new fit or a retention test.
