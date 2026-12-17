# Experiment: Verify actionable disagreements

Status: planned

Date proposed: 2026-12-17 UTC
Owner: Home learning · verification selection

## Question

Given two already learned branches and a limited number of alternative executions, is it better to verify only when their actual choices differ?

## Hypothesis

Unlike a vote among random bootstrap predictors, disagreement between the two available actions of an addressable system defines a strict opportunity to learn which branch to select. Even perfect verification cannot teach the gate to change behavior when both branches take the same action. Selection might still harm transfer by focusing on a narrow subset.

## Predictions

Main prediction: at eight comparisons, actionable-first selection reduces excess cost vs uniformly sampled verification using the same gate learner, paired stream interval above zero on the practice wording.

Other predictions: verified strict disagreements increase; targeting the smallest absolute gate margin does worse than targeting action disagreement.

If supported, test the budget advantage against a method that allocates one or two cheap probes before deciding to explore. If not, keep uniform as a baseline and inspect what kinds of decisions were missed. If inconclusive, test a setting with more than two viable actions or different costs of verification.

## Method

```
permute the 48 unpaired practice jobs identically per stream
rank actual branch disagreements before agreements without observing an outcome, preserving order inside each bin
compare equal prefixes to random order and smallest frozen gate margin; count real verification work separately
fit same weight-only reader after 2, 4, 8, 16, 32 and 48 verified comparisons
score presealed choices on independent public SQL tasks; test all-case regret at eight
```

[Scope, gate, costs and controls](../../return_gate/PROTOCOL.md). Shares outcomes with the registered return-trained switch. The extra computations for rollout, training and verification are not free.
