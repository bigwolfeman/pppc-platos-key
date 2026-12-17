# Experiment: Sparse deadline feedback

Status: planned

Date proposed: 2026-12-17 UTC
Owner: PPPC · available supervision

## Question

With 96 binary verifications, is one observed action per request more useful than verifying all four candidate dates on a quarter of the requests?

## Hypothesis

Evidence that a date was wrong narrows a choice but still leaves three valid possibilities. Semantic neighbors can share evidence. With a random uniform action, observing many partial constraints may compete with complete labels; a simple complete-case fit could be more efficient if too much effort goes to ruling out only one date.

## Predictions

Main prediction: one randomized verification per request beats all four on one quarter on held-out acceptance, paired mapping interval above zero.

Other predictions: using rejected attempts as partial labels improves over training on successes alone; the single-plan estimator beats a lexical estimator given the identical observations.

If supported, test context-dependent exploration. If not, favor complete labels where alternatives can be checked; test early stopping. If inconclusive, inspect the hit budget and compare an optimal label reconstruction version with honest costs.

## Method

```
mask the complete practice receipt bank with static random permutations, nesting prefixes to compare fixed budgets
for an accepted candidate use its one-hot target, for a rejection uniform mass over untried candidates
fit the same centered kernel ridge on practice text only, seal decisions, open evaluator only after all predictions
report held-out acceptance and the cost of the information actually made visible to each method
```

[Companion protocol](../../deadline_sparse/PROTOCOL.md), same trial, before any held-out measurement. No new GPU calls.
