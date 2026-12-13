# Experiment: Score only rule acquisition

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · controlled CPU actor

## Question

With fixed domain tools and only binary outcome feedback, can a capped set of induced conditions outperform nearest-episode memory on hidden-dependent Banking L1 decisions?

## Hypothesis

A wrong score often excludes only one candidate. Combining observations across a scope may constrain a rule more than copying similar cases, especially for numeric boundaries.

## Predictions

Main prediction: higher held-out Banking L1 Hidden score with cumulative rules than nearest episodes, with a positive paired window interval.

Other predictions: cumulative rules beat the documentation-only actor on Hidden, and beat failures-only rules on Fully Specified tasks.

If supported, test the learned memory with a frozen natural language reader and no gold policy. If not, keep retrieval as the simpler baseline and localize the loss by workflow type. If inconclusive, use additional independent policy streams, not duplicated attempts on these tests.

## Method

```
freeze a common programmatic tool actor and five memory conditions
for each arm start fresh, observe only allowed serving records, decisions and binary scores
rebuild active memory after blocks, freeze throughout tests, attempt each case once
compare paired score changes over complete windows, report gains and regressions separately
```

[Controlled policy protocol](../../score_memory/PROTOCOL.md). No LLM or leaderboard claim. Use the pinned upstream runner, live tools inside the simulator, original schedule and reward.
