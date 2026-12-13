# Experiment: Score only rule acquisition

Status: success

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

## Results

[All conditions, held-out rows and replay](../results/2026-12-12-score-only-rule-acquisition/summary.md). On hidden items, cumulative rules 76/84, nearest 24/84, manual 0/84. On fully specified items, 94/94 with cumulative rules vs 67/94 with failures only. All 8 cumulative hidden misses were transfers in window four. See the pre-run L1 independence caveat in the protocol.

## Verdict

supported: +61.90 percentage points [41.30, 79.55], 52 gained, none lost vs nearest on the registered hidden slice. An engineering comparison on this fixed stream, not a blind confirmation, general superiority over retrieval or language-model evidence.

## Updated hypothesis

Positive observations constrain how exceptions generalize. Test whether a frozen language reader using a bounded rule summary can preserve that specificity on new, untouched streams. The domain-specific tie priors and public field parsing still need to be separated from the memory representation.
