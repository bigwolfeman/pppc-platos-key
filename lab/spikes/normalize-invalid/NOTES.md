# Invalid original normalization trial · 2026-12-17

**Gate 5 failed. No valid primary verdicts for any of the three questions.** [Protocol](../../normalize/PROTOCOL.md), original preregistration `8da23fb`, attempted measurement at `216cf05`, [unmodified raw summary data](../../experiments/results/2026-12-17-normalize-trial/summary.json). The null decomposed learner using random simulated receipts exceeded the E0 baseline on novel conventions by approximately 3.0 pp [0.7,5.2]. The rule explicitly called this invalid. No exemption for an apparently robust positive main comparison. The three original predictions and draft conclusions in this directory are an audit trail; the original classifications in the implementation branch are superseded. No tuning on those tests. The linked tables and public synthetic bank are retained for reproducibility only.

```
review rejection rule independently; separate input-only advantages from information flowing through verified receipts
freeze a fresh trial only after addressing budget accounting and access to privileged fields
test whether changing hidden answers under a fixed visible view leaves every null decision unchanged
report random-feedback behavior as a substantive comparison, do not assume a weak baseline defines chance
```

A random target can still help relative to a weak heuristic when the publicly visible, valid output menu is constrained. That is a hypothesis, not proof. A separate issue identified in review: several original logs evaluated the remainder of the last record before truncating to the receipt prefix. Fitted observations did not exceed the prefix, but the physical last-record charge could. A fresh run should enforce budgets at the receipt boundary, not just by slicing afterward.

## Diagnostic plan after withdrawal

Use only the original 32 novel streams, at 512 observed receipts. No new holdout, no confirmations. Reproduce the old random-null choice and charge counts exactly, then change the **same** learner's input to public-only objects omitting all truth fields, full practice records with randomized bit stream and no verifier. Use 16 null streams per fixed training set (`default_rng([20261217,s,2])` for draw zero and an additional trailing draw number for 1..15). Compare E0, expected uniform valid expert output, expected uniform valid output over all actions, a public outside-first policy uniformly choosing novel outputs where available (else E0), random-fit gate without residual, and full random-fit decomposed model. Compute gain/loss by exclusion of valid expert outputs and number of valid unique outside candidates. Count changes and accepted outputs on each kind, tabulate how often the extra output wins, and measure variation across random log replicas. Do not treat simulated replications as independent draws of the workload. Stop on mismatch with the original logged null or on a hidden-field read by the public learner. This is diagnostic only, not the next registered fresh test.
