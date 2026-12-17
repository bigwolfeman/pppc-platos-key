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

## Diagnosis, closed data only

The [input-only replay](result.json) reconstructed all 32 original per-stream null counts from text alone plus a random number generator, with no hidden fields in either the training or inference objects. E0 got 6,907/12,288 (56.21%). The random-feedback learner scored 59.18% in the original draw; across 16 repetitions on these same cases it averaged 59.10% (57.59–60.55%), above E0 in all 16 draws. Its no-residual version averaged 56.63%.

**No true feedback is needed to beat E0.** In all 3,977/12,288 cases with any valid output outside the three expert suggestions there was only one distinct such output. Use it, otherwise E0: 7,617/12,288 (61.99%). For counts this public fallback scored 55.92% vs E0 36.59%; for amounts it was worse (65.49% vs 69.27%). Over all noise draws, changing from the no-residual random fit to the full random fit gained 13,862 choices and lost 9,008; every such change was on a one-outside-output record. The count subset alone gave +7,791/−2,426. On these data **the choice to exit the expert set** is the only novel decision. Picking among multiple distinct new actions was never tested. Do not credit this to a learned ranking among novel alternatives.

This demonstrates that the original gate's assumed chance baseline was not justified; it does not rehabilitate the study or prove the entire harness free from every error. Null invariance under hidden-field changes and comparison with a matched random-feedback model answer different questions. The zero-feedback control was proposed after inspecting the closed results and must be tested as a fixed comparator on fresh workloads.
