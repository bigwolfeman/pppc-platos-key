# Is there a useful tail of exceptions?

Exploratory analysis on the [closed single-bit test](../../experiments/results/2026-12-17-one-bit-intercept/summary.md), not a new population. [Base-rate sensitivity](../learned-base/NOTES.md) found that always intervening can harm frequent cases more than it helps the others. Question: are **confident disagreements** worth applying? Avoid different evidence on the two sides. No new model calls or learning on held-out observations.

```
recover the archived eps1_zero policies (failure-aware without global intercept) and their chosen-action receipts
reconstruct a context-free baseline solely from their uniformly randomized exploration subset
for each activation read candidate C = argmax of the old local score, and constant B = best estimated hit rate
allow C to override B iff C differs and its score minus B's score exceeds a fixed margin
compare the exact same realized disagreements under an equal-count uniformly random override in expectation
check whether earlier logged feedback can forecast the realized gain of this test plan
```

## Locked diagnostic choices · 2026-12-17

Use `lab.bias_stream` and full 616-step snapshots, same 32 assignment blocks, all 16 coupled replicas, raw single-view pre-head. Use only the randomized epsilon draws `u0<0.1` in the actor's log for B. Estimate each action's success by `(1+yes)/(4+trials)`; no samples means 1/4. This is **not** the adaptive base-rate learner in the earlier spike and it incurs no extra calls. No action-label or category fields used in computing B or C. Ties go to the first maximum. Fixed thresholds 0, 0.5, 1, 2, 4, 8 in logit units; **no selection of a winner**. Score = logit difference, not predicted net benefit. Report acceptance of overrides (number applied), beneficial and harmful changes, residual wrong-to-wrong, per-arm rare/majority hits and misses, and how often B actually learned the dominant action. For each stream and replica the expected net gain under random acceptance is applied count times the overall signed gain divided by all disagreements (0 if none). Do not use that expectation to choose what to deploy.

For a separate diagnostic of *prequential* feedback, condition on each request's proposed action and baseline from past data only, before the current feedback. Reconstruct the same bias-off learner from the archived one-bit log and verify the randomized behavior actions, plus final weight and greedy test choice parity. Estimate net correctness of each threshold over **all practice arrivals** via inverse propensity weighting for differences: on selected overrides, count returned positive for logged C divided by `0.925` minus returned positive for logged B divided by `0.025`, else zero. Contrast with realized prequential gain, measured offline only. With 10% independent bit flips compare this estimate to the difference of observed success probabilities, 0.8 times true difference. Record variation by block. This is a highly variable lagging estimate of past proposals, not an estimator of a particular fixed future checkpoint. No access to other responses while making decisions. Require exact candidate and receipt replay, independent no-randomization baseline, and preservation of all counts; no more than one paid bit per arm and no new verification. Report all thresholds even if no overrides. No confidence gate justified from looking at the closed curve alone.
