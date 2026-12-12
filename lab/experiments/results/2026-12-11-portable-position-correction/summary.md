# Portable position correction · one read after calibration

**Can't tell:** subtraction 141/384 vs original 147/384, −1.56 percentage points, paired 95% family interval [−4.95, +1.82]. The previous task's preference was not a useful default here. Do not deploy it. This does not prove every global correction harmful.

The [old grid](../2026-12-11-self-cued-rule-application/rows.jsonl) covered every display order equally. Only its 1,152 unassisted score triples entered the fit. Removing the answer keys entirely reproduced the [exact frozen offset](../../../invariance/frozen_bias.json). Average centered historical logits A/B/C: **−0.31512, +0.07550, +0.23962**. At inference, subtract these from the initial scores, before mapping the winning displayed letter back to a destination. No access to any future scores, partner, answer, training or second pass. Equal 42,396 prompt tokens per method via shared logits.

| First-pass treatment | Correct / 384 | Both / 192 | Fixed / broken vs raw | A / B / C selected | Top ties |
|---|---:|---:|---:|---:|---:|
| Raw | 147 | 10 | — | 169 / 102 / 113 | 50 |
| Subtract | 141 | 9 | 32 / 38 | 271 / 67 / 46 | 0 |
| Add instead | 142 | 7 | 52 / 57 | 45 / 105 / 234 | 0 |

Correct labels under the initial display: 128 / 127 / 129. Subtraction vs addition −0.26 points [−4.95, +4.43]. Subtraction vs raw on complete pairs −0.52 points [−3.13, +2.08]. Integer inputs 63 vs 69 correct out of 192, string inputs 78 vs 78 of 192. The changed label mix is not evidence of better decisions. First displayed letter wins exact ties. Softmax probabilities are not used to fit this correction.

After scoring only, the descriptive average centered logits over all 2,304 plain displays were **+0.00735, −0.02178, +0.01443**; 276 had top ties. This new profile was never used to fit or choose an arm. Different prompt styles, operations, difficulty and readout near-ties travel together; these data cannot isolate which changed the bias.

[Compact results and exact shared file hashes](result.json). Same run as the [order audit](../2026-12-11-invariant-decision-audit/summary.md), [all raw rows](../2026-12-11-invariant-decision-audit/rows.jsonl), [manifest](../2026-12-11-invariant-decision-audit/manifest.json), [full results](../2026-12-11-invariant-decision-audit/result.json). See that report for the offline reconstruction, smoke, costs and caveats. Plan `c22cc09`, measurement commit `862cc61`, Qwen3.5-9B BF16, seed 0, paired 10,000-draw percentile intervals over 64 function families, no new rental or independent replication. No evidence of changes within the model.
