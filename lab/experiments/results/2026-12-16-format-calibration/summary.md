# Recovering a fixed reader without new reward labels

[Registered prediction](../../successes/2026-12-16-format-calibration.md) · [protocol](../../../format_bridge/PROTOCOL.md) · [costs](cost.npz) · [scores](scores.npz) · [result](result.json) · [joint seals](both.sha). Committed `27b0a24`, measured `53fadba`. Separate frozen inputs inherited from the [first trial](../2026-12-16-sqlite-conditional-reader/summary.md): 1,024 source observations taught a linear predictor of four operational quantities; each of 32 readers used 24 prior cost comparisons. The same 32 **new** ungraded workloads are rendered in each of nine ways, ordered labels exchanged, and the predicted vector of the standard prompt becomes the calibration target. Full affine uses a 4×4 matrix and bias per style. No new rewards for alignment, but this is additional, explicitly paired information. No template selection learned in this result.

Test: 512 fresh in-memory workloads, 256 paired families, 95 strict reversals, 159 stable and two pairs with a tied action. Each repeats in all styles. Repeating a rendering does not add independent tasks. Primary averages the last seven per situation, then bootstraps whole streams of 16. One fixed set of anchors and templates. Mean regret is the fractional VM work above the cheaper plan per workload. Plan answers must be identical; it is not a speed claim.

| Rendering | Original excess | Offset | Affine | Both-correct, affine /95 |
|---|---:|---:|---:|---:|
| Standard, control | 0.57% | 0.57% | 0.57% |81|
| Previous failure |26.59%|6.33%|2.56%|60|
| Bullets |8.94%|5.68%|2.55%|76|
| Record |26.59%|8.56%|8.79%|18|
| Narrative |8.94%|6.11%|3.61%|51|
| Percentage first |8.94%|6.54%|3.48%|45|
| SQL first |8.94%|4.30%|1.78%|57|
| Count in words |6.88%|3.71%|1.50%|63|
| Complement |8.94%|9.41%|3.28%|39|

| Seven new formats | Optimal /3,584 | Both /665 | False flips /1,113 | Mean excess |
|---|---:|---:|---:|---:|
| Native, exchanged |1,880|0|0|13.98%|
| Raw activation choice |1,729|18|14|17.82%|
| Translated, uncorrected |1,959|3|6|11.16%|
| Offset |2,325|93|172|6.33%|
| Diagonal |2,550|180|184|5.25%|
| Affine |2,761|349|259|3.57%|
| Shuffled |1,606|7|163|18.41%|
| Fit to exact anchor fields |2,754|344|260|3.54%|
| Typed old reader |3,479|630|70|0.17%|
| Arithmetic plan proxy |3,584|665|0|0.00%|

The correction trades more false flips for more correct reversals. It beat offset in 28/32 streams, and uncorrected in all 32. A four-coordinate intervention matched the exact-target fit closely, not evidence that they are equivalent. Action never requires the paired audit situation. [Companion study](../2026-12-16-unknown-format-selection/summary.md) removes the template identifier.

## Verification

Independent replay of every answer, construction cost and plan count (1,024); bootstrap checked independently; second affine fit via augmented pseudoinverse reproduced the coefficients to 2.14e−14. Compiled state vectors reproduced all affine and control decisions. Replay `lab.format_bridge.analysis.report` with decompressed scores dictionary and `observations[:,:2]` of cost bank. Use `SOURCE_WEIGHTS` pointing to `query-e73dedb/trial/fit` for frozen source weights. `lab/blind_bridge/execute.sh` interleaves primary on separate pinned checkout with companion before grading either. Local archive `ignored/experiment-artifacts/bridge-53fadba`; [resource ledger](resource.json), [model seal](capture-seal.json), [receipts](receipts/). Tiny then real 576-prompt repeated smoke; 9,792 trial prompts once each, 1,192,576 tokens, one L40S with 175.52 s main capture, 17.45 GiB peak. Mean GPU 93.86% in 98 phase samples; 42.35% on 223 samples incl setup, not full rental. Export verified, VM deleted, 690.889 s runtime ~$0.449 for both tests. First local audit compared a tuple to its JSON array and stopped; normalizing the container for comparison verified unchanged predictions and grades, no reruns or retuning.
