# Does global evidence need a slower write?

Post hoc on the [closed intercept cohort](../../experiments/successes/2026-12-17-one-bit-intercept.md), no fresh verdict. Fixed before remeasurement. With unit local inputs, an intercept update contributes a constant to every future request while the data-dependent update scales by their cosine. That can swamp conditional decisions; a genuine base rate still matters. Can a small global term capture the frequent action without the variance of SGD at unit global step? Use already observed pre-head vectors, no additional GPU. No user data or deployment.

```
reproduce the archived actors for 32 mapping blocks, all rotations, clean and noisy, balanced and skewed
freeze local step 1, greedy with epsilon=.1, failure-aware rule, strict single outcome, same schedules and shared randomness
for global step gamma = 0, 1/256, 1/64, 1/16, 1/4, 1 and inverse-square-root step 1/sqrt(t) (one-based):
    simulate the actor's own actions and bits, train W with step 1, update b with step gamma
    score real practice choices and terminal greedy held-out predictions; report modal vs non-modal separately on skewed
require endpoint parity with the archived matched controllers before interpreting this sensitivity curve
```

Use the same FP32 GEMV and arrays as `lab.bias_stream.core` for exact endpoint checks, including softmax and noise. Theories about conditioning are exploratory. Report **all** settings and raw counts, not a primary winner, and do not claim independent evidence for a best setting after observing results. This does not change the deployed default. Inspect whether results rely only on the dominant label. If promising, freeze a single low-cost rule and assess independent tasks before promoting it.

## Outcomes · 2026-12-17 UTC, no new evidence set

The two endpoints reproduced every original practice action and final decision. Initial command failed before loading the data due to an incorrect relative path for the lock; corrected. Run `PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 python lab/spikes/slow-prior/check.py ARCHIVE OUTPUT.json` at the repository root with the original study archive. [Numbers](result.json) per setting × 32 blocks × balanced, balanced noisy, skewed, skewed noisy; final axis `[true practice hits, test hits, test hits on designated frequent action, hits on others, frequent target count, frequent predictions]`. In balanced conditions “frequent” only designates the slot with 20 rather than 19 categories. Aggregate denominators 78,848, including 51,200 dominant and 27,648 other cases on skewed. All policies see exactly one chosen-action bit per request. Every row has identical local step size of one.

| Global rate | Balanced practice | Balanced test | Noisy balanced test | Skewed practice | Skewed test | Noisy skewed test | Dominant correct | Other correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none |27,204|34,740|31,570|32,342|38,576|35,982|28,510|10,066|
| 1/256 |27,276|34,583|31,167|33,276|40,166|37,174|30,493|9,673|
| 1/64 |27,254|34,547|31,597|37,130|47,218|43,297|40,427|6,791|
| 1/16 |26,747|34,066|31,333|44,849|51,612|50,320|48,849|2,763|
| 1/4 |26,104|32,584|29,552|46,203|51,146|48,810|48,199|2,947|
| full |24,235|28,742|27,131|42,383|47,335|42,379|42,973|4,362|
| 1/√t |26,884|34,382|31,209|46,967|51,611|50,251|49,090|2,521|

Both 1/16 and inverse-square-root gave a useful compromise in total accuracy, separated by **one** test action on skewed inputs. But 1/16 beat the known-mode constant by only 412 decisions: it gained 2,763 non-modal successes while sacrificing 2,351 modal cases. With no intercept, 10,066 non-modal cases were correct. This is a rare-choice tradeoff, not a universal solution. The known-mode baseline has privileged access to which deadline is frequent. Compare an online estimate of that mode, measure accuracy *conditioned on being an exception*, and price the cost of deviating from the mode before investing in another GPU pass. The mode itself is a property of the synthetic assignment, not provided to the learner. No tuning on these rows establishes generalization.
