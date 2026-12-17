# Learn the base rate without seeing every label

Retrospective CPU analysis after [global rate sensitivity](../slow-prior/NOTES.md). Same situation schedule and noise, archived states. No fresh claim. The reference dominant action is not available to a local learner. Compare a cheap per-action success estimate from its own one-bit log vs an intentionally separated contextual correction.

```
start each actor by choosing actions 0,1,2,3 in that order on the first four distinct requests
then explore on 10% using the common randomized assignment, otherwise choose argmax
prior-only: maximize (successes+1)/(attempts+4), separately for each action, every selected bit counts
local-only: zero intercept, same past-mean normalized activation vector and failure-aware SGD step 1 as before
separate: use global log smoothed rates as fixed offsets when scoring, update only the input-dependent weight matrix
    collect global counts only from forced warmup and randomized choices to avoid conditional-selection distortion
    also test counting every self-selected action, with selection bias, as a diagnostic
compare 0.5 and 1 times log prior strength, fixed before running; no momentary confidence threshold
```

One own action and one bit at each step per arm, never another plan. Four balanced and four skewed rotations × clean/10% flipped replicas per stream. Prior-only uses all outcomes because its own decisions do not depend on the input; the deliberately biased all-data hybrid does. Report true cumulative hits including exploration, final test hits and frequent vs infrequent counts, no cost assumptions beyond the one-bit contract. Include noisy skewed behavior; no minority denominator for balanced cells in claims. No privileged state in training; derive the frequent **evaluation** label from the simulated rotations. Matrix shrinks to zero for the context-free arm. Attribution, archive, labels and inference scope inherited from the [registered trial](../../bias_stream/PROTOCOL.md). Run `PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lab/spikes/learned-base/check.py ROOT OUTPUT` from the repo with the archived bias-stream root. No additional monetary cost. The goal is to understand limitations, not select or install a universal setting.

## Observations · 2026-12-17 UTC

[All block counts](result.json) in balanced, balanced noisy, skewed and skewed noisy order. Each cell: true practice hits, held hits, held hits on designated frequent label, held hits on all other labels. All 78,848 presentations per condition reuse 616 public descriptions. Under skew, 51,200 dominant and 27,648 other assignments. Alternative-label poisoning of block zero left actions and predictions invariant for all six conditions.

| Policy | Balanced practice | Balanced test | Noisy balanced test | Skewed practice | Skewed test | Noisy skewed test | Skewed frequent / other hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior only |19,201|19,792|19,856|47,428|51,200|51,200|51,200 / 0|
| Context only |27,260|34,528|31,625|32,560|38,659|35,929|28,570 / 10,089|
| Probes × 0.5 |26,471|33,941|31,453|36,728|43,500|39,604|35,394 / 8,106|
| Probes × 1 |25,673|32,678|30,606|41,227|48,939|44,434|43,882 / 5,057|
| All × 0.5 |26,756|34,416|31,207|39,342|44,131|40,648|36,007 / 8,124|
| All × 1 |25,878|33,494|30,737|45,417|49,966|46,733|45,273 / 4,693|

The mode was not an inaccessible oracle: a context-free learner found it in every skewed workspace. Adding context without admission lost overall, even at full prior strength. `all_1` traded 5,927 dominant misses for 4,693 rare hits, a net loss of 1,234. Yet in the nearly balanced setting `all_1` recovered 13,702 more than prior alone. These are comparisons of whole policies with their own effective feedback histories. Updating the prior on all self-selected observations was sometimes better than using just randomized probes, not proof that the sample is unbiased. No architecture here wins across every prevalence, noise and loss condition. A defensible next test is a **risk / coverage curve for exceptions**: does concentrating overrides on high-confidence disagreements improve both total utility and rare hits? No oracle prevalence input, new test required for any promoted rule.
