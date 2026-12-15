# Does feedback improve the plans themselves?

**Yes, against four fixed priorities on this schedule.** With four complete constructive trajectories and a single final submission each, the learned residual raised harder-task mean relative score from 0.71432 to 0.95383. The choice-only pilot's ceiling no longer applies. This adaptation uses fresh public SelfImprove-Bench Farm tasks and the original executable scorer, not the official schedule or an unrestricted language model. The benchmark reference is not necessarily optimal; relative scores can exceed 1.

[Protocol](../../../farm_search/PROTOCOL.md) · [per-task grades](rows.json) · [paired estimates](result.json) · [submitted JSON strings](plans.json) · [verification and hashes](receipts/) · [practice actions](forks.json) · [loss curves](losses.json) · [standalone weights](weights/).

Each strategy executes four full schedules, selects the one with most predicted cash by the same public dynamics and submits it once. “Static” masks the ten situational inputs only on the learned branch; the underlying planner still knows the rules, legal actions and remaining horizon. “Shuffled” randomly reverses comparison labels, while “inverted” reverses every one. “Early” trained on 16 practice tasks vs 64. No read-time lookup. Mean CPU milliseconds include all four proposals but exclude the final simulator. Unique counts are means of distinct serialized schedules per four proposals.

## d5 · 128 tasks

| Priority | Reference reached | Relative score | Profit | Unique | CPU ms |
|---|---:|---:|---:|---:|---:|
| fixed | 11/128 | 0.71432 | 2421.29 | 2.62 | 2.83 |
| learned | 53/128 | 0.95383 | 3313.59 | 2.84 | 2.57 |
| inverted | 0/128 | 0.27313 | 930.39 | 3.31 | 2.97 |
| static | 13/128 | 0.77168 | 2632.58 | 2.12 | 2.92 |
| shuffled | 6/128 | 0.63405 | 2135.16 | 2.76 | 2.65 |
| early | 25/128 | 0.77329 | 2622.73 | 2.66 | 3.01 |

| Paired contrast | Score difference [95% interval] | Better / worse / tied | Reference gains / losses |
|---|---:|---:|---:|
| learned − early | +0.18054 [+0.15626, +0.20572] | 99/2/27 | 28/0 |
| learned − fixed | +0.23950 [+0.21624, +0.26287] | 122/0/6 | 42/0 |
| learned − inverted | +0.68069 [+0.65430, +0.70822] | 128/0/0 | 53/0 |
| learned − shuffled | +0.31978 [+0.29200, +0.34710] | 123/4/1 | 47/0 |
| learned − static | +0.18215 [+0.16199, +0.20295] | 120/2/6 | 40/0 |
| static − fixed | +0.05736 [+0.04355, +0.07207] | 76/2/50 | 3/1 |

## d3 · 64 tasks

| Priority | Reference reached | Relative score | Profit | Unique | CPU ms |
|---|---:|---:|---:|---:|---:|
| fixed | 26/64 | 0.93567 | 997.27 | 2.38 | 1.34 |
| learned | 56/64 | 1.07447 | 1152.73 | 1.89 | 1.47 |
| inverted | 0/64 | 0.33337 | 353.91 | 2.09 | 1.31 |
| static | 28/64 | 0.95871 | 1023.44 | 2.00 | 1.34 |
| shuffled | 29/64 | 0.96427 | 1035.47 | 3.45 | 1.54 |
| early | 50/64 | 1.05842 | 1135.47 | 2.03 | 1.46 |

| Paired contrast | Score difference [95% interval] | Better / worse / tied | Reference gains / losses |
|---|---:|---:|---:|
| learned − early | +0.01605 [+0.00288, +0.03016] | 15/2/47 | 7/1 |
| learned − fixed | +0.13880 [+0.10202, +0.17347] | 46/5/13 | 30/0 |
| learned − inverted | +0.74110 [+0.70987, +0.77454] | 64/0/0 | 56/0 |
| learned − shuffled | +0.11020 [+0.07461, +0.14680] | 41/8/15 | 29/2 |
| learned − static | +0.11576 [+0.09171, +0.14023] | 51/1/12 | 28/0 |
| static − fixed | +0.02304 [-0.00836, +0.05278] | 21/17/26 | 7/5 |

## How much evidence was available?

3,613 verified practice continuations at 663 branch points yielded 8,723 strict pair comparisons. This is richer than ordinary one-attempt feedback. Overlapping comparisons are not independent training worlds. The training loss of the full writer fell from 0.63756 to 0.36125. The 609 network parameters plus 34 normalizer values occupy 2,572 raw bytes in FP32, excluding architecture, serialization and the hand-coded constructor. The fixed rules and 17 engineered features supply substantial domain knowledge. No parent LM, free-form planning, retention under task replacement or recursive training is established. The early and final models were refits from scratch, not incremental optimizer updates.

[Prequential check](prequential.json): a model fit to only the first 16 practice tasks was tested on 6,576 strict comparisons from tasks 17–64. Match identical crop pairs and head where different states reverse which intervention pays more. Among 1,101 overlapping reversal pairs (193 within one farm), early contextual priorities got both right 530 times, fixed 41 and early static 10. The learned offset itself changed sign on 566 pairs; the static offset did not. This is a diagnostic of the training process before the 64-task refit, not an independent audit or comparable to the earlier Banking count.

## Integrity

Locked in `faf8120` and `5cd6714`; execution `4c65f452b6b15efe8875f6b3ae3b4f3d5ccf5c1c`. Pinned upstream `569438708d3de1989ba9cbcd0667bf79d2cc5d30`. One deterministic CPU fit per variant, no paid resources. Smoke: 126 practice plays, 36/36 final executions, decreasing loss and checkpoint equivalence. Trial: four processes; 4,608 proposals and 1,152 complete submissions. All submissions executed, all raw profits matched an independent inventory and cash replay, and all comparison intervals reproduced. Paired task resampling is conditional on this training stream; shared crops and overlapping mechanisms limit extrapolation. Local detailed archive `ignored/experiment-artifacts/farm-search-4c65f45/run/`. The full pre-grade proposal seal was `c72dba388b6656340054e8e53d2e41b215b0e656b87759838010c9b21fe24a24`.

Run `bash lab/farm_search/execute.sh /absolute/new/root smoke` and then the same command with `trial` in a clean checkout with the pinned local benchmark and previous manifest installed. Do not sort JSON object keys inside an executable schedule. To replay statistics from this portable folder use `lab.farm_search.stats.compare` on `rows.json`. No further test feedback was used to fit these weights.
