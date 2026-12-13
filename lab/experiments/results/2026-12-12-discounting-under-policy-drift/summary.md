# Discounting under policy drift

**Not supported.** Discounting the same types of evidence with a 64-task half-life lowered the equally weighted Hidden score by 12.72 percentage points [−29.24, −0.60]. L2: 105/186 vs 144/186, two gained and 41 lost. L3: 205/313 vs 219/313, 38 gained and 52 lost. This is not evidence against all forgetting. Early losses dominate: L2's first window alone accounts for 28 of its 39 net losses. L3 discounting helped in three windows and hurt in three. The L3 interval crosses zero. Changing the weights also changes how hard it is to meet the fixed support requirement. Choices affect which feedback the next update gets.

This comparison uses the upstream Banking L2/L3 streams and verifier, with a scripted CPU actor instead of a language model. No actor sees test scores, hidden criteria, task category or window. The primary is a contrast between two specific procedures, not a claim that a rote memory or language agent is superior. Resampling 5 and 6 entire windows separately within each tier tests sensitivity to window mix, not replication across independently drawn histories.

## Held-out outcomes

| Tier | Policy | Hidden | Fully specified | All | Fixed / broken vs manual | Final active / history | Final snapshot bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| L2 | Manual only | 26/186 | 201/201 | 227/387 | — | — | — |
| L2 | Five nearest | 51/186 | 131/201 | 182/387 | 43 / 88 | 420 / 420 | 94925 |
| L2 | Cumulative rules | 144/186 | 198/201 | 342/387 | 119 / 4 | 3 / 420 | 250 |
| L2 | Failures only | 74/186 | 116/201 | 190/387 | 69 / 106 | 5 / 239 | 380 |
| L2 | Discounted rules | 105/186 | 193/201 | 298/387 | 79 / 8 | 4 / 420 | 317 |
| L3 | Manual only | 53/313 | 238/238 | 291/551 | — | — | — |
| L3 | Five nearest | 103/313 | 181/238 | 284/551 | 83 / 90 | 504 / 504 | 114151 |
| L3 | Cumulative rules | 219/313 | 231/238 | 450/551 | 169 / 10 | 5 / 504 | 404 |
| L3 | Failures only | 135/313 | 101/238 | 236/551 | 123 / 178 | 5 / 315 | 364 |
| L3 | Discounted rules | 205/313 | 231/238 | 436/551 | 152 / 7 | 3 / 504 | 238 |

Active = exceptions, or the complete set of retained observations for the nearest baseline (five consulted per item). History = retained singleton decisions, not the number of all serving tasks. The final snapshot is serialized JSON, not a model token count or the training archive. Categorical exception lists may grow.

## Paired windows

Left minus right: `recent` vs `rules`. These are chronological windows of one fixed stream per tier; the learner is not told the window.

| Tier | Window | Hidden left | Hidden right | Fixed / broken | Fully specified left | Fully specified right |
|---|---:|---:|---:|---:|---:|---:|
| L2 | 1 | 0/35 | 28/35 | 0 / 28 | 31/39 | 37/39 |
| L2 | 2 | 26/37 | 30/37 | 0 / 4 | 40/40 | 40/40 |
| L2 | 3 | 25/36 | 29/36 | 1 / 5 | 40/40 | 39/40 |
| L2 | 4 | 30/39 | 34/39 | 0 / 4 | 41/41 | 41/41 |
| L2 | 5 | 24/39 | 23/39 | 1 / 0 | 41/41 | 41/41 |
| L3 | 1 | 6/30 | 10/30 | 1 / 5 | 40/42 | 41/42 |
| L3 | 2 | 25/51 | 47/51 | 0 / 22 | 38/39 | 38/39 |
| L3 | 3 | 34/51 | 24/51 | 17 / 7 | 38/38 | 36/38 |
| L3 | 4 | 45/62 | 46/62 | 4 / 5 | 35/35 | 33/35 |
| L3 | 5 | 52/65 | 50/65 | 11 / 9 | 40/40 | 39/40 |
| L3 | 6 | 43/54 | 42/54 | 5 / 4 | 40/44 | 44/44 |

## Other contrasts

| Paired difference | Percentage points [95% window interval] |
|---|---:|
| `l23_fully_specified_recent_vs_rules` | -1.24 [-4.96, 1.82] |
| `l23_hidden_recent_vs_rules` | -12.72 [-29.24, -0.60] |
| `l2_hidden_recent_vs_rules` | -20.97 [-51.11, -2.63] |
| `l3_hidden_recent_vs_rules` | -4.47 [-22.26, 8.71] |
| `l3_minus_l2_hidden_recent_vs_rules` | +16.49 [-10.01, 49.28] |

## What transferred

A single bit for a failed batch doesn't identify a bad line. All learners therefore ignored composite feedback. They used public workflow code to compose their learned single-case rules at test time. Descriptively, cumulative rules solved **202/263 hidden multi-part cases vs 19/263** with just the documents: 186 gained and three lost. L2 ranked alternatives: 39/60 vs 5; batches: 35/35 vs 0. L3 ranked alternatives: 75/104 vs 14; batches: 53/64 vs 0. On fully specified multi-part cases they retained 90/92 vs 92/92. This tests reuse of the component rules, not learning how to compose them. It was not the registered primary.

## What failed

On L2 the cumulative learner missed **all 12 hidden limit cases** (seven singles and five ranked) in the last window. It had no active limit exception at the end. In a post-hoc audit on serving data only, I refit the same rule inducer on that category. The full 69 singleton log produced no exception. The final 18 singleton decisions alone produced one. At its estimated boundary, **20 earlier approvals had earned positive scores and the latest five had all failed**. A pooled contradiction count suppresses this correction. The last window was selected using evaluator timing for diagnosis only. It is not a usable change detector and no alternative test score was requested. L3 had a different pattern: the same cumulative approach solved 37/37 hidden limit cases but only 89/156 hidden transaction cases. This is not universal threshold recovery.

[Reproduce this diagnostic](diagnose.py) with the full local archive as `python -m lab.experiments.results.2026-12-12-discounting-under-policy-drift.diagnose ignored/score-memory`. Use [the joint archive](../2026-12-12-score-only-rule-acquisition/summary.md#audit-and-reconstruction) for all precommitted outcomes. No L2/L3 hidden policies inspected. Upstream fingerprints OK, 15 isolated processes, 11,324 episodes including all controls, no regraded cases. [Controlled protocol](../../../score_memory/PROTOCOL.md), predictions `0f65ad7`, implementation `e705ddb`.
