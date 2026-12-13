# Scoped evidence retirement

**The admission hurdle made a rare skill disappear.** Under the fixed two-unit margin over the documented default, aging evidence only when the project recurred beat aging it on every task: 1,076,622 vs 897,701 correct out of 1,179,648 evaluations. Local decay fixed 200,008 and broke 21,087. All 256 paired worlds favored it, +15.17 points [14.52, 15.82]. But removing that margin reversed the ordering: local 1,108,745 vs global 1,116,041, −0.62 [−0.81, −0.42]. The clock-by-hurdle interaction was +15.79 points [15.14, 16.43]. Do not infer that local time always wins.

## Why this happens

All three scores for a project shrink together during unrelated work on the global clock. Multiplication by a positive constant cannot change the winner (apart from rounding), but a lead of 3 becomes 1.5 after 64 unrelated tasks. The default takes over without a single contrary observation. Local time prevents that silent reversal. Conversely it can discount useful history too fast on the busiest projects. Removing the hurdle stops reversion during inactivity but does not stop old evidence from losing influence when new evidence arrives.

| Last 64 checks per project | Cases | Cumulative | Global | Local | Global no hurdle | Local no hurdle |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 589,824 | 589,780 | 465,038 | 573,904 | 576,070 | 586,512 |
| Changed already | 528,633 | 195,084 | 408,370 | 443,796 | 482,581 | 461,256 |
| Change pending | 61,191 | 61,125 | 24,293 | 58,922 | 57,390 | 60,977 |
| All | 1,179,648 | 845,989 | 897,701 | 1,076,622 | 1,116,041 | 1,108,745 |

The no-learning default got 392,472. Cumulative without the hurdle got 845,172. The local-vs-global effect with the hurdle was +18.46 [17.15, 19.83] on stable projects but +4.63 [4.37, 4.90] overall when weighted by arrival rates. Rare projects got 250,062 vs 126,943 right; busiest projects 282,355 vs 288,159, each out of 294,912. No score is a real-world success probability.

| Switch timing / noise | Global | Local | Fixed / broken | Global no hurdle | Local no hurdle |
|---|---:|---:|---:|---:|---:|
| Midpoint / clean | 154,398 | 180,421 | 28,676 / 2,653 | 187,734 | 182,082 |
| Midpoint / independent | 144,564 | 173,047 | 32,458 / 3,975 | 181,880 | 180,714 |
| Midpoint / bursts | 143,954 | 169,913 | 31,566 / 5,607 | 179,520 | 177,876 |
| Local / clean | 158,402 | 189,951 | 32,849 / 1,300 | 193,489 | 190,706 |
| Local / independent | 148,461 | 183,618 | 38,084 / 2,927 | 187,703 | 190,046 |
| Local / bursts | 147,922 | 179,672 | 36,375 / 4,625 | 185,715 | 187,321 |

Each row has 196,608 checks. The independent unit is a synthetic world, not a check. All methods, schedules and noise settings share that world's underlying projects and chosen actions. Changes are single switches, the projects are supplied, the possible rules known, and logging actions random. This tests the update math, not rule discovery, autonomous exploration, a language model or ServeLearnBench. A score alone can exclude an action when feedback is reliable, but not identify the correct replacement. Do not deploy unrestricted no-hurdle updates from this exercise.

[Protocol](../../../scoped_retirement/PROTOCOL.md), predictions `8892da3`, run `abe89aa`, no model inference. [Counts and world-bootstrap intervals](result.json). The compressed `worlds.npz` contains all 128 checkpoints (world, schedule, noise, policy, block, project) and change status. Recompute using `python -m lab.scoped_retirement.run mode=verify root=lab/experiments/results/2026-12-13-scoped-evidence-retirement`. No extra benchmark reward queries. Two disjoint smoke seeds and 41 unit tests passed including independent sequential and scalar checks.
