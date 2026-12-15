# Selecting complete Farm plans

The sidecar transferred a useful preference but not a demonstrated planning skill. Choosing by return per seed cost per growing day won 17/20 practice comparisons, 19/20 standard holdouts and 20/20 harder holdouts. Four writes and one read picked the more profitable schedule on 40/40 holdouts. Always using that single planner got 39/40. Choosing between two schedules cannot rescue any of the 32 tasks on which neither schedule reached the reference. No recursive self-improvement or official agent score is claimed.

[Protocol](../../../field_views/PROTOCOL.md) · [frozen choices and simulator outcomes](rows.json) · [computed results](result.json) · [shared model manifests, budget, gates, offline replay and timings](../2026-12-14-archived-banking-consolidation/summary.md). Registered `e65528e`, model and evaluator `cb785bc`. Only one shared rental. Original `farm_ace.json` train seed 20260915, holdout seed 100, selector seed 0. Native manifest generation including cross-game scheduling; only the 20 original d3 Farm practices teach. Four passive replays not rewarded again. The two planners are handwritten. Each submits one complete JSON action preserving operation order to unmodified upstream `FarmBenchmark.play`. All 80 holdout simulations completed **after** sealing the choices. Two outcomes per practice task and scoring a chooser instead of a generative agent make this an adaptation.

On d5, native relative score 0.39452 rose to 0.65485 for both single-read writers, mean profit 1,380.5 to 2,190 (+809.5); 13 better, zero worse. A word-count control, either two-view transformation, and the single return-rate strategy achieved the same score. Reversing feedback chose the worse action 20/20. These controls make it hard to explain the gain as general understanding of farming. The last four-view matrix had numerical rank 15, but 99.94% of squared mass lay in the first two directions. Truncation changed no Farm choices.

Seven unique plan pairs recurred on eight d3 holdouts under different catalogs. The d3 four-write selector chose the better plan on all 8 repeats (mean 0.7209) and 12/12 novel pairs (0.8746); ordinary writing got 8/8 and 11/12 (0.7209 and 0.8636). No d5 plan pair recurred from practice. No rendered four-view token sequence was shared across roles after restoring full catalogs. Same plans under distinct catalogs are still not independent tests of strategy generalization.

A separate [visible ledger calculation](../../../spikes/visible-farm-arithmetic/NOTES.md) fixed after launch, before any holdout play, reproduced 80/80 profits and chose 40/40 better candidates. No model, verifier access or learning needed for that comparator. This is a domain-specific control, not a replacement for the official reward. `baseline` means net per plot-day, `rival` return rate, `oracle` hindsight best of two. Success is meeting the simulator reference, not selecting the better candidate. Intervals resample the 20 paired tasks per difficulty separately.

## d3

20 distinct plan pairs, 20 with unequal scores, all 20 tasks included.

| Arm | Mean relative score | Mean profit | Reference /20 | Higher when unequal | Better / worse than native |
|---|---:|---:|---:|---:|---:|
| native | 0.68543 | 720.75 | 3 | 7/20 | +0/−0 |
| one_one | 0.80649 | 853.00 | 6 | 19/20 | +12/−0 |
| four_one | 0.81311 | 862.00 | 6 | 20/20 | +13/−0 |
| one_four | 0.79700 | 846.50 | 5 | 18/20 | +11/−0 |
| four_four | 0.80950 | 858.50 | 6 | 19/20 | +12/−0 |
| exchange | 0.80950 | 858.50 | 6 | 19/20 | +12/−0 |
| relist | 0.81311 | 862.00 | 6 | 20/20 | +13/−0 |
| swap | 0.55736 | 581.75 | 2 | 1/20 | +0/−6 |
| vote | 0.67710 | 716.50 | 4 | 8/20 | +4/−3 |
| combined | 0.81311 | 862.00 | 6 | 20/20 | +13/−0 |
| double_gain | 0.81311 | 862.00 | 6 | 20/20 | +13/−0 |
| rank2 | 0.81311 | 862.00 | 6 | 20/20 | +13/−0 |
| lexical | 0.78800 | 837.00 | 5 | 18/20 | +11/−0 |
| baseline | 0.55048 | 578.25 | 2 | 1/20 | +1/−7 |
| rival | 0.80061 | 850.00 | 5 | 19/20 | +12/−0 |
| oracle | 0.81311 | 862.00 | 6 | 20/20 | +13/−0 |

Paired differences in relative score. Counts pool tasks. Secondary comparisons are descriptive, not adjusted for multiplicity.

| Arm minus comparator | Difference | 95% interval | Better / worse / tied |
|---|---:|---:|---:|
| combined − double_gain | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| combined − four_four | +0.0036 | [+0.0000, +0.0108] | 1 / 0 / 19 |
| combined − vote | +0.1360 | [+0.0642, +0.2184] | 12 / 0 / 8 |
| exchange − relist | -0.0036 | [-0.0108, +0.0000] | 0 / 1 / 19 |
| four_four − four_one | -0.0036 | [-0.0108, +0.0000] | 0 / 1 / 19 |
| four_four − one_one | +0.0030 | [-0.0108, +0.0199] | 1 / 1 / 18 |
| four_one − baseline | +0.2626 | [+0.1907, +0.3377] | 19 / 0 / 1 |
| four_one − lexical | +0.0251 | [+0.0000, +0.0717] | 2 / 0 / 18 |
| four_one − native | +0.1277 | [+0.0698, +0.1890] | 13 / 0 / 7 |
| four_one − one_one | +0.0066 | [+0.0000, +0.0199] | 1 / 0 / 19 |
| four_one − swap | +0.2558 | [+0.1844, +0.3297] | 19 / 0 / 1 |
| one_four − one_one | -0.0095 | [-0.0411, +0.0162] | 1 / 2 / 17 |
| rank2 − four_one | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |

## d5

20 distinct plan pairs, 20 with unequal scores, all 20 tasks included.

| Arm | Mean relative score | Mean profit | Reference /20 | Higher when unequal | Better / worse than native |
|---|---:|---:|---:|---:|---:|
| native | 0.39452 | 1380.50 | 0 | 7/20 | +0/−0 |
| one_one | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| four_one | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| one_four | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| four_four | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| exchange | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| relist | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| swap | 0.30067 | 1073.25 | 0 | 0/20 | +0/−7 |
| vote | 0.54618 | 1778.00 | 2 | 9/20 | +6/−4 |
| combined | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| double_gain | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| rank2 | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| lexical | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| baseline | 0.30067 | 1073.25 | 0 | 0/20 | +0/−7 |
| rival | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |
| oracle | 0.65485 | 2190.00 | 2 | 20/20 | +13/−0 |

Paired differences in relative score. Counts pool tasks. Secondary comparisons are descriptive, not adjusted for multiplicity.

| Arm minus comparator | Difference | 95% interval | Better / worse / tied |
|---|---:|---:|---:|
| combined − double_gain | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| combined − four_four | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| combined − vote | +0.1087 | [+0.0493, +0.1778] | 11 / 0 / 9 |
| exchange − relist | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| four_four − four_one | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| four_four − one_one | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| four_one − baseline | +0.3542 | [+0.2491, +0.4682] | 20 / 0 / 0 |
| four_one − lexical | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| four_one − native | +0.2603 | [+0.1413, +0.3919] | 13 / 0 / 7 |
| four_one − one_one | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| four_one − swap | +0.3542 | [+0.2491, +0.4682] | 20 / 0 / 0 |
| one_four − one_one | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
| rank2 − four_one | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 20 |
