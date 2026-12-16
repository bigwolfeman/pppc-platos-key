# Paired results over 48 independent streams

Gates: `{"reference_frozen_optimal": [1534, 1536], "keys_unique": true, "ticks_cpu_winner_agree": {"count_range": [1015, 1536], "cover2_sum": [336, 1536], "exists_limit": [1444, 1536], "sum_eq": [860, 1536], "order_limit": [1148, 1536]}}`

Frozen heuristic mean test ticks per stream: 194,527.

| Arm | Tick reduction vs frozen [95% CI] | Streams better | CPU reduction [95% CI] | Net ticks after verification [95%] | Jobs better / worse than frozen | Optimal jobs (ticks) | Mean verification ticks | Verified jobs | Promotions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `watch` | +10.7% [+8.8, +12.7] | 39 / 48 | +4.5% [+3.4, +5.7] | -121,255 [-128,752, -113,743] (0 / 48 > 0) | 521 / 93 | 2390 | 142,324 | 42.6 | 1.5 |
| `watch_random` | +13.8% [+11.8, +15.6] | 41 / 48 | +3.7% [+2.3, +5.0] | -124,267 [-131,867, -116,564] (0 / 48 > 0) | 716 / 215 | 2463 | 151,191 | 42.6 | 1.3 |
| `watch_all` | +15.8% [+13.9, +17.6] | 43 / 48 | +4.9% [+3.6, +6.2] | -326,555 [-333,243, -320,054] (0 / 48 > 0) | 794 / 147 | 2609 | 357,693 | 100.0 | 1.2 |
| `watch_nogate` | +15.5% [+13.9, +16.9] | 47 / 48 | +6.2% [+5.1, +7.4] | -119,482 [-127,181, -111,781] (0 / 48 > 0) | 770 / 164 | 2568 | 149,823 | 42.6 | 0.0 |
| `watch_shuffled` | -2.7% [-4.4, -1.1] | 8 / 48 | -1.6% [-3.1, -0.3] | -138,462 [-144,829, -131,975] (0 / 48 > 0) | 193 / 491 | 1664 | 133,266 | 42.6 | 0.8 |
| `watch_cpu` | +2.4% [+1.1, +3.8] | 34 / 48 | +9.5% [+8.1, +10.9] | -138,006 [-144,597, -131,520] (0 / 48 > 0) | 245 / 505 | 1702 | 143,012 | 42.6 | 1.5 |
| `expert_cal` | +16.9% [+15.8, +17.9] | 48 / 48 | +10.7% [+9.6, +11.7] | +33,048 [+30,503, +35,636] (48 / 48 > 0) | 739 / 159 | 2542 | 0 | 0.0 | 0.0 |
| `expert_prior` | +16.2% [+15.2, +17.3] | 48 / 48 | +11.7% [+10.7, +12.7] | +31,844 [+29,372, +34,329] (48 / 48 > 0) | 685 / 150 | 2497 | 0 | 0.0 | 0.0 |
| `table` | +1.4% [+0.9, +1.8] | 40 / 48 | -0.1% [-0.8, +0.7] | +2,649 [+1,708, +3,650] (40 / 48 > 0) | 126 / 79 | 2009 | 0 | 0.0 | 0.0 |
| `always_index` | +6.8% [+5.6, +7.9] | 46 / 48 | -11.3% [-12.8, -9.8] | +13,730 [+11,221, +16,227] (46 / 48 > 0) | 794 / 1074 | 1682 | 0 | 0.0 | 0.0 |
| `always_scan` | -11.4% [-12.6, -10.2] | 0 / 48 | +6.0% [+5.2, +6.7] | -21,705 [-23,600, -19,833] (0 / 48 > 0) | 124 / 888 | 1198 | 0 | 0.0 | 0.0 |
| `oracle` | +18.6% [+17.5, +19.6] | 48 / 48 | +7.0% [+5.9, +8.0] | +36,351 [+33,791, +38,943] (48 / 48 > 0) | 918 / 0 | 2880 | 0 | 0.0 | 0.0 |

Paired contrasts (positive = first arm executes fewer test ticks, fraction of the frozen stream total):

| Contrast | Difference [95%] | Streams first better / second better |
|---|---:|---:|
| `watch-watch_random` | -3.0% [-5.1, -1.0] | 14 / 30 |
| `watch-expert_cal` | -6.1% [-8.1, -4.3] | 10 / 38 |
| `watch-table` | +9.4% [+7.5, +11.3] | 42 / 6 |
| `watch-watch_nogate` | -4.7% [-6.9, -2.7] | 12 / 35 |
| `watch-watch_all` | -5.1% [-6.9, -3.4] | 6 / 38 |
| `watch-watch_shuffled` | +13.5% [+10.9, +16.1] | 42 / 2 |
| `watch-always_index` | +3.9% [+2.0, +5.8] | 37 / 11 |
| `watch-expert_prior` | -5.5% [-7.6, -3.7] | 14 / 34 |

Per family tick reduction vs frozen (watch, calibrated expert, table, always index):

| Family | watch | expert_cal | table | always_index |
|---|---:|---:|---:|---:|
| `sum_eq` | -0.4% [-0.7, -0.2] (0/22) | -1.9% [-2.5, -1.4] (0/44) | -1.3% [-1.9, -0.8] (0/33) | -6.1% [-6.9, -5.2] (0/48) |
| `exists_limit` | +34.4% [+25.8, +43.4] (35/4) | +50.0% [+43.5, +56.2] (47/0) | +7.2% [+3.5, +11.4] (14/2) | -224.8% [-299.7, -167.1] (0/48) |
| `count_range` | +0.5% [-0.1, +1.0] (24/4) | +0.6% [+0.3, +0.9] (22/8) | +0.5% [+0.2, +0.8] (24/8) | -8.8% [-10.0, -7.6] (0/48) |
| `cover2_sum` | +7.7% [+5.6, +9.9] (34/1) | +12.7% [+10.8, +14.6] (47/1) | +2.0% [+1.2, +2.9] (27/0) | +16.3% [+14.5, +18.1] (48/0) |
| `order_limit` | +24.9% [+20.4, +29.3] (39/0) | +40.2% [+38.4, +42.0] (48/0) | +3.1% [+1.9, +4.5] (26/2) | +40.2% [+38.4, +42.0] (48/0) |

Promotion gate versus what the candidate then did on held-out test jobs (candidate vs the snapshot being served, checkpoint level):

| Arm | promoted and better | promoted and worse | refused and better | refused and worse | ties |
|---|---:|---:|---:|---:|---:|
| `watch` | 67 | 2 | 342 | 49 | 20 |
| `watch_random` | 61 | 1 | 342 | 52 | 24 |
| `watch_nogate` | 0 | 0 | 0 | 0 | 0 |
| `watch_shuffled` | 13 | 25 | 172 | 268 | 2 |

Checks: `{"shuffled_rejected": 2043, "shuffled_accepted": 0, "shuffled_submitted": 2043, "shuffled_reject_reasons": {"replay_ticks": 2043}, "restart_identical": "48/48", "genuine_receipts_rejected": 0}`
