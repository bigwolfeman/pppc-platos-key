# Paired results over 32 independent streams

Gates: `{"reference_frozen_optimal": [8308, 8320], "keys_unique": true, "ticks_cpu_winner_agree": {"count_range": [5485, 8320], "sum_eq": [4767, 8320], "exists_limit": [7813, 8320], "cover2_sum": [1780, 8320], "order_limit": [6263, 8320]}}`

Frozen heuristic mean test ticks per stream: 3,883,722.

| Arm | Tick reduction vs frozen [95% CI] | Streams better | CPU reduction [95% CI] | Net ticks after verification [95%] | Jobs better / worse than frozen | Optimal jobs (ticks) | Mean verification ticks | Verified jobs | Promotions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `watch` | +10.7% [+8.8, +12.4] | 28 / 32 | +4.9% [+3.9, +5.9] | +279,215 [+209,956, +343,663] (28 / 32 > 0) | 7048 / 1623 | 31763 | 135,988 | 41.1 | 1.3 |
| `watch_random` | +15.0% [+13.3, +16.3] | 30 / 32 | +4.9% [+4.1, +5.8] | +436,502 [+374,293, +484,747] (30 / 32 > 0) | 10267 / 2764 | 33841 | 145,485 | 41.1 | 1.5 |
| `watch_all` | +16.3% [+14.6, +17.5] | 30 / 32 | +5.1% [+4.4, +5.7] | +271,916 [+208,129, +317,576] (30 / 32 > 0) | 10962 / 2087 | 35213 | 361,492 | 100.0 | 1.0 |
| `watch_nogate` | +15.3% [+14.3, +16.1] | 32 / 32 | +7.1% [+6.2, +7.9] | +448,599 [+410,488, +480,251] (32 / 32 > 0) | 9864 / 1878 | 34324 | 143,857 | 41.1 | 0.0 |
| `watch_shuffled` | -2.0% [-3.6, -0.6] | 6 / 32 | -1.3% [-2.7, -0.0] | -206,628 [-267,231, -150,307] (1 / 32 > 0) | 2617 / 6489 | 22466 | 126,790 | 41.1 | 0.8 |
| `watch_cpu` | +1.3% [+0.3, +2.3] | 20 / 32 | +8.9% [+7.5, +10.1] | -82,664 [-123,022, -45,506] (9 / 32 > 0) | 2968 / 6978 | 22328 | 134,000 | 41.1 | 1.7 |
| `expert_cal` | +16.1% [+15.2, +16.7] | 32 / 32 | +10.7% [+10.3, +11.2] | +625,506 [+589,547, +648,863] (32 / 32 > 0) | 9563 / 2191 | 33710 | 0 | 0.0 | 0.0 |
| `expert_prior` | +16.1% [+15.9, +16.4] | 32 / 32 | +11.4% [+11.0, +11.7] | +626,441 [+615,916, +636,151] (32 / 32 > 0) | 9100 / 1869 | 33569 | 0 | 0.0 | 0.0 |
| `table` | +1.9% [+1.6, +2.3] | 31 / 32 | +0.1% [-0.4, +0.5] | +74,423 [+61,050, +87,346] (31 / 32 > 0) | 1811 / 794 | 27355 | 0 | 0.0 | 0.0 |
| `always_index` | +6.8% [+6.5, +7.1] | 32 / 32 | -10.9% [-11.4, -10.4] | +263,480 [+252,064, +274,501] (32 / 32 > 0) | 10604 / 14553 | 22389 | 0 | 0.0 | 0.0 |
| `always_scan` | -11.6% [-11.9, -11.2] | 0 / 32 | +5.1% [+4.8, +5.3] | -450,214 [-462,605, -436,543] (0 / 32 > 0) | 1458 / 11776 | 16020 | 0 | 0.0 | 0.0 |
| `oracle` | +18.1% [+17.8, +18.3] | 32 / 32 | +7.0% [+6.6, +7.3] | +701,308 [+690,398, +711,482] (32 / 32 > 0) | 12062 / 0 | 38400 | 0 | 0.0 | 0.0 |

Paired contrasts (positive = first arm executes fewer test ticks, fraction of the frozen stream total):

| Contrast | Difference [95%] | Streams first better / second better |
|---|---:|---:|
| `watch-watch_random` | -4.3% [-6.1, -2.6] | 7 / 23 |
| `watch-expert_cal` | -5.4% [-7.3, -3.7] | 2 / 30 |
| `watch-table` | +8.8% [+6.9, +10.5] | 28 / 4 |
| `watch-watch_nogate` | -4.6% [-6.5, -2.6] | 4 / 28 |
| `watch-watch_all` | -5.6% [-7.3, -4.1] | 0 / 30 |
| `watch-watch_shuffled` | +12.7% [+10.5, +14.8] | 28 / 1 |
| `watch-always_index` | +3.9% [+2.1, +5.6] | 26 / 6 |
| `watch-expert_prior` | -5.4% [-7.3, -3.7] | 4 / 28 |

Per family tick reduction vs frozen (watch, calibrated expert, table, always index):

| Family | watch | expert_cal | table | always_index |
|---|---:|---:|---:|---:|
| `sum_eq` | -1.0% [-1.7, -0.5] (0/28) | -2.5% [-3.8, -1.7] (0/32) | -0.7% [-1.1, -0.4] (0/29) | -6.5% [-6.7, -6.2] (0/32) |
| `exists_limit` | +33.1% [+27.7, +38.1] (28/0) | +44.7% [+42.8, +46.7] (32/0) | +5.2% [+3.6, +7.2] (27/1) | -147.5% [-156.7, -138.7] (0/32) |
| `count_range` | +0.7% [+0.5, +0.9] (27/1) | +0.3% [-0.2, +0.5] (31/1) | +0.5% [+0.3, +0.6] (25/5) | -8.4% [-8.7, -8.1] (0/32) |
| `cover2_sum` | +8.2% [+6.8, +9.7] (28/0) | +12.6% [+10.8, +13.8] (31/1) | +2.1% [+1.6, +2.6] (31/0) | +16.6% [+16.2, +17.0] (32/0) |
| `order_limit` | +25.8% [+21.1, +30.2] (28/0) | +40.7% [+40.3, +41.0] (32/0) | +4.7% [+3.7, +5.7] (31/1) | +40.8% [+40.4, +41.1] (32/0) |

Promotion gate versus what the candidate then did on held-out test jobs (candidate vs the snapshot being served, checkpoint level):

| Arm | promoted and better | promoted and worse | refused and better | refused and worse | ties |
|---|---:|---:|---:|---:|---:|
| `watch` | 42 | 0 | 244 | 34 | 0 |
| `watch_random` | 48 | 1 | 231 | 40 | 0 |
| `watch_nogate` | 0 | 0 | 0 | 0 | 0 |
| `watch_shuffled` | 8 | 16 | 88 | 208 | 0 |

Checks: `{"shuffled_rejected": 1314, "shuffled_accepted": 0, "shuffled_submitted": 1314, "shuffled_reject_reasons": {"replay_ticks": 1314}, "restart_identical": "32/32", "genuine_receipts_rejected": 0}`
