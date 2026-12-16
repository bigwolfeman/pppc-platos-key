# Paired results over 3 independent streams

Gates: `{"reference_frozen_optimal": [45, 45], "keys_unique": true, "ticks_cpu_winner_agree": {"cover2_sum": [11, 45], "count_range": [29, 45], "order_limit": [32, 45], "exists_limit": [43, 45], "sum_eq": [27, 45]}}`

Frozen heuristic mean test ticks per stream: 41,919.

| Arm | Tick reduction vs frozen [95% CI] | Streams better | CPU reduction [95% CI] | Net ticks after verification [95%] | Jobs better / worse than frozen | Optimal jobs (ticks) | Mean verification ticks | Verified jobs | Promotions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `watch` | +8.5% [+0.0, +14.6] | 2 / 3 | +5.9% [+0.0, +10.5] | -69,803 [-87,961, -53,849] (0 / 3 > 0) | 7 / 2 | 37 | 73,336 | 24.0 | 0.7 |
| `watch_random` | +13.5% [+0.0, +21.8] | 2 / 3 | +2.2% [+0.0, +4.3] | -72,511 [-78,549, -60,619] (0 / 3 > 0) | 9 / 2 | 39 | 78,169 | 24.0 | 0.7 |
| `watch_all` | +13.7% [+0.0, +21.8] | 2 / 3 | +3.0% [+0.0, +4.6] | -206,223 [-229,790, -191,114] (0 / 3 > 0) | 9 / 1 | 40 | 211,971 | 60.0 | 0.7 |
| `watch_nogate` | +11.4% [+7.5, +15.9] | 3 / 3 | +6.0% [-3.4, +16.5] | -77,193 [-84,404, -68,594] (0 / 3 > 0) | 5 / 5 | 32 | 82,003 | 24.0 | 0.0 |
| `watch_shuffled` | -4.9% [-14.0, +0.0] | 0 / 3 | -1.6% [-5.8, +1.2] | -74,784 [-87,961, -59,860] (0 / 3 > 0) | 2 / 9 | 25 | 72,570 | 24.0 | 0.7 |
| `watch_cpu` | +0.5% [+0.0, +1.4] | 1 / 3 | +4.3% [+0.0, +12.9] | -72,216 [-87,961, -59,528] (0 / 3 > 0) | 1 / 3 | 30 | 72,423 | 24.0 | 0.3 |
| `expert_cal` | +18.1% [+16.1, +21.5] | 3 / 3 | +9.8% [+5.7, +12.9] | +7,547 [+7,027, +8,356] (3 / 3 > 0) | 9 / 4 | 37 | 0 | 0.0 | 0.0 |
| `expert_prior` | +18.1% [+16.1, +21.5] | 3 / 3 | +9.8% [+5.7, +12.9] | +7,547 [+7,027, +8,356] (3 / 3 > 0) | 9 / 4 | 37 | 0 | 0.0 | 0.0 |
| `table` | +0.0% [+0.0, +0.0] | 0 / 3 | +0.0% [+0.0, +0.0] | +0 [+0, +0] (0 / 3 > 0) | 0 / 0 | 32 | 0 | 0.0 | 0.0 |
| `always_index` | +3.6% [+0.2, +7.0] | 3 / 3 | -17.0% [-30.1, -9.8] | +1,555 [+97, +2,913] (3 / 3 > 0) | 13 / 20 | 25 | 0 | 0.0 | 0.0 |
| `always_scan` | -9.2% [-13.7, -6.3] | 0 / 3 | +4.6% [+2.6, +7.8] | -3,918 [-6,187, -2,615] (0 / 3 > 0) | 0 / 12 | 20 | 0 | 0.0 | 0.0 |
| `oracle` | +19.8% [+17.8, +22.2] | 3 / 3 | +7.0% [+2.6, +13.8] | +8,283 [+7,414, +8,773] (3 / 3 > 0) | 13 / 0 | 45 | 0 | 0.0 | 0.0 |

Paired contrasts (positive = first arm executes fewer test ticks, fraction of the frozen stream total):

| Contrast | Difference [95%] | Streams first better / second better |
|---|---:|---:|
| `watch-watch_random` | -5.0% [-7.9, +0.0] | 0 / 2 |
| `watch-expert_cal` | -9.6% [-16.8, -5.2] | 0 / 3 |
| `watch-table` | +8.5% [+0.0, +14.6] | 2 / 0 |
| `watch-watch_nogate` | -2.9% [-15.9, +7.1] | 2 / 1 |
| `watch-watch_all` | -5.2% [-8.5, +0.0] | 0 / 2 |
| `watch-watch_shuffled` | +13.4% [+0.0, +24.9] | 2 / 0 |
| `watch-always_index` | +4.9% [-7.0, +14.3] | 2 / 1 |
| `watch-expert_prior` | -9.6% [-16.8, -5.2] | 0 / 3 |

Per family tick reduction vs frozen (watch, calibrated expert, table, always index):

| Family | watch | expert_cal | table | always_index |
|---|---:|---:|---:|---:|
| `sum_eq` | -3.9% [-11.6, +0.0] (0/2) | -3.9% [-11.6, +0.0] (0/2) | +0.0% [+0.0, +0.0] (0/0) | -8.8% [-13.6, -2.1] (0/3) |
| `exists_limit` | +0.0% [+0.0, +0.0] (0/0) | +0.0% [+0.0, +0.0] (0/0) | +0.0% [+0.0, +0.0] (0/0) | -22289.4% [-35482.4, -103.1] (0/3) |
| `count_range` | +0.6% [+0.0, +1.9] (1/0) | +0.0% [+0.0, +0.0] (0/0) | +0.0% [+0.0, +0.0] (0/0) | -7.5% [-11.5, -5.1] (0/3) |
| `cover2_sum` | +4.6% [+0.0, +13.7] (1/0) | +21.4% [-2.0, +45.2] (2/1) | +0.0% [+0.0, +0.0] (0/0) | +22.5% [+0.0, +45.2] (3/0) |
| `order_limit` | +27.7% [+0.0, +52.2] (2/0) | +43.4% [+30.8, +52.2] (3/0) | +0.0% [+0.0, +0.0] (0/0) | +43.4% [+30.8, +52.2] (3/0) |

Promotion gate versus what the candidate then did on held-out test jobs (candidate vs the snapshot being served, checkpoint level):

| Arm | promoted and better | promoted and worse | refused and better | refused and worse | ties |
|---|---:|---:|---:|---:|---:|
| `watch` | 2 | 0 | 7 | 8 | 1 |
| `watch_random` | 2 | 0 | 8 | 8 | 0 |
| `watch_nogate` | 0 | 0 | 0 | 0 | 0 |
| `watch_shuffled` | 0 | 2 | 6 | 9 | 1 |

Checks: `{"shuffled_rejected": 72, "shuffled_accepted": 0, "shuffled_submitted": 72, "shuffled_reject_reasons": {"replay_ticks": 72}, "restart_identical": "3/3", "genuine_receipts_rejected": 0}`
