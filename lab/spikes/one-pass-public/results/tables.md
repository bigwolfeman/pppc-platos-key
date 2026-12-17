
### Unseen greedy acceptance, noise 0.0 (mean over 32 blocks; 95% block-bootstrap interval)

| arm | receipts per job | 32 | 128 | 512 | 1232 |
|---|---|---|---|---|---|
| fixed_first | 0 | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] |
| uniform_random | 0 | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] |
| context_free | 1 | 25.0 [24.9, 25.1] | 25.0 [24.9, 25.1] | 25.1 [24.9, 25.2] | 24.9 [24.8, 25.1] |
| positive_only | 1 | 25.7 [25.5, 26.0] | 26.4 [26.0, 26.8] | 27.8 [27.2, 28.5] | 30.5 [29.7, 31.2] |
| failure_aware | 1 | 26.2 [25.8, 26.6] | 27.9 [27.4, 28.4] | 32.3 [31.7, 32.9] | 37.2 [36.2, 38.2] |
| baseline_pg | 1 | 25.8 [25.6, 26.1] | 26.3 [25.9, 26.7] | 27.6 [27.0, 28.2] | 29.4 [28.6, 30.2] |
| epsilon_failure | 1 | 26.8 [26.3, 27.2] | 30.0 [29.1, 31.0] | 35.7 [34.6, 36.7] | 44.0 [42.8, 45.2] |
| supervised | 4 | 28.5 [27.5, 29.5] | 33.7 [32.5, 34.9] | 42.9 [41.0, 44.8] | 52.7 [50.8, 54.5] |
| ridge_privileged | 4 | 33.5 [32.7, 34.3] | 48.1 [47.4, 48.8] | 67.3 [66.7, 68.0] | 76.8 [76.3, 77.4] |

### Paired contrasts, noise 0.0, percentage points (block mean [95% interval]; blocks up/down of 32)

| contrast | 32 | 128 | 512 | 1232 |
|---|---|---|---|---|
| C1_fixed | +1.2 [+0.8, +1.6] 27/5 | +2.9 [+2.4, +3.4] 32/0 | +7.3 [+6.7, +7.9] 32/0 | +12.2 [+11.2, +13.2] 32/0 |
| C2_context_free | +1.2 [+0.8, +1.6] 28/4 | +2.9 [+2.4, +3.4] 32/0 | +7.2 [+6.6, +7.9] 32/0 | +12.2 [+11.2, +13.3] 32/0 |
| C3_positive_only | +0.5 [+0.1, +0.9] 20/12 | +1.4 [+0.9, +2.1] 26/6 | +4.5 [+3.6, +5.4] 32/0 | +6.7 [+5.3, +8.1] 31/1 |
| C4_baseline_pg | +0.4 [-0.1, +0.8] 19/12 | +1.6 [+1.0, +2.1] 28/4 | +4.7 [+3.8, +5.7] 31/1 | +7.8 [+6.6, +8.9] 31/1 |
| C5_epsilon | -0.6 [-1.0, -0.2] 11/21 | -2.1 [-3.1, -1.2] 6/26 | -3.4 [-4.5, -2.3] 4/28 | -6.8 [-8.1, -5.6] 0/32 |
| C6a_supervised_gap | +2.3 [+1.4, +3.2] 26/6 | +5.9 [+4.8, +6.9] 30/2 | +10.6 [+8.8, +12.4] 32/0 | +15.5 [+14.0, +17.0] 32/0 |
| C6b_ridge_gap | +7.3 [+6.5, +8.1] 32/0 | +20.2 [+19.3, +21.1] 32/0 | +35.0 [+34.3, +35.7] 32/0 | +39.6 [+38.9, +40.4] 32/0 |

C7 cumulative prequential reward minus uniform: +6.53 pp [+6.14, +6.94]

### Sensitivity of final-prefix acceptance to the frozen learning rate, noise 0.0 (reported, not selected)

| rule | x0.25 | frozen | x4 |
|---|---|---|---|
| positive_only | 29.9 | 30.5 | 27.1 |
| failure_aware | 43.0 | 37.2 | 28.6 |
| baseline_pg | 31.6 | 29.4 | 25.6 |
| epsilon_failure | 41.0 | 44.0 | 36.4 |
| supervised | 49.6 | 52.7 | 48.7 |

### Prequential reward per window and exploration cost, noise 0.0 (pp)

| arm | w0 | w1 | w2 | w3 | cumulative |
|---|---|---|---|---|---|
| positive_only | 25.1 (cost +1.0) | 25.6 (cost +0.2) | 26.2 (cost +0.6) | 27.6 (cost +0.9) | 26.9 |
| failure_aware | 25.5 (cost +0.6) | 27.0 (cost -0.1) | 29.6 (cost +0.2) | 33.4 (cost +0.3) | 31.5 |
| baseline_pg | 25.7 (cost +1.3) | 25.7 (cost -0.1) | 26.4 (cost +0.1) | 27.7 (cost +0.3) | 27.1 |
| epsilon_failure | 26.2 (cost +0.0) | 28.9 (cost +0.5) | 31.7 (cost +0.6) | 37.5 (cost +1.3) | 34.7 |
| supervised | 24.5 (cost +1.5) | 27.9 (cost +1.8) | 33.5 (cost +4.2) | 39.6 (cost +6.3) | 36.4 |

### Unseen greedy acceptance, noise 0.1 (mean over 32 blocks; 95% block-bootstrap interval)

| arm | receipts per job | 32 | 128 | 512 | 1232 |
|---|---|---|---|---|---|
| fixed_first | 0 | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] |
| uniform_random | 0 | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] |
| context_free | 1 | 25.1 [25.0, 25.2] | 25.0 [24.9, 25.1] | 25.0 [24.9, 25.1] | 24.9 [24.8, 25.0] |
| positive_only | 1 | 25.4 [25.2, 25.7] | 25.9 [25.7, 26.2] | 26.9 [26.4, 27.3] | 28.1 [27.6, 28.7] |
| failure_aware | 1 | 26.0 [25.6, 26.4] | 27.1 [26.6, 27.6] | 30.7 [30.1, 31.3] | 34.2 [33.3, 35.1] |
| baseline_pg | 1 | 25.6 [25.2, 26.0] | 25.7 [25.4, 26.0] | 26.6 [26.1, 27.2] | 27.7 [27.1, 28.3] |
| epsilon_failure | 1 | 26.6 [26.1, 27.1] | 28.6 [27.9, 29.2] | 34.0 [33.0, 34.9] | 39.7 [38.6, 40.8] |
| supervised | 4 | 28.5 [27.5, 29.5] | 33.7 [32.5, 34.9] | 42.9 [41.0, 44.8] | 52.7 [50.8, 54.5] |
| ridge_privileged | 4 | 33.5 [32.7, 34.3] | 48.1 [47.4, 48.8] | 67.3 [66.7, 68.0] | 76.8 [76.3, 77.4] |

### Paired contrasts, noise 0.1, percentage points (block mean [95% interval]; blocks up/down of 32)

| contrast | 32 | 128 | 512 | 1232 |
|---|---|---|---|---|
| C1_fixed | +1.0 [+0.6, +1.4] 23/9 | +2.1 [+1.6, +2.6] 30/2 | +5.7 [+5.1, +6.3] 32/0 | +9.2 [+8.3, +10.1] 32/0 |
| C2_context_free | +0.9 [+0.5, +1.2] 22/10 | +2.1 [+1.7, +2.6] 30/2 | +5.7 [+5.1, +6.3] 32/0 | +9.3 [+8.4, +10.1] 32/0 |
| C3_positive_only | +0.5 [+0.1, +1.0] 20/12 | +1.2 [+0.7, +1.6] 25/7 | +3.8 [+3.2, +4.5] 32/0 | +6.1 [+5.2, +7.1] 32/0 |
| C4_baseline_pg | +0.4 [-0.1, +0.9] 19/13 | +1.4 [+0.8, +2.0] 25/7 | +4.1 [+3.4, +4.8] 31/0 | +6.5 [+5.5, +7.5] 32/0 |
| C5_epsilon | -0.6 [-1.2, -0.1] 12/20 | -1.4 [-2.1, -0.7] 7/25 | -3.3 [-4.2, -2.4] 2/30 | -5.4 [-6.6, -4.3] 2/30 |
| C6a_supervised_gap | +2.5 [+1.6, +3.5] 26/6 | +6.6 [+5.4, +7.8] 30/2 | +12.2 [+10.5, +13.9] 32/0 | +18.5 [+16.8, +20.1] 32/0 |
| C6b_ridge_gap | +7.5 [+6.9, +8.1] 32/0 | +21.0 [+20.1, +21.9] 32/0 | +36.6 [+36.0, +37.4] 32/0 | +42.6 [+41.7, +43.5] 32/0 |

C7 cumulative prequential reward minus uniform: +5.13 pp [+4.82, +5.44]

### Sensitivity of final-prefix acceptance to the frozen learning rate, noise 0.1 (reported, not selected)

| rule | x0.25 | frozen | x4 |
|---|---|---|---|
| positive_only | 28.5 | 28.1 | 26.2 |
| failure_aware | 38.6 | 34.2 | 27.9 |
| baseline_pg | 29.8 | 27.7 | 25.5 |
| epsilon_failure | 37.3 | 39.7 | 33.7 |
| supervised | 49.6 | 52.7 | 48.7 |

### Prequential reward per window and exploration cost, noise 0.1 (pp)

| arm | w0 | w1 | w2 | w3 | cumulative |
|---|---|---|---|---|---|
| positive_only | 24.6 (cost +0.5) | 25.0 (cost -0.4) | 25.9 (cost +0.4) | 26.9 (cost +0.6) | 26.3 |
| failure_aware | 25.1 (cost +0.3) | 26.1 (cost +0.2) | 28.7 (cost +0.0) | 31.7 (cost +0.1) | 30.1 |
| baseline_pg | 25.4 (cost -0.2) | 26.2 (cost -0.7) | 25.9 (cost -0.0) | 26.6 (cost +0.1) | 26.3 |
| epsilon_failure | 24.7 (cost -0.1) | 27.2 (cost +0.5) | 30.5 (cost +0.4) | 34.6 (cost +1.0) | 32.5 |
| supervised | 24.5 (cost +1.5) | 27.9 (cost +1.8) | 33.5 (cost +4.2) | 39.6 (cost +6.3) | 36.4 |

### Test rows improved/regressed versus `fixed_first` at 1232 jobs, noise 0 (pairs of workspace x row; 394,240 each)

| arm | improved | regressed | intents below 0.25 (of 77) | largest action share |
|---|---|---|---|---|
| context_free | 79080 | 79320 | 41 | 1.00 |
| positive_only | 90390 | 68900 | 6 | 0.73 |
| failure_aware | 112286 | 64266 | 0 | 0.59 |
| baseline_pg | 89454 | 72040 | 10 | 0.77 |
| epsilon_failure | 129488 | 54524 | 1 | 0.52 |
| supervised | 155733 | 46649 | 0 | 0.44 |
| ridge_privileged | 227127 | 22851 | 0 | 0.26 |
