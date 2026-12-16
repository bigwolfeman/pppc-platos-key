# Context-dependent correction vs one constant

[Question](../../successes/2026-12-16-single-pass-plan-patch.md) · [design](../../../query_patch/PROTOCOL.md) · [results](result.json) · [fits](diagnostics.json) · [shared rows, grade seals, and cost](../2026-12-16-sqlite-conditional-reader/summary.md). Preregistered at `5e5ce79` before main capture; measured at `73edc7a`. No new GPU cost. Each of 32 readers fits only 24 matched tasks, single label assignment, one native pass per decision. All 224 convex fits decreased loss, largest gradient norm below 1e−8. `standalone` and `alone_translated` subtract the native margin before writing the classifier score; `calibrated` uses native margin as the only feature. Inverted raw patch is a negative control. `exact` fits parsed coordinates, not the analytic proxy.

Recorded native logits plus the dot product of the rounded state displacement with the real head difference yield the registered choice. Recreating the original absolute margin using the two frozen vocabulary rows gave ≤0.122 logit max error; the table records when an absolute-dot replay of the edited state would differ. Thus offline numerical replay is not asserted to be bit-identical to a real in-model deployment. Compare `lab.query_patch.patch.summary` using the two kinds of sealed predictions and the shared observed costs. Direct label margin intervention is not evidence for unconstrained generation. Single-candidate results use canonical and reworded tasks identical to the companion study. Row counts denote individual optimal gains and regressions; intervals resample whole streams.

## Reworded descriptions

| Arm | Both /315 | Optimal /1,536 | Mean excess | Index | Direct disagreements | Total ticks |
|---|---:|---:|---:|---:|---:|---:|
| `exact` | 206 | 1306 | 1.46% | 1026 | 3 | 766,014 |
| `calibrated` | 4 | 870 | 7.92% | 1531 | 0 | 805,321 |
| `bias` | 5 | 863 | 9.30% | 1472 | 9 | 811,391 |
| `invert` | 0 | 814 | 15.75% | 881 | 1 | 844,372 |
| `translated` | 14 | 744 | 21.84% | 445 | 1 | 871,326 |
| `alone_translated` | 12 | 734 | 22.11% | 392 | 6 | 872,964 |
| `standalone` | 23 | 751 | 22.37% | 453 | 10 | 873,683 |
| `raw` | 15 | 739 | 22.66% | 465 | 8 | 875,932 |
| `native` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |

| Contrast | Excess cost saved [95%], pp | Improved / worsened | Streams up / down |
|---|---:|---:|---:|
| `exact-bias` | +7.84 [+6.29, +9.96] | 481 / 38 | 32 / 0 |
| `raw-alone_translated` | -0.55 [-4.99, +3.56] | 272 / 267 | 11 / 6 |
| `raw-bias` | -13.36 [-17.51, -9.23] | 442 / 566 | 4 / 23 |
| `raw-calibrated` | -14.74 [-19.16, -10.30] | 466 / 597 | 4 / 22 |
| `raw-exact` | -21.20 [-25.27, -17.16] | 159 / 726 | 0 / 32 |
| `raw-invert` | -6.91 [-13.84, +0.23] | 633 / 708 | 13 / 19 |
| `raw-native` | +6.13 [+3.10, +9.60] | 264 / 199 | 12 / 0 |
| `raw-standalone` | -0.29 [-1.13, +0.59] | 30 / 42 | 4 / 5 |
| `raw-translated` | -0.82 [-5.55, +3.51] | 293 / 298 | 11 / 6 |
| `standalone-bias` | -13.06 [-17.33, -8.78] | 454 / 566 | 4 / 22 |
| `translated-bias` | -12.53 [-16.44, -8.67] | 452 / 571 | 3 / 22 |

## Standard descriptions

| Arm | Both /315 | Optimal /1,536 | Mean excess | Index | Direct disagreements | Total ticks |
|---|---:|---:|---:|---:|---:|---:|
| `exact` | 232 | 1344 | 1.05% | 919 | 12 | 763,203 |
| `translated` | 208 | 1304 | 1.37% | 938 | 11 | 765,806 |
| `alone_translated` | 202 | 1299 | 1.42% | 949 | 13 | 766,283 |
| `raw` | 126 | 1165 | 4.20% | 1008 | 14 | 782,748 |
| `standalone` | 113 | 1139 | 4.45% | 1046 | 13 | 785,567 |
| `calibrated` | 126 | 1094 | 5.63% | 1021 | 13 | 788,453 |
| `bias` | 51 | 930 | 8.92% | 1237 | 37 | 808,074 |
| `native` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |
| `invert` | 0 | 669 | 28.92% | 5 | 1 | 903,838 |

| Contrast | Excess cost saved [95%], pp | Improved / worsened | Streams up / down |
|---|---:|---:|---:|
| `exact-bias` | +7.87 [+5.58, +10.93] | 482 / 68 | 31 / 1 |
| `raw-alone_translated` | -2.78 [-3.80, -1.87] | 89 / 223 | 3 / 29 |
| `raw-bias` | +4.73 [+2.39, +7.67] | 337 / 102 | 25 / 7 |
| `raw-calibrated` | +1.44 [+0.27, +2.64] | 244 / 173 | 19 / 13 |
| `raw-exact` | -3.14 [-4.15, -2.24] | 71 / 250 | 2 / 30 |
| `raw-invert` | +24.73 [+21.99, +27.40] | 753 / 257 | 32 / 0 |
| `raw-native` | +24.59 [+21.83, +27.28] | 748 / 257 | 32 / 0 |
| `raw-standalone` | +0.26 [-0.09, +0.56] | 40 / 14 | 20 / 6 |
| `raw-translated` | -2.82 [-3.83, -1.93] | 88 / 227 | 2 / 30 |
| `standalone-bias` | +4.47 [+2.16, +7.45] | 317 / 108 | 24 / 8 |
| `translated-bias` | +7.55 [+5.28, +10.58] | 454 / 80 | 31 / 1 |
