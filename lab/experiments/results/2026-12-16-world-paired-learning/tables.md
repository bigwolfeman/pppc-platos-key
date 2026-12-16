Streams (independent units): 32. Primary practice size: 24 slots.

## Stratum: all

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 657 / 2435 | 5136 / 8054 | 651 / 5619 | 227 / 8021 | 18730 / 24447 | 0.0665 |
| independent_centered_P24 | 707 / 2435 | 5213 / 8054 | 656 / 5619 | 267 / 8021 | 18952 / 24447 | 0.0631 |
| matched_ordinary_P24 | 711 / 2435 | 5169 / 8054 | 692 / 5619 | 253 / 8021 | 18802 / 24447 | 0.0654 |
| independent_ordinary_P24 | 748 / 2435 | 5255 / 8054 | 667 / 5619 | 321 / 8021 | 19039 / 24447 | 0.0618 |
| matched_action_only_P24 | 0 / 2435 | 4865 / 8054 | 0 / 5619 | 0 / 8021 | 17838 / 24447 | 0.0787 |
| script_best_P24 | 1141 / 2435 | 5451 / 8054 | 790 / 5619 | 10 / 8021 | 19670 / 24447 | 0.0632 |
| expert0 | 1566 / 2435 | 5804 / 8054 | 1034 / 5619 | 6 / 8021 | 20603 / 24447 | 0.0501 |
| expert1 | 1563 / 2435 | 5657 / 8054 | 1134 / 5619 | 16 / 8021 | 20413 / 24447 | 0.0539 |
| expert2 | 1508 / 2435 | 5752 / 8054 | 1010 / 5619 | 10 / 8021 | 20456 / 24447 | 0.0541 |
| expert3 | 1553 / 2435 | 5817 / 8054 | 980 / 5619 | 12 / 8021 | 20633 / 24447 | 0.0501 |
| prior1 | 0 / 2435 | 4642 / 8054 | 0 / 5619 | 0 / 8021 | 17153 / 24447 | 0.1005 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| centered_vs_ordinary_independent (independent_centered_P24 minus independent_ordinary_P24) | -0.0168 | [-0.0281, -0.0044] | 0.2903 | 0.3072 |
| centered_vs_ordinary_matched (matched_centered_P24 minus matched_ordinary_P24) | -0.0222 | [-0.0338, -0.0111] | 0.2698 | 0.2920 |
| main (matched_centered_P24 minus independent_centered_P24) | -0.0205 | [-0.0792, +0.0391] | 0.2698 | 0.2903 |
| matched_centered_vs_action_only (matched_centered_P24 minus matched_action_only_P24) | +0.2698 | [+0.2292, +0.3129] | 0.2698 | 0.0000 |
| matched_centered_vs_best_script (matched_centered_P24 minus script_best_P24) | -0.1988 | [-0.2910, -0.0986] | 0.2698 | 0.4686 |
| matched_centered_vs_expert_balanced (matched_centered_P24 minus expert0) | -0.3733 | [-0.4185, -0.3274] | 0.2698 | 0.6431 |
| ordinary_fit_matched_vs_independent (matched_ordinary_P24 minus independent_ordinary_P24) | -0.0152 | [-0.0828, +0.0529] | 0.2920 | 0.3072 |

| practice slots | matched minus independent centered | 95% interval | matched | independent |
|---|---|---|---|---|
| 12 | +0.0136 | [-0.0385, +0.0686] | 0.2682 | 0.2546 |
| 24 | -0.0205 | [-0.0792, +0.0391] | 0.2698 | 0.2903 |
| 48 | -0.0246 | [-0.0692, +0.0177] | 0.3088 | 0.3335 |
| 6 | -0.0300 | [-0.1034, +0.0387] | 0.2209 | 0.2509 |

## Stratum: large

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 94 / 273 | 1156 / 1526 | 117 / 1253 | 31 / 1489 | 3885 / 4584 | 0.0288 |
| independent_centered_P24 | 86 / 273 | 1137 / 1526 | 137 / 1253 | 20 / 1489 | 3871 / 4584 | 0.0295 |
| matched_ordinary_P24 | 98 / 273 | 1151 / 1526 | 129 / 1253 | 28 / 1489 | 3892 / 4584 | 0.0287 |
| independent_ordinary_P24 | 86 / 273 | 1139 / 1526 | 139 / 1253 | 29 / 1489 | 3876 / 4584 | 0.0292 |
| matched_action_only_P24 | 0 / 273 | 1134 / 1526 | 0 / 1253 | 0 / 1489 | 3817 / 4584 | 0.0322 |
| script_best_P24 | 89 / 273 | 1056 / 1526 | 177 / 1253 | 9 / 1489 | 3712 / 4584 | 0.0435 |
| expert0 | 113 / 273 | 1065 / 1526 | 231 / 1253 | 6 / 1489 | 3805 / 4584 | 0.0373 |
| expert1 | 138 / 273 | 1054 / 1526 | 264 / 1253 | 13 / 1489 | 3787 / 4584 | 0.0401 |
| expert2 | 116 / 273 | 1079 / 1526 | 226 / 1253 | 7 / 1489 | 3825 / 4584 | 0.0356 |
| expert3 | 106 / 273 | 1050 / 1526 | 230 / 1253 | 10 / 1489 | 3772 / 4584 | 0.0400 |
| prior1 | 0 / 273 | 1060 / 1526 | 0 / 1253 | 0 / 1489 | 3546 / 4584 | 0.0548 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| centered_vs_ordinary_independent (independent_centered_P24 minus independent_ordinary_P24) | +0.0000 | [-0.0173, +0.0189] | 0.3150 | 0.3150 |
| centered_vs_ordinary_matched (matched_centered_P24 minus matched_ordinary_P24) | -0.0147 | [-0.0418, +0.0083] | 0.3443 | 0.3590 |
| main (matched_centered_P24 minus independent_centered_P24) | +0.0293 | [-0.0402, +0.0980] | 0.3443 | 0.3150 |
| matched_centered_vs_action_only (matched_centered_P24 minus matched_action_only_P24) | +0.3443 | [+0.2698, +0.4235] | 0.3443 | 0.0000 |
| matched_centered_vs_best_script (matched_centered_P24 minus script_best_P24) | +0.0183 | [-0.0682, +0.1031] | 0.3443 | 0.3260 |
| matched_centered_vs_expert_balanced (matched_centered_P24 minus expert0) | -0.0696 | [-0.1522, +0.0163] | 0.3443 | 0.4139 |
| ordinary_fit_matched_vs_independent (matched_ordinary_P24 minus independent_ordinary_P24) | +0.0440 | [-0.0244, +0.1094] | 0.3590 | 0.3150 |

| practice slots | matched minus independent centered | 95% interval | matched | independent |
|---|---|---|---|---|
| 12 | +0.0183 | [-0.0421, +0.0827] | 0.2747 | 0.2564 |
| 24 | +0.0293 | [-0.0402, +0.0980] | 0.3443 | 0.3150 |
| 48 | +0.0330 | [-0.0156, +0.0890] | 0.3956 | 0.3626 |
| 6 | -0.0147 | [-0.0818, +0.0573] | 0.1722 | 0.1868 |

## Stratum: official

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 301 / 1223 | 566 / 1864 | 153 / 641 | 102 / 1877 | 3080 / 5790 | 0.1300 |
| independent_centered_P24 | 340 / 1223 | 615 / 1864 | 145 / 641 | 134 / 1877 | 3219 / 5790 | 0.1202 |
| matched_ordinary_P24 | 337 / 1223 | 598 / 1864 | 165 / 641 | 114 / 1877 | 3162 / 5790 | 0.1233 |
| independent_ordinary_P24 | 378 / 1223 | 651 / 1864 | 150 / 641 | 156 / 1877 | 3313 / 5790 | 0.1132 |
| matched_action_only_P24 | 0 / 1223 | 319 / 1864 | 0 / 641 | 0 / 1877 | 2358 / 5790 | 0.1750 |
| script_best_P24 | 699 / 1223 | 1114 / 1864 | 140 / 641 | 0 / 1877 | 4535 / 5790 | 0.0495 |
| expert0 | 974 / 1223 | 1380 / 1864 | 177 / 641 | 0 / 1877 | 5075 / 5790 | 0.0180 |
| expert1 | 899 / 1223 | 1289 / 1864 | 191 / 641 | 0 / 1877 | 4982 / 5790 | 0.0225 |
| expert2 | 918 / 1223 | 1330 / 1864 | 160 / 641 | 0 / 1877 | 4955 / 5790 | 0.0259 |
| expert3 | 976 / 1223 | 1404 / 1864 | 153 / 641 | 0 / 1877 | 5148 / 5790 | 0.0166 |
| prior1 | 0 / 1223 | 451 / 1864 | 0 / 641 | 0 / 1877 | 3000 / 5790 | 0.1421 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| centered_vs_ordinary_independent (independent_centered_P24 minus independent_ordinary_P24) | -0.0311 | [-0.0504, -0.0114] | 0.2780 | 0.3091 |
| centered_vs_ordinary_matched (matched_centered_P24 minus matched_ordinary_P24) | -0.0294 | [-0.0489, -0.0127] | 0.2461 | 0.2756 |
| main (matched_centered_P24 minus independent_centered_P24) | -0.0319 | [-0.1174, +0.0567] | 0.2461 | 0.2780 |
| matched_centered_vs_action_only (matched_centered_P24 minus matched_action_only_P24) | +0.2461 | [+0.1959, +0.3027] | 0.2461 | 0.0000 |
| matched_centered_vs_best_script (matched_centered_P24 minus script_best_P24) | -0.3254 | [-0.4378, -0.2005] | 0.2461 | 0.5715 |
| matched_centered_vs_expert_balanced (matched_centered_P24 minus expert0) | -0.5503 | [-0.6037, -0.4921] | 0.2461 | 0.7964 |
| ordinary_fit_matched_vs_independent (matched_ordinary_P24 minus independent_ordinary_P24) | -0.0335 | [-0.1333, +0.0692] | 0.2756 | 0.3091 |

| practice slots | matched minus independent centered | 95% interval | matched | independent |
|---|---|---|---|---|
| 12 | +0.0123 | [-0.0623, +0.0891] | 0.2911 | 0.2788 |
| 24 | -0.0319 | [-0.1174, +0.0567] | 0.2461 | 0.2780 |
| 48 | -0.0703 | [-0.1471, -0.0008] | 0.2706 | 0.3410 |
| 6 | -0.0728 | [-0.1822, +0.0242] | 0.2486 | 0.3213 |

## Stratum: synthetic

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 262 / 939 | 3414 / 4664 | 381 / 3725 | 94 / 4655 | 11765 / 14073 | 0.0513 |
| independent_centered_P24 | 281 / 939 | 3461 / 4664 | 374 / 3725 | 113 / 4655 | 11862 / 14073 | 0.0493 |
| matched_ordinary_P24 | 276 / 939 | 3420 / 4664 | 398 / 3725 | 111 / 4655 | 11748 / 14073 | 0.0523 |
| independent_ordinary_P24 | 284 / 939 | 3465 / 4664 | 378 / 3725 | 136 / 4655 | 11850 / 14073 | 0.0502 |
| matched_action_only_P24 | 0 / 939 | 3412 / 4664 | 0 / 3725 | 0 / 4655 | 11663 / 14073 | 0.0521 |
| script_best_P24 | 353 / 939 | 3281 / 4664 | 473 / 3725 | 1 / 4655 | 11423 / 14073 | 0.0755 |
| expert0 | 479 / 939 | 3359 / 4664 | 626 / 3725 | 0 / 4655 | 11723 / 14073 | 0.0681 |
| expert1 | 526 / 939 | 3314 / 4664 | 679 / 3725 | 3 / 4655 | 11644 / 14073 | 0.0719 |
| expert2 | 474 / 939 | 3343 / 4664 | 624 / 3725 | 3 / 4655 | 11676 / 14073 | 0.0722 |
| expert3 | 471 / 939 | 3363 / 4664 | 597 / 3725 | 2 / 4655 | 11713 / 14073 | 0.0679 |
| prior1 | 0 / 939 | 3131 / 4664 | 0 / 3725 | 0 / 4655 | 10607 / 14073 | 0.0974 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| centered_vs_ordinary_independent (independent_centered_P24 minus independent_ordinary_P24) | -0.0032 | [-0.0180, +0.0103] | 0.2993 | 0.3024 |
| centered_vs_ordinary_matched (matched_centered_P24 minus matched_ordinary_P24) | -0.0149 | [-0.0286, -0.0032] | 0.2790 | 0.2939 |
| main (matched_centered_P24 minus independent_centered_P24) | -0.0202 | [-0.0668, +0.0282] | 0.2790 | 0.2993 |
| matched_centered_vs_action_only (matched_centered_P24 minus matched_action_only_P24) | +0.2790 | [+0.2363, +0.3246] | 0.2790 | 0.0000 |
| matched_centered_vs_best_script (matched_centered_P24 minus script_best_P24) | -0.0969 | [-0.1799, -0.0098] | 0.2790 | 0.3759 |
| matched_centered_vs_expert_balanced (matched_centered_P24 minus expert0) | -0.2311 | [-0.2773, -0.1832] | 0.2790 | 0.5101 |
| ordinary_fit_matched_vs_independent (matched_ordinary_P24 minus independent_ordinary_P24) | -0.0085 | [-0.0577, +0.0414] | 0.2939 | 0.3024 |

| practice slots | matched minus independent centered | 95% interval | matched | independent |
|---|---|---|---|---|
| 12 | +0.0138 | [-0.0287, +0.0566] | 0.2364 | 0.2226 |
| 24 | -0.0202 | [-0.0668, +0.0282] | 0.2790 | 0.2993 |
| 48 | +0.0181 | [-0.0075, +0.0447] | 0.3333 | 0.3152 |
| 6 | +0.0213 | [-0.0313, +0.0806] | 0.1991 | 0.1778 |

Main contrast pair tally (synthetic reversals): {'both': 199, 'neither': 595, 'only_a': 63, 'only_b': 82}

Context swap on matched centered: {"large": {"decisions_changed_by_swap": 212, "own_context_follows_partner": 12, "reversals": 273, "swap_follows_partner": 94}, "official": {"decisions_changed_by_swap": 612, "own_context_follows_partner": 5, "reversals": 1223, "swap_follows_partner": 301}, "synthetic": {"decisions_changed_by_swap": 610, "own_context_follows_partner": 43, "reversals": 939, "swap_follows_partner": 262}}
