Streams (independent units): 32. Primary practice size: 24 slots.

## Stratum: all

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 753 / 2536 | 5027 / 8016 | 751 / 5480 | 262 / 7986 | 18604 / 24365 | 0.0659 |
| matched_corrected_P24 | 1093 / 2536 | 5199 / 8016 | 1001 / 5480 | 267 / 7986 | 19078 / 24365 | 0.0625 |
| independent_corrected_P24 | 1111 / 2536 | 5282 / 8016 | 951 / 5480 | 267 / 7986 | 19299 / 24365 | 0.0596 |
| shuffled_centered_P24 | 412 / 2536 | 1545 / 8016 | 3421 / 5480 | 341 / 7986 | 10802 / 24365 | 0.2415 |
| random_context_P24 | 348 / 2536 | 4296 / 8016 | 989 / 5480 | 1670 / 7986 | 17022 / 24365 | 0.0980 |
| script_best_expert_P24 | 1605 / 2536 | 5709 / 8016 | 995 / 5480 | 18 / 7986 | 20325 / 24365 | 0.0539 |
| expert0 | 1620 / 2536 | 5758 / 8016 | 973 / 5480 | 12 / 7986 | 20391 / 24365 | 0.0526 |
| expert1 | 1620 / 2536 | 5551 / 8016 | 1142 / 5480 | 31 / 7986 | 20146 / 24365 | 0.0569 |
| expert2 | 1577 / 2536 | 5663 / 8016 | 1001 / 5480 | 16 / 7986 | 20209 / 24365 | 0.0562 |
| expert3 | 1630 / 2536 | 5765 / 8016 | 958 / 5480 | 13 / 7986 | 20432 / 24365 | 0.0529 |
| prior1 | 0 / 2536 | 4541 / 8016 | 0 / 5480 | 0 / 7986 | 16982 / 24365 | 0.1021 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| corrected_vs_uncorrected_learned (matched_corrected_P24 minus matched_centered_P24) | +0.1341 | [+0.0942, +0.1803] | 0.4310 | 0.2969 |
| independent_corrected_vs_best_expert (independent_corrected_P24 minus script_best_expert_P24) | -0.1948 | [-0.2447, -0.1492] | 0.4381 | 0.6329 |
| main_corrected_vs_best_expert (matched_corrected_P24 minus script_best_expert_P24) | -0.2019 | [-0.2489, -0.1560] | 0.4310 | 0.6329 |
| matched_centered_vs_best_expert (matched_centered_P24 minus script_best_expert_P24) | -0.3360 | [-0.3834, -0.2890] | 0.2969 | 0.6329 |
| matched_centered_vs_random_context (matched_centered_P24 minus random_context_P24) | +0.1597 | [+0.1063, +0.2123] | 0.2969 | 0.1372 |
| matched_centered_vs_shuffled (matched_centered_P24 minus shuffled_centered_P24) | +0.1345 | [+0.0667, +0.2008] | 0.2969 | 0.1625 |
| matched_vs_independent_corrected (matched_corrected_P24 minus independent_corrected_P24) | -0.0071 | [-0.0625, +0.0471] | 0.4310 | 0.4381 |

## Stratum: large

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 91 / 306 | 1093 / 1522 | 146 / 1216 | 33 / 1483 | 3797 / 4579 | 0.0302 |
| matched_corrected_P24 | 108 / 306 | 1066 / 1522 | 185 / 1216 | 30 / 1483 | 3783 / 4579 | 0.0303 |
| independent_corrected_P24 | 98 / 306 | 1058 / 1522 | 184 / 1216 | 30 / 1483 | 3777 / 4579 | 0.0307 |
| shuffled_centered_P24 | 42 / 306 | 291 / 1522 | 775 / 1216 | 69 / 1483 | 2004 / 4579 | 0.1704 |
| random_context_P24 | 50 / 306 | 928 / 1522 | 220 / 1216 | 280 / 1483 | 3469 / 4579 | 0.0569 |
| script_best_expert_P24 | 134 / 306 | 1062 / 1522 | 198 / 1216 | 13 / 1483 | 3749 / 4579 | 0.0366 |
| expert0 | 129 / 306 | 1066 / 1522 | 190 / 1216 | 9 / 1483 | 3747 / 4579 | 0.0369 |
| expert1 | 162 / 306 | 1024 / 1522 | 261 / 1216 | 22 / 1483 | 3696 / 4579 | 0.0418 |
| expert2 | 132 / 306 | 1074 / 1522 | 188 / 1216 | 12 / 1483 | 3767 / 4579 | 0.0337 |
| expert3 | 128 / 306 | 1043 / 1522 | 203 / 1216 | 10 / 1483 | 3709 / 4579 | 0.0400 |
| prior1 | 0 / 306 | 1000 / 1522 | 0 / 1216 | 0 / 1483 | 3400 / 4579 | 0.0570 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| corrected_vs_uncorrected_learned (matched_corrected_P24 minus matched_centered_P24) | +0.0556 | [+0.0064, +0.1075] | 0.3529 | 0.2974 |
| independent_corrected_vs_best_expert (independent_corrected_P24 minus script_best_expert_P24) | -0.1176 | [-0.1583, -0.0803] | 0.3203 | 0.4379 |
| main_corrected_vs_best_expert (matched_corrected_P24 minus script_best_expert_P24) | -0.0850 | [-0.1174, -0.0521] | 0.3529 | 0.4379 |
| matched_centered_vs_best_expert (matched_centered_P24 minus script_best_expert_P24) | -0.1405 | [-0.1953, -0.0878] | 0.2974 | 0.4379 |
| matched_centered_vs_random_context (matched_centered_P24 minus random_context_P24) | +0.1340 | [+0.0736, +0.1953] | 0.2974 | 0.1634 |
| matched_centered_vs_shuffled (matched_centered_P24 minus shuffled_centered_P24) | +0.1601 | [+0.0887, +0.2305] | 0.2974 | 0.1373 |
| matched_vs_independent_corrected (matched_corrected_P24 minus independent_corrected_P24) | +0.0327 | [-0.0032, +0.0726] | 0.3529 | 0.3203 |

## Stratum: official

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 379 / 1228 | 601 / 1835 | 176 / 607 | 125 / 1861 | 3180 / 5743 | 0.1188 |
| matched_corrected_P24 | 603 / 1228 | 898 / 1835 | 214 / 607 | 96 / 1861 | 3812 / 5743 | 0.0859 |
| independent_corrected_P24 | 627 / 1228 | 964 / 1835 | 179 / 607 | 94 / 1861 | 3986 / 5743 | 0.0769 |
| shuffled_centered_P24 | 243 / 1228 | 394 / 1835 | 352 / 607 | 72 / 1861 | 2823 / 5743 | 0.1538 |
| random_context_P24 | 160 / 1228 | 451 / 1835 | 149 / 607 | 531 / 1861 | 2782 / 5743 | 0.1509 |
| script_best_expert_P24 | 959 / 1228 | 1346 / 1835 | 167 / 607 | 0 / 1861 | 5010 / 5743 | 0.0207 |
| expert0 | 974 / 1228 | 1360 / 1835 | 173 / 607 | 0 / 1861 | 5039 / 5743 | 0.0184 |
| expert1 | 924 / 1228 | 1294 / 1835 | 186 / 607 | 0 / 1861 | 4970 / 5743 | 0.0215 |
| expert2 | 937 / 1228 | 1322 / 1835 | 163 / 607 | 0 / 1861 | 4942 / 5743 | 0.0246 |
| expert3 | 996 / 1228 | 1406 / 1835 | 148 / 607 | 0 / 1861 | 5157 / 5743 | 0.0159 |
| prior1 | 0 / 1228 | 436 / 1835 | 0 / 607 | 0 / 1861 | 2966 / 5743 | 0.1482 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| corrected_vs_uncorrected_learned (matched_corrected_P24 minus matched_centered_P24) | +0.1824 | [+0.1154, +0.2552] | 0.4910 | 0.3086 |
| independent_corrected_vs_best_expert (independent_corrected_P24 minus script_best_expert_P24) | -0.2704 | [-0.3519, -0.1950] | 0.5106 | 0.7809 |
| main_corrected_vs_best_expert (matched_corrected_P24 minus script_best_expert_P24) | -0.2899 | [-0.3710, -0.2126] | 0.4910 | 0.7809 |
| matched_centered_vs_best_expert (matched_centered_P24 minus script_best_expert_P24) | -0.4723 | [-0.5468, -0.3951] | 0.3086 | 0.7809 |
| matched_centered_vs_random_context (matched_centered_P24 minus random_context_P24) | +0.1783 | [+0.1004, +0.2574] | 0.3086 | 0.1303 |
| matched_centered_vs_shuffled (matched_centered_P24 minus shuffled_centered_P24) | +0.1107 | [+0.0138, +0.2083] | 0.3086 | 0.1979 |
| matched_vs_independent_corrected (matched_corrected_P24 minus independent_corrected_P24) | -0.0195 | [-0.1063, +0.0666] | 0.4910 | 0.5106 |

## Stratum: synthetic

| arm | both right on reversals | both right on all verified pairs | false reversals / stable | false flips hi vs hi+25% / stable | per-world correct | mean regret |
|---|---|---|---|---|---|---|
| matched_centered_P24 | 283 / 1002 | 3333 / 4659 | 429 / 3657 | 104 / 4642 | 11627 / 14043 | 0.0546 |
| matched_corrected_P24 | 382 / 1002 | 3235 / 4659 | 602 / 3657 | 141 / 4642 | 11483 / 14043 | 0.0628 |
| independent_corrected_P24 | 386 / 1002 | 3260 / 4659 | 588 / 3657 | 143 / 4642 | 11536 / 14043 | 0.0615 |
| shuffled_centered_P24 | 127 / 1002 | 860 / 4659 | 2294 / 3657 | 200 / 4642 | 5975 / 14043 | 0.3026 |
| random_context_P24 | 138 / 1002 | 2917 / 4659 | 620 / 3657 | 859 / 4642 | 10771 / 14043 | 0.0886 |
| script_best_expert_P24 | 512 / 1002 | 3301 / 4659 | 630 / 3657 | 5 / 4642 | 11566 / 14043 | 0.0739 |
| expert0 | 517 / 1002 | 3332 / 4659 | 610 / 3657 | 3 / 4642 | 11605 / 14043 | 0.0726 |
| expert1 | 534 / 1002 | 3233 / 4659 | 695 / 3657 | 9 / 4642 | 11480 / 14043 | 0.0771 |
| expert2 | 508 / 1002 | 3267 / 4659 | 650 / 3657 | 4 / 4642 | 11500 / 14043 | 0.0772 |
| expert3 | 506 / 1002 | 3316 / 4659 | 607 / 3657 | 3 / 4642 | 11566 / 14043 | 0.0731 |
| prior1 | 0 / 1002 | 3105 / 4659 | 0 / 3657 | 0 / 4642 | 10616 / 14043 | 0.0968 |

| contrast (both right on reversals) | difference | 95% stream interval | a | b |
|---|---|---|---|---|
| corrected_vs_uncorrected_learned (matched_corrected_P24 minus matched_centered_P24) | +0.0988 | [+0.0628, +0.1361] | 0.3812 | 0.2824 |
| independent_corrected_vs_best_expert (independent_corrected_P24 minus script_best_expert_P24) | -0.1257 | [-0.1704, -0.0827] | 0.3852 | 0.5110 |
| main_corrected_vs_best_expert (matched_corrected_P24 minus script_best_expert_P24) | -0.1297 | [-0.1683, -0.0919] | 0.3812 | 0.5110 |
| matched_centered_vs_best_expert (matched_centered_P24 minus script_best_expert_P24) | -0.2285 | [-0.2692, -0.1868] | 0.2824 | 0.5110 |
| matched_centered_vs_random_context (matched_centered_P24 minus random_context_P24) | +0.1447 | [+0.0970, +0.1922] | 0.2824 | 0.1377 |
| matched_centered_vs_shuffled (matched_centered_P24 minus shuffled_centered_P24) | +0.1557 | [+0.1012, +0.2116] | 0.2824 | 0.1267 |
| matched_vs_independent_corrected (matched_corrected_P24 minus independent_corrected_P24) | -0.0040 | [-0.0415, +0.0331] | 0.3812 | 0.3852 |

Main contrast pair tally (synthetic reversals): {'both': 325, 'neither': 433, 'only_a': 57, 'only_b': 187}
