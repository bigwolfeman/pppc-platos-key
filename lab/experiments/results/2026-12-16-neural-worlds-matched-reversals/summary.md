# Matched-world reversal learning: results

Synthetic scheduling environment, CPU only, not an official benchmark. Protocol: [PROTOCOL.md](../../../neural_worlds/PROTOCOL.md). Independent unit: one test case (a pair of fresh batches with its worlds); five matched initializations are averaged inside each case before the paired bootstrap (10,000 whole-case draws, percentile 95%).

Structural fit recovered hidden surcharge h=[0.2, -0.2, 0.2] and overrun kappa=1.5 (truth h=[0.2, -0.1, 0.15], kappa 1.5), fit MSE 7.10.

### Fresh families (primary): arms at 1000 practice quads

Cases: 673 reversal pairs, 5327 stable pairs, 0 ties excluded.

| Arm | Reversal both-correct | Per-cell accuracy | Mean regret | False reversals (stable) | Init spread (min-max both) |
|---|---:|---:|---:|---:|---|
| neural/match_dod | 0.388 | 0.859 | 1.71 | 0.076 | 0.345-0.467 |
| neural/match_ord | 0.311 | 0.849 | 1.87 | 0.071 | 0.303-0.322 |
| neural/match_shuf | 0.344 | 0.856 | 1.75 | 0.073 | 0.314-0.367 |
| neural/rand_ord | 0.351 | 0.857 | 1.69 | 0.071 | 0.311-0.406 |
| neural/rand_dod | 0.369 | 0.851 | 1.92 | 0.085 | 0.337-0.397 |
| neural/blind_match_dod | 0.000 | 0.742 | 4.92 | 0.000 | 0.000-0.000 |
| bilinear/match_dod | 0.264 | 0.786 | 3.92 | 0.092 | 0.264-0.264 |
| bilinear/match_ord | 0.242 | 0.781 | 3.99 | 0.087 | 0.242-0.242 |
| bilinear/rand_ord | 0.266 | 0.782 | 3.98 | 0.089 | 0.266-0.266 |
| main/match_dod | 0.000 | 0.700 | 6.50 | 0.000 | 0.000-0.000 |
| cubic/match_dod | 0.309 | 0.843 | 1.93 | 0.075 | 0.309-0.309 |
| cubic/match_ord | 0.282 | 0.840 | 2.02 | 0.075 | 0.282-0.282 |
| cubic/rand_ord | 0.296 | 0.843 | 1.98 | 0.074 | 0.296-0.296 |
| fixed/public_simulator | 0.533 | 0.816 | 4.25 | 0.102 | single fit |
| fixed/structural_fit | 0.878 | 0.982 | 0.03 | 0.013 | single fit |
| fixed/posted_formula | 0.312 | 0.661 | 12.38 | 0.095 | single fit |
| fixed/max_value_routine | 0.000 | 0.467 | 22.94 | 0.000 | single fit |
| fixed/min_resource_routine | 0.000 | 0.544 | 13.25 | 0.000 | single fit |
| fixed/oracle | 1.000 | 1.000 | 0.00 | 0.000 | single fit |

### Fresh families (primary): paired contrasts, reversal both-correct

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 673 | +0.0374 | [+0.0149, +0.0597] | 229 / 152 / 292 |
| objective on same matched data: neural/match_dod - neural/match_ord | 673 | +0.0776 | [+0.0544, +0.1001] | 256 / 131 / 286 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 673 | -0.0401 | [-0.0571, -0.0232] | 119 / 182 / 372 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 673 | +0.0181 | [-0.0059, +0.0422] | 241 / 204 / 228 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 673 | +0.0449 | [+0.0226, +0.0672] | 232 / 162 / 279 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 673 | +0.3884 | [+0.3614, +0.4155] | 461 / 0 / 212 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 673 | +0.1239 | [+0.0874, +0.1593] | 313 / 126 / 234 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 673 | +0.3884 | [+0.3614, +0.4155] | 461 / 0 / 212 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 673 | +0.0793 | [+0.0458, +0.1117] | 278 / 139 / 256 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 673 | -0.1450 | [-0.1869, -0.1022] | 188 / 300 / 185 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 673 | -0.4897 | [-0.5251, -0.4535] | 56 / 509 / 108 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 673 | +0.0764 | [+0.0398, +0.1129] | 286 / 152 / 235 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 673 | +0.3447 | [+0.3001, +0.3908] | 272 / 40 / 361 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 673 | +0.0223 | [+0.0015, +0.0431] | 33 / 18 / 622 |
| main objective: main/match_dod - main/match_ord | 673 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 673 |
| cubic objective: cubic/match_dod - cubic/match_ord | 673 | +0.0267 | [+0.0045, +0.0490] | 39 / 21 / 613 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 673 | -0.0238 | [-0.0416, -0.0059] | 11 / 27 / 635 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 673 | -0.0134 | [-0.0371, +0.0104] | 28 / 37 / 608 |

### Fresh families (primary): paired contrasts, per-cell accuracy on all non-tied cases

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 6000 | +0.0018 | [-0.0018, +0.0055] | 862 / 894 / 4244 |
| objective on same matched data: neural/match_dod - neural/match_ord | 6000 | +0.0098 | [+0.0060, +0.0136] | 957 / 826 / 4217 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 6000 | -0.0080 | [-0.0104, -0.0055] | 558 / 777 / 4665 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 6000 | -0.0062 | [-0.0107, -0.0015] | 956 / 1339 / 3705 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 6000 | +0.0029 | [-0.0009, +0.0069] | 983 / 923 / 4094 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 6000 | +0.1173 | [+0.1092, +0.1253] | 2098 / 696 / 3206 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 6000 | +0.0733 | [+0.0648, +0.0819] | 1419 / 880 / 3701 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 6000 | +0.1588 | [+0.1478, +0.1695] | 1834 / 742 / 3424 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 6000 | +0.0156 | [+0.0099, +0.0213] | 937 / 912 / 4151 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 6000 | +0.0430 | [+0.0331, +0.0528] | 1307 / 1352 / 3341 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 6000 | -0.1230 | [-0.1295, -0.1166] | 129 / 1892 / 3979 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 6000 | +0.1983 | [+0.1860, +0.2104] | 2235 / 1022 / 2743 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 6000 | +0.1660 | [+0.1571, +0.1750] | 1480 / 127 / 4393 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 6000 | +0.0043 | [+0.0006, +0.0079] | 220 / 177 / 5603 |
| main objective: main/match_dod - main/match_ord | 6000 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 6000 |
| cubic objective: cubic/match_dod - cubic/match_ord | 6000 | +0.0032 | [-0.0002, +0.0064] | 181 / 148 / 5671 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 6000 | -0.0005 | [-0.0033, +0.0023] | 122 / 129 / 5749 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 6000 | -0.0031 | [-0.0062, +0.0000] | 132 / 167 / 5701 |

### Fresh families (primary): paired contrasts, regret (negative diff = A has less regret)

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 6000 | +0.0195 | [-0.0531, +0.0898] | 937 / 881 / 4182 |
| objective on same matched data: neural/match_dod - neural/match_ord | 6000 | -0.1584 | [-0.2363, -0.0815] | 871 / 979 / 4150 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 6000 | +0.1779 | [+0.1293, +0.2277] | 807 / 564 / 4629 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 6000 | +0.2272 | [+0.1365, +0.3168] | 1407 / 965 / 3628 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 6000 | -0.0404 | [-0.1103, +0.0294] | 964 / 1017 / 4019 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 6000 | -3.2100 | [-3.4363, -2.9865] | 750 / 2160 / 3090 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 6000 | -2.2060 | [-2.4460, -1.9738] | 933 / 1418 / 3649 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 6000 | -4.7883 | [-5.1331, -4.4430] | 812 / 1836 / 3352 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 6000 | -0.2153 | [-0.3286, -0.1012] | 976 / 911 / 4113 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 6000 | -2.5410 | [-2.8613, -2.2322] | 1442 / 1294 / 3264 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 6000 | +1.6839 | [+1.5824, +1.7859] | 1928 / 105 / 3967 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 6000 | -10.6663 | [-11.3043, -10.0486] | 1115 / 2250 / 2635 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 6000 | -4.2248 | [-4.5279, -3.9346] | 128 / 1506 / 4366 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 6000 | -0.0689 | [-0.1870, +0.0503] | 179 / 223 / 5598 |
| main objective: main/match_dod - main/match_ord | 6000 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 6000 |
| cubic objective: cubic/match_dod - cubic/match_ord | 6000 | -0.0903 | [-0.1615, -0.0200] | 149 / 181 / 5670 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 6000 | +0.0122 | [-0.0758, +0.1025] | 130 / 122 / 5748 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 6000 | +0.0350 | [-0.0325, +0.1016] | 168 / 135 / 5697 |

### Fresh families (primary): paired contrasts, false reversals on stable pairs

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 5327 | +0.0047 | [+0.0004, +0.0090] | 641 / 493 / 4193 |
| objective on same matched data: neural/match_dod - neural/match_ord | 5327 | +0.0047 | [+0.0003, +0.0089] | 642 / 495 / 4190 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 5327 | -0.0000 | [-0.0033, +0.0032] | 426 / 441 / 4460 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 5327 | +0.0141 | [+0.0091, +0.0190] | 911 / 552 / 3864 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 5327 | +0.0028 | [-0.0014, +0.0069] | 616 / 600 / 4111 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 5327 | +0.0757 | [+0.0708, +0.0806] | 1064 / 0 / 4263 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 5327 | -0.0161 | [-0.0244, -0.0076] | 859 / 476 / 3992 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 5327 | +0.0757 | [+0.0708, +0.0806] | 1064 / 0 / 4263 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 5327 | +0.0012 | [-0.0056, +0.0078] | 807 / 373 / 4147 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 5327 | -0.0264 | [-0.0357, -0.0175] | 921 / 530 / 3876 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 5327 | +0.0631 | [+0.0577, +0.0685] | 1022 / 66 / 4239 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 5327 | -0.0197 | [-0.0284, -0.0108] | 930 / 492 / 3905 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 5327 | -0.0895 | [-0.0984, -0.0811] | 61 / 538 / 4728 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 5327 | +0.0043 | [-0.0021, +0.0109] | 166 / 143 / 5018 |
| main objective: main/match_dod - main/match_ord | 5327 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 5327 |
| cubic objective: cubic/match_dod - cubic/match_ord | 5327 | -0.0008 | [-0.0064, +0.0049] | 117 / 121 / 5089 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 5327 | -0.0017 | [-0.0068, +0.0034] | 92 / 101 / 5134 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 5327 | +0.0011 | [-0.0041, +0.0064] | 110 / 104 / 5113 |

### test_fresh: reversal both-correct by changed constraint

| Arm | cap (n=149) | deadline (n=114) | price (n=410) |
|---|---:|---:|---:|
| neural/match_dod | 0.215 | 0.286 | 0.480 |
| neural/match_shuf | 0.205 | 0.233 | 0.424 |
| neural/rand_ord | 0.201 | 0.253 | 0.433 |
| neural/blind_match_dod | 0.000 | 0.000 | 0.000 |
| bilinear/match_dod | 0.101 | 0.132 | 0.361 |
| fixed/public_simulator | 0.463 | 0.588 | 0.544 |
| fixed/structural_fit | 0.886 | 0.860 | 0.880 |
| fixed/oracle | 1.000 | 1.000 | 1.000 |

### Practice families, fresh actions (secondary): arms at 1000 practice quads

Cases: 397 reversal pairs, 2603 stable pairs, 0 ties excluded.

| Arm | Reversal both-correct | Per-cell accuracy | Mean regret | False reversals (stable) | Init spread (min-max both) |
|---|---:|---:|---:|---:|---|
| neural/match_dod | 0.515 | 0.880 | 1.12 | 0.081 | 0.479-0.554 |
| neural/match_ord | 0.430 | 0.867 | 1.28 | 0.075 | 0.403-0.451 |
| neural/match_shuf | 0.447 | 0.874 | 1.20 | 0.076 | 0.426-0.466 |
| neural/rand_ord | 0.420 | 0.869 | 1.22 | 0.073 | 0.388-0.453 |
| neural/rand_dod | 0.489 | 0.868 | 1.29 | 0.081 | 0.474-0.506 |
| neural/blind_match_dod | 0.000 | 0.735 | 4.83 | 0.000 | 0.000-0.000 |
| bilinear/match_dod | 0.292 | 0.778 | 3.54 | 0.100 | 0.292-0.292 |
| bilinear/match_ord | 0.280 | 0.774 | 3.57 | 0.090 | 0.280-0.280 |
| bilinear/rand_ord | 0.287 | 0.774 | 3.60 | 0.089 | 0.287-0.287 |
| main/match_dod | 0.000 | 0.669 | 7.04 | 0.000 | 0.000-0.000 |
| cubic/match_dod | 0.398 | 0.857 | 1.48 | 0.087 | 0.398-0.398 |
| cubic/match_ord | 0.398 | 0.856 | 1.44 | 0.083 | 0.398-0.398 |
| cubic/rand_ord | 0.395 | 0.855 | 1.50 | 0.081 | 0.395-0.395 |
| fixed/public_simulator | 0.539 | 0.813 | 3.91 | 0.106 | single fit |
| fixed/structural_fit | 0.854 | 0.978 | 0.05 | 0.013 | single fit |
| fixed/posted_formula | 0.370 | 0.690 | 9.24 | 0.097 | single fit |
| fixed/max_value_routine | 0.000 | 0.484 | 19.76 | 0.000 | single fit |
| fixed/min_resource_routine | 0.000 | 0.521 | 13.52 | 0.000 | single fit |
| fixed/oracle | 1.000 | 1.000 | 0.00 | 0.000 | single fit |

### Practice families, fresh actions (secondary): paired contrasts, reversal both-correct

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 397 | +0.0952 | [+0.0660, +0.1249] | 155 / 65 / 177 |
| objective on same matched data: neural/match_dod - neural/match_ord | 397 | +0.0851 | [+0.0544, +0.1164] | 153 / 74 / 170 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 397 | +0.0101 | [-0.0101, +0.0297] | 81 / 67 / 249 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 397 | +0.0685 | [+0.0383, +0.0992] | 142 / 87 / 168 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 397 | +0.0685 | [+0.0368, +0.1003] | 146 / 82 / 169 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 397 | +0.5154 | [+0.4761, +0.5537] | 298 / 0 / 99 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 397 | +0.2232 | [+0.1748, +0.2720] | 195 / 58 / 144 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 397 | +0.5154 | [+0.4761, +0.5537] | 298 / 0 / 99 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 397 | +0.1174 | [+0.0736, +0.1617] | 151 / 76 / 170 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 397 | -0.0237 | [-0.0811, +0.0343] | 132 / 140 / 125 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 397 | -0.3385 | [-0.3864, -0.2892] | 35 / 243 / 119 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 397 | +0.1451 | [+0.0942, +0.1965] | 173 / 79 / 145 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 397 | +0.3149 | [+0.2569, +0.3728] | 152 / 27 / 218 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 397 | +0.0126 | [-0.0151, +0.0403] | 18 / 13 / 366 |
| main objective: main/match_dod - main/match_ord | 397 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 397 |
| cubic objective: cubic/match_dod - cubic/match_ord | 397 | +0.0000 | [-0.0302, +0.0302] | 18 / 18 / 361 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 397 | -0.0076 | [-0.0302, +0.0151] | 10 / 13 / 374 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 397 | +0.0025 | [-0.0227, +0.0277] | 13 / 12 / 372 |

### Practice families, fresh actions (secondary): paired contrasts, per-cell accuracy on all non-tied cases

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 3000 | +0.0108 | [+0.0054, +0.0163] | 460 / 369 / 2171 |
| objective on same matched data: neural/match_dod - neural/match_ord | 3000 | +0.0128 | [+0.0072, +0.0185] | 480 / 377 / 2143 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 3000 | -0.0019 | [-0.0052, +0.0014] | 293 / 330 / 2377 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 3000 | -0.0008 | [-0.0068, +0.0053] | 447 / 518 / 2035 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 3000 | +0.0063 | [+0.0007, +0.0117] | 470 / 406 / 2124 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 3000 | +0.1448 | [+0.1321, +0.1569] | 1081 / 332 / 1587 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 3000 | +0.1021 | [+0.0898, +0.1145] | 773 / 378 / 1849 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 3000 | +0.2110 | [+0.1952, +0.2272] | 1058 / 343 / 1599 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 3000 | +0.0231 | [+0.0152, +0.0314] | 454 / 397 / 2149 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 3000 | +0.0668 | [+0.0527, +0.0809] | 705 / 597 / 1698 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 3000 | -0.0979 | [-0.1064, -0.0896] | 68 / 828 / 2104 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 3000 | +0.1898 | [+0.1734, +0.2058] | 1058 / 443 / 1499 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 3000 | +0.1647 | [+0.1517, +0.1773] | 759 / 81 / 2160 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 3000 | +0.0038 | [-0.0013, +0.0090] | 105 / 93 / 2802 |
| main objective: main/match_dod - main/match_ord | 3000 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 3000 |
| cubic objective: cubic/match_dod - cubic/match_ord | 3000 | +0.0003 | [-0.0043, +0.0052] | 86 / 85 / 2829 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 3000 | +0.0000 | [-0.0038, +0.0038] | 58 / 58 / 2884 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 3000 | +0.0013 | [-0.0027, +0.0052] | 69 / 61 / 2870 |

### Practice families, fresh actions (secondary): paired contrasts, regret (negative diff = A has less regret)

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 3000 | -0.1081 | [-0.1892, -0.0289] | 390 / 465 / 2145 |
| objective on same matched data: neural/match_dod - neural/match_ord | 3000 | -0.1673 | [-0.2534, -0.0833] | 391 / 488 / 2121 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 3000 | +0.0592 | [+0.0093, +0.1091] | 337 / 307 / 2356 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 3000 | +0.0708 | [-0.0237, +0.1672] | 553 / 458 / 1989 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 3000 | -0.0851 | [-0.1755, +0.0025] | 421 / 478 / 2101 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 3000 | -3.7187 | [-4.0579, -3.3841] | 338 / 1127 / 1535 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 3000 | -2.4215 | [-2.7308, -2.1242] | 398 / 771 / 1831 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 3000 | -5.9224 | [-6.4355, -5.4183] | 368 / 1068 / 1564 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 3000 | -0.3692 | [-0.5039, -0.2399] | 417 / 446 / 2137 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 3000 | -2.7957 | [-3.2024, -2.4001] | 629 / 707 / 1664 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 3000 | +1.0691 | [+0.9694, +1.1725] | 838 / 65 / 2097 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 3000 | -8.1225 | [-8.8386, -7.4081] | 467 / 1068 / 1465 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 3000 | -3.8647 | [-4.2534, -3.4855] | 84 / 784 / 2132 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 3000 | -0.0341 | [-0.1798, +0.1150] | 94 / 107 / 2799 |
| main objective: main/match_dod - main/match_ord | 3000 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 3000 |
| cubic objective: cubic/match_dod - cubic/match_ord | 3000 | +0.0430 | [-0.0316, +0.1203] | 86 / 88 / 2826 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 3000 | -0.0307 | [-0.1430, +0.0745] | 59 / 59 / 2882 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 3000 | -0.0539 | [-0.1250, +0.0160] | 62 / 69 / 2869 |

### Practice families, fresh actions (secondary): paired contrasts, false reversals on stable pairs

| Contrast (A - B) | n cases | Mean diff | 95% interval | A better / worse / tied |
|---|---:|---:|---|---:|
| PRIMARY: neural/match_dod - neural/rand_ord | 2603 | +0.0077 | [+0.0014, +0.0141] | 301 / 218 / 2084 |
| objective on same matched data: neural/match_dod - neural/match_ord | 2603 | +0.0057 | [-0.0011, +0.0125] | 291 / 238 / 2074 |
| matched sampling at ordinary loss: neural/match_ord - neural/rand_ord | 2603 | +0.0020 | [-0.0027, +0.0068] | 201 / 194 / 2208 |
| DoD on random worlds: neural/rand_dod - neural/rand_ord | 2603 | +0.0078 | [+0.0015, +0.0141] | 348 / 236 / 2019 |
| real vs shuffled pairing: neural/match_dod - neural/match_shuf | 2603 | +0.0050 | [-0.0014, +0.0114] | 285 / 260 / 2058 |
| negative control: world-blind: neural/match_dod - neural/blind_match_dod | 2603 | +0.0809 | [+0.0729, +0.0892] | 474 / 0 / 2129 |
| vs bilinear same data: neural/match_dod - bilinear/match_dod | 2603 | -0.0186 | [-0.0313, -0.0055] | 383 / 238 / 1982 |
| vs main-effects linear same data: neural/match_dod - main/match_dod | 2603 | +0.0809 | [+0.0729, +0.0892] | 474 / 0 / 2129 |
| vs cubic ridge same data: neural/match_dod - cubic/match_dod | 2603 | -0.0063 | [-0.0165, +0.0040] | 327 / 189 / 2087 |
| vs public simulator: neural/match_dod - fixed/public_simulator | 2603 | -0.0255 | [-0.0391, -0.0117] | 399 / 264 / 1940 |
| vs structural fit: neural/match_dod - fixed/structural_fit | 2603 | +0.0678 | [+0.0592, +0.0765] | 455 / 28 / 2120 |
| vs posted formula: neural/match_dod - fixed/posted_formula | 2603 | -0.0159 | [-0.0290, -0.0029] | 407 / 235 / 1961 |
| structural fit vs public simulator: fixed/structural_fit - fixed/public_simulator | 2603 | -0.0934 | [-0.1060, -0.0803] | 34 / 277 / 2292 |
| bilinear objective: bilinear/match_dod - bilinear/match_ord | 2603 | +0.0100 | [+0.0008, +0.0192] | 87 / 61 / 2455 |
| main objective: main/match_dod - main/match_ord | 2603 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 2603 |
| cubic objective: cubic/match_dod - cubic/match_ord | 2603 | +0.0046 | [-0.0035, +0.0131] | 66 / 54 / 2483 |
| bilinear sampling: bilinear/match_ord - bilinear/rand_ord | 2603 | +0.0004 | [-0.0065, +0.0073] | 43 / 42 / 2518 |
| cubic sampling: cubic/match_ord - cubic/rand_ord | 2603 | +0.0012 | [-0.0061, +0.0088] | 51 / 48 / 2504 |

### test_in: reversal both-correct by changed constraint

| Arm | cap (n=92) | deadline (n=58) | price (n=247) |
|---|---:|---:|---:|
| neural/match_dod | 0.357 | 0.341 | 0.615 |
| neural/match_shuf | 0.291 | 0.245 | 0.552 |
| neural/rand_ord | 0.263 | 0.231 | 0.523 |
| neural/blind_match_dod | 0.000 | 0.000 | 0.000 |
| bilinear/match_dod | 0.152 | 0.103 | 0.389 |
| fixed/public_simulator | 0.511 | 0.414 | 0.579 |
| fixed/structural_fit | 0.913 | 0.776 | 0.850 |
| fixed/oracle | 1.000 | 1.000 | 1.000 |

### Learning curve: reversal both-correct on fresh-family test cases

| Arm | 250 | 500 | 1000 | 2000 |
|---|---:|---:|---:|---:|
| neural/match_dod | 0.363 | 0.368 | 0.388 | 0.429 |
| neural/match_ord | 0.353 | 0.331 | 0.311 | 0.322 |
| neural/rand_ord | 0.358 | 0.333 | 0.351 | 0.341 |
| bilinear/match_dod | 0.278 | 0.269 | 0.264 | 0.275 |
| bilinear/rand_ord | 0.262 | 0.260 | 0.266 | 0.264 |
| main/match_dod | 0.000 | 0.000 | 0.000 | 0.000 |
| cubic/match_dod | 0.330 | 0.322 | 0.309 | 0.319 |
| cubic/rand_ord | 0.273 | 0.288 | 0.296 | 0.296 |

Gates: {"identity_disjoint_all_splits": true, "ledger_recheck": true, "reload_vs_retrain_max_pred_diff": 0.0, "peak_rss_mb": 1704.8359375}
Run seconds: 707.

