# Priced compression choice: trial

1200 test files in 229 whole groups; prices (bytes per KiB of decoder memory) 0.01, 0.1, 1.0, 10.0, 100.0; training prices [0.0, 0.03, 0.3, 3.0, 30.0]. Cost = (shipped bytes + price x decoder KiB) / (n + 1); `store` is exactly 1. Lower is better. Not an official benchmark. Raw timing is never used.

## Policies (mean normalized cost)

| policy | mean | 0.01 | 0.1 | 1.0 | 10.0 | 100.0 | price 0 | optimal of 6000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle | 0.56915 | 0.4829 | 0.4841 | 0.4945 | 0.5755 | 0.8088 | 0.48274 |  |
| decomposed | 0.57199 | 0.4856 | 0.4867 | 0.4962 | 0.5779 | 0.8137 | 0.48548 | 4597 |
| decomposed_size | 0.57470 | 0.4873 | 0.4884 | 0.4983 | 0.5836 | 0.8158 | 0.48720 | 4431 |
| decomposed_perm | 0.57474 | 0.4874 | 0.4884 | 0.4981 | 0.5833 | 0.8166 | 0.48728 | 4407 |
| size_table | 0.57488 | 0.4867 | 0.4876 | 0.4988 | 0.5833 | 0.8179 | 0.48664 | 4440 |
| price_only | 0.61583 | 0.4908 | 0.4917 | 0.5012 | 0.5955 | 1.0000 | 0.49068 | 3690 |
| gap_world | 0.62549 | 0.5553 | 0.6082 | 0.4965 | 0.5836 | 0.8839 | 0.48559 | 2550 |
| freq_table | 0.71782 | 0.4884 | 0.4893 | 0.4986 | 0.5916 | 1.5212 | 0.48829 | 3389 |
| fixed_zlib_sized | 0.72352 | 0.4908 | 0.4917 | 0.5012 | 0.5955 | 1.5385 | 0.49068 | 3149 |
| fixed_zlib_w9 | 0.74268 | 0.5303 | 0.5312 | 0.5398 | 0.6258 | 1.4863 | 0.53021 | 1758 |
| fixed_store | 1.00000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00000 | 742 |
| fixed_xz_4k | 1.51740 | 0.5592 | 0.5631 | 0.6019 | 0.9902 | 4.8725 | 0.55880 | 566 |
| fixed_xz_sized | 1.52192 | 0.5574 | 0.5613 | 0.6004 | 0.9912 | 4.8992 | 0.55699 | 611 |
| fixed_bz2_1 | 12.44336 | 0.5600 | 0.6082 | 1.0897 | 5.9046 | 54.0542 | 0.55469 | 122 |

## Paired comparisons (positive = treatment cheaper; 95% whole-group interval)

| comparison | saving | interval | wins / losses / ties (file x price) | price-0 world |
|---|---:|---:|---:|---:|
| decomposed vs size_table | +0.00289 [+0.00231, +0.00348] | positive | 697 / 461 / 4842 | +0.00116 |
| decomposed vs price_only | +0.04384 [+0.03852, +0.04874] | positive | 1515 / 335 / 4150 | +0.00520 |
| decomposed vs freq_table | +0.14583 [+0.10899, +0.18761] | positive | 1793 / 427 / 3780 | +0.00281 |
| decomposed vs decomposed_perm | +0.00275 [+0.00210, +0.00345] | positive | 700 / 473 / 4827 | +0.00180 |
| decomposed vs decomposed_size | +0.00271 [+0.00205, +0.00344] | positive | 702 / 464 / 4834 | +0.00172 |
| decomposed vs gap_world | +0.05350 [+0.04815, +0.05960] | positive | 2657 / 212 / 3131 | +0.00010 |
| decomposed vs fixed_zlib_sized | +0.15154 [+0.10996, +0.19989] | positive | 2011 / 376 / 3613 | +0.00520 |
| gap_world vs size_table | -0.05061 [-0.05653, -0.04534] | negative | 633 / 2875 / 2492 | +0.00106 |
| size_table vs price_only | +0.04095 [+0.03556, +0.04583] | positive | 1033 / 16 / 4951 | +0.00404 |
| size_table vs freq_table | +0.14294 [+0.10631, +0.18454] | positive | 1358 / 189 / 4453 | +0.00165 |

## Priced totals (sum of shipped bytes + price x KiB)

| policy | 0.01 | 0.1 | 1.0 | 10.0 | 100.0 |
|---|---:|---:|---:|---:|---:|
| oracle | 1,713,104 | 1,717,666 | 1,749,049 | 1,942,977 | 2,934,276 |
| decomposed | 1,742,677 | 1,746,316 | 1,773,579 | 1,962,930 | 2,988,405 |
| size_table | 1,749,162 | 1,745,848 | 1,786,813 | 2,012,354 | 3,045,804 |
| decomposed_size | 1,751,842 | 1,755,141 | 1,781,882 | 1,988,185 | 3,020,421 |
| price_only | 1,842,058 | 1,843,617 | 1,859,205 | 2,015,082 | 5,574,188 |
| gap_world | 1,823,925 | 1,950,756 | 1,775,477 | 1,980,549 | 3,157,770 |
| fixed_zlib_sized | 1,842,058 | 1,843,617 | 1,859,205 | 2,015,082 | 3,573,850 |

## Verified reversals: 1152 of 1200 files have no action optimal at both the lowest and highest price

| policy | optimal at both ends | switched action | switched on stable files |
|---|---:|---:|---:|
| decomposed | 756 / 1152 | 1129 / 1152 | 32 / 48 |
| size_table | 733 / 1152 | 1152 / 1152 | 48 / 48 |
| decomposed_size | 726 / 1152 | 1147 / 1152 | 47 / 48 |
| decomposed_perm | 709 / 1152 | 1148 / 1152 | 48 / 48 |
| price_only | 522 / 1152 | 1152 / 1152 | 48 / 48 |
| gap_world | 60 / 1152 | 1152 / 1152 | 48 / 48 |
| fixed_bz2_1 | 0 / 1152 | 0 / 1152 | 0 / 48 |
| fixed_store | 0 / 1152 | 0 / 1152 | 0 / 48 |
| fixed_xz_4k | 0 / 1152 | 0 / 1152 | 0 / 48 |
| fixed_xz_sized | 0 / 1152 | 0 / 1152 | 0 / 48 |
| fixed_zlib_sized | 0 / 1152 | 0 / 1152 | 0 / 48 |
| fixed_zlib_w9 | 0 / 1152 | 0 / 1152 | 0 / 48 |
| freq_table | 0 / 1152 | 0 / 1152 | 0 / 48 |

## Families (mean normalized cost)

| family | files | groups | reversals | oracle | decomposed | decomposed_size | size_table | price_only | gap_world | fixed_zlib_sized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| django_mo | 300 | 96 | 300 | 0.5770 | 0.5796 | 0.5876 | 0.5873 | 0.6291 | 0.6268 | 0.6664 |
| django_po | 300 | 93 | 297 | 0.4666 | 0.4701 | 0.4687 | 0.4689 | 0.5281 | 0.5095 | 0.5026 |
| go_asm | 300 | 50 | 263 | 0.5002 | 0.5043 | 0.5055 | 0.5062 | 0.5538 | 0.5515 | 0.6148 |
| go_testprog | 300 | 82 | 292 | 0.7329 | 0.7339 | 0.7370 | 0.7371 | 0.7523 | 0.8141 | 1.1103 |

## Calibration budget (descriptive; first k calibration files by order hash)

| files per action | decomposed | size_table | decomposed vs size_table |
|---|---:|---:|---:|
| 50 | 0.57891 | 0.57405 | -0.00486 [-0.00701, -0.00304] |
| 100 | 0.57899 | 0.57490 | -0.00409 [-0.00599, -0.00241] |
| 200 | 0.57295 | 0.57486 | +0.00191 [+0.00117, +0.00256] |
| 400 | 0.57202 | 0.57458 | +0.00255 [+0.00197, +0.00315] |
| full | 0.57199 | 0.57488 | +0.00289 [+0.00231, +0.00348] |

## Oracle winner counts by price (store, zlib_sized, zlib_w9, bz2_1, xz_sized, xz_4k)

| price | counts |
|---|---:|
| 0.0 | [2, 806, 39, 66, 285, 2] |
| 0.01 | [2, 766, 79, 65, 190, 98] |
| 0.1 | [2, 782, 79, 49, 191, 97] |
| 1.0 | [2, 830, 86, 8, 172, 102] |
| 10.0 | [115, 691, 247, 0, 58, 89] |
| 100.0 | [621, 80, 480, 0, 0, 19] |

Gates: oracle_not_worse=True, prices_disjoint=True, reversal_files_exist=True, store_costs_one=True

