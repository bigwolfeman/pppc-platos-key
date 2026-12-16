# Fresh families, fresh prices: follow-up

600 test files in 171 whole groups; prices (bytes per KiB of decoder memory) 0.005, 0.05, 0.5, 5.0, 50.0, 500.0; training prices [0.0, 0.03, 0.3, 3.0, 30.0]. Cost = (shipped bytes + price x decoder KiB) / (n + 1); `store` is exactly 1. Lower is better. Not an official benchmark. Raw timing is never used.

## Policies (mean normalized cost)

| policy | mean | 0.005 | 0.05 | 0.5 | 5.0 | 50.0 | 500.0 | price 0 | optimal of 3600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle | 0.50136 | 0.3684 | 0.3690 | 0.3751 | 0.4226 | 0.6006 | 0.8724 | 0.36830 |  |
| decomposed_size | 0.50643 | 0.3700 | 0.3706 | 0.3772 | 0.4279 | 0.6174 | 0.8754 | 0.36993 | 2928 |
| decomposed_perm | 0.50654 | 0.3701 | 0.3708 | 0.3773 | 0.4281 | 0.6178 | 0.8751 | 0.36999 | 2915 |
| decomposed | 0.50662 | 0.3739 | 0.3747 | 0.3809 | 0.4251 | 0.6120 | 0.8730 | 0.37383 | 2728 |
| size_table | 0.50740 | 0.3706 | 0.3705 | 0.3770 | 0.4283 | 0.6215 | 0.8765 | 0.37052 | 2854 |
| price_only | 0.60847 | 0.3745 | 0.3751 | 0.3814 | 0.4445 | 1.0754 | 1.0000 | 0.37440 | 2338 |
| gap_world_scaled | 0.62252 | 0.3745 | 0.3865 | 0.3829 | 0.4325 | 0.6205 | 1.5383 | 0.37869 | 2019 |
| gap_world | 0.70681 | 0.3727 | 0.4797 | 0.8142 | 0.4336 | 0.6192 | 1.5215 | 0.37401 | 1492 |
| fixed_store | 1.00000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00000 | 688 |
| freq_table | 1.33775 | 0.3764 | 0.3769 | 0.3815 | 0.4283 | 0.8955 | 5.5679 | 0.37636 | 2091 |
| fixed_zlib_w9 | 1.64699 | 0.4296 | 0.4302 | 0.4361 | 0.4952 | 1.0869 | 7.0040 | 0.42949 | 969 |
| fixed_zlib_sized | 1.67250 | 0.3745 | 0.3751 | 0.3814 | 0.4445 | 1.0754 | 7.3842 | 0.37440 | 1924 |
| fixed_xz_4k | 6.01109 | 0.4686 | 0.4713 | 0.4982 | 0.7676 | 3.4614 | 30.3994 | 0.46829 | 151 |
| fixed_xz_sized | 6.04577 | 0.4663 | 0.4690 | 0.4961 | 0.7673 | 3.4791 | 30.5970 | 0.46595 | 342 |
| fixed_bz2_1 | 69.27987 | 0.4462 | 0.4797 | 0.8142 | 4.1597 | 37.6147 | 372.1646 | 0.44252 | 47 |

## Paired comparisons (positive = treatment cheaper; 95% whole-group interval)

| comparison | saving | interval | wins / losses / ties (file x price) | price-0 world |
|---|---:|---:|---:|---:|
| decomposed vs size_table | +0.00078 [-0.00131, +0.00337] | includes zero | 298 / 482 / 2820 | -0.00331 |
| decomposed vs price_only | +0.10185 [+0.07610, +0.12821] | positive | 860 / 299 / 2441 | +0.00057 |
| decomposed vs freq_table | +0.83113 [+0.61081, +1.05758] | positive | 1133 / 433 / 2034 | +0.00253 |
| decomposed vs decomposed_perm | -0.00008 [-0.00219, +0.00286] | includes zero | 261 / 503 / 2836 | -0.00383 |
| decomposed vs decomposed_size | -0.00019 [-0.00232, +0.00272] | includes zero | 248 / 502 / 2850 | -0.00390 |
| decomposed vs gap_world | +0.20019 [+0.17502, +0.22327] | positive | 1423 / 88 / 2089 | +0.00018 |
| decomposed vs fixed_zlib_sized | +1.16588 [+0.83136, +1.50488] | positive | 1278 / 291 / 2031 | +0.00057 |
| gap_world vs size_table | -0.19941 [-0.22157, -0.17516] | negative | 241 / 1811 / 1548 | -0.00349 |
| gap_world_scaled vs gap_world | +0.08429 [+0.05863, +0.11011] | positive | 920 / 138 / 2542 | -0.00468 |
| gap_world_scaled vs size_table | -0.11512 [-0.13317, -0.09826] | negative | 305 / 1240 / 2055 | -0.00817 |
| decomposed vs gap_world_scaled | +0.11590 [+0.09916, +0.13422] | positive | 836 / 110 / 2654 | +0.00486 |
| size_table vs price_only | +0.10107 [+0.07543, +0.12709] | positive | 858 / 245 / 2497 | +0.00388 |
| size_table vs freq_table | +0.83035 [+0.61111, +1.05609] | positive | 1079 / 231 / 2290 | +0.00584 |

## Priced totals (sum of shipped bytes + price x KiB)

| policy | 0.005 | 0.05 | 0.5 | 5.0 | 50.0 | 500.0 |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 825,922 | 827,016 | 835,350 | 892,248 | 1,260,345 | 2,581,090 |
| decomposed | 885,914 | 888,664 | 908,111 | 909,198 | 1,355,186 | 2,583,478 |
| size_table | 851,991 | 832,720 | 839,691 | 909,167 | 1,376,391 | 2,599,136 |
| decomposed_size | 832,890 | 833,480 | 841,282 | 914,223 | 1,369,825 | 2,594,366 |
| price_only | 911,069 | 911,530 | 916,134 | 962,177 | 1,422,609 | 4,633,207 |
| gap_world | 879,695 | 932,197 | 1,063,091 | 924,167 | 1,358,418 | 4,827,604 |
| gap_world_scaled | 884,817 | 908,103 | 909,789 | 923,481 | 1,353,200 | 4,829,420 |
| fixed_zlib_sized | 911,069 | 911,530 | 916,134 | 962,177 | 1,422,609 | 6,026,930 |

## Verified reversals: 588 of 600 files have no action optimal at both the lowest and highest price

| policy | optimal at both ends | switched action | switched on stable files |
|---|---:|---:|---:|
| decomposed_perm | 489 / 588 | 588 / 588 | 12 / 12 |
| decomposed_size | 488 / 588 | 588 / 588 | 12 / 12 |
| size_table | 462 / 588 | 588 / 588 | 12 / 12 |
| decomposed | 399 / 588 | 579 / 588 | 2 / 12 |
| price_only | 384 / 588 | 588 / 588 | 12 / 12 |
| gap_world | 182 / 588 | 448 / 588 | 1 / 12 |
| gap_world_scaled | 182 / 588 | 476 / 588 | 3 / 12 |
| fixed_bz2_1 | 0 / 588 | 0 / 588 | 0 / 12 |
| fixed_store | 0 / 588 | 0 / 588 | 0 / 12 |
| fixed_xz_4k | 0 / 588 | 0 / 588 | 0 / 12 |
| fixed_xz_sized | 0 / 588 | 0 / 588 | 0 / 12 |
| fixed_zlib_sized | 0 / 588 | 0 / 588 | 0 / 12 |
| fixed_zlib_w9 | 0 / 588 | 0 / 588 | 0 / 12 |
| freq_table | 0 / 588 | 0 / 588 | 0 / 12 |

## Families (mean normalized cost)

| family | files | groups | reversals | oracle | decomposed | decomposed_size | size_table | price_only | gap_world | gap_world_scaled | fixed_zlib_sized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpython_dectest | 100 | 26 | 100 | 0.2670 | 0.2865 | 0.2797 | 0.2797 | 0.3619 | 0.3790 | 0.3755 | 0.4035 |
| django_testpy | 300 | 116 | 299 | 0.4907 | 0.4924 | 0.4927 | 0.4945 | 0.5577 | 0.6997 | 0.6311 | 1.4210 |
| go_golden | 200 | 29 | 189 | 0.6345 | 0.6380 | 0.6405 | 0.6406 | 0.8080 | 0.8813 | 0.7332 | 2.6843 |

## Calibration budget (descriptive; first k calibration files by order hash)

| files per action | decomposed | size_table | decomposed vs size_table |
|---|---:|---:|---:|
| 50 | 0.50740 | 0.50796 | +0.00056 [-0.00096, +0.00244] |
| 100 | 0.50617 | 0.50794 | +0.00177 [+0.00027, +0.00402] |
| 200 | 0.50639 | 0.50728 | +0.00089 [-0.00117, +0.00344] |
| 400 | 0.50640 | 0.50752 | +0.00113 [-0.00083, +0.00369] |
| full | 0.50662 | 0.50740 | +0.00078 [-0.00131, +0.00337] |

## Oracle winner counts by price (store, zlib_sized, zlib_w9, bz2_1, xz_sized, xz_4k)

| price | counts |
|---|---:|
| 0.0 | [12, 439, 8, 25, 113, 3] |
| 0.005 | [12, 434, 13, 24, 103, 14] |
| 0.05 | [12, 434, 14, 22, 104, 14] |
| 0.5 | [15, 433, 15, 1, 116, 20] |
| 5.0 | [44, 424, 36, 0, 19, 77] |
| 50.0 | [191, 199, 184, 0, 0, 26] |
| 500.0 | [414, 0, 186, 0, 0, 0] |

Gates: oracle_not_worse=True, prices_disjoint=True, reversal_files_exist=True, store_costs_one=True

