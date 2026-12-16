files 50 units 7 reversal files 46

| policy | mean normalized cost | regression world | optimal pairs |
|---|---:|---:|---:|
| oracle | 0.58069 | 0.46472 |  |
| decomposed_perm | 0.58288 | 0.46528 | 207 |
| decomposed | 0.58291 | 0.46538 | 206 |
| decomposed_size | 0.58292 | 0.46528 | 206 |
| size_table | 0.58877 | 0.46528 | 200 |
| gap_world | 0.66092 | 0.46761 | 113 |
| price_only | 0.87637 | 0.46528 | 173 |
| fixed_zlib_sized | 0.88539 | 0.46528 | 160 |
| freq_table | 0.88539 | 0.46528 | 160 |
| fixed_zlib_w9 | 0.89850 | 0.49502 | 98 |
| fixed_store | 1.00000 | 1.00000 | 43 |
| fixed_xz_4k | 2.43191 | 0.60348 | 0 |
| fixed_xz_sized | 2.43349 | 0.60326 | 3 |
| fixed_bz2_1 | 23.26494 | 0.56471 | 0 |

| treatment vs control | saving [95% group interval] | wins / losses / ties |
|---|---:|---:|
| decomposed vs size_table | +0.00585 [+0.00000, +0.01378] | 11 / 5 / 234 |
| decomposed vs price_only | +0.29346 [+0.19243, +0.55494] | 37 / 4 / 209 |
| decomposed vs freq_table | +0.30248 [+0.21101, +0.55804] | 53 / 4 / 193 |
| decomposed vs decomposed_perm | -0.00003 [-0.00004, +0.00000] | 1 / 2 / 247 |
| decomposed vs decomposed_size | +0.00001 [+0.00000, +0.00001] | 2 / 2 / 246 |
| decomposed vs gap_world | +0.07801 [+0.06200, +0.12542] | 129 / 18 / 103 |
| decomposed vs fixed_zlib_sized | +0.30248 [+0.21101, +0.55804] | 53 / 4 / 193 |
| gap_world vs size_table | -0.07216 [-0.12300, -0.05754] | 24 / 126 / 100 |
| size_table vs price_only | +0.28761 [+0.19243, +0.54477] | 40 / 13 / 197 |
| size_table vs freq_table | +0.29663 [+0.21101, +0.54961] | 53 / 13 / 184 |
