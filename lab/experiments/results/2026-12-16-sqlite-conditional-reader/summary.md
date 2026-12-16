# Changing the fraction of rows returned

[Question](../../refuted/2026-12-16-sqlite-conditional-reader.md) · [protocol](../../../query_voice/PROTOCOL.md) · [tasks](tasks.json) · [paired results](result.json) · [practice](feedback.npz) · [observed costs](cost.npz) · [receipts](receipts/). Precommit `2f488de`; measured `e73dedb` with [input locks](../../../query_voice/lock.json). First exposure to the main workload followed successful CPU and 9B smoke. 32 streams, 24 matched and 24 separate training worlds each, 24 test pairs each, 315 verified strict reversals, 448 stable winners, five pairs with a tied task. The two renderings are **the same** 1,536 decisions, not independent studies. SQLite 3.45.1 counters represent instructions in units of 100, not elapsed time or disk costs. Labeled plans compare forced scan or forced index including one build, not an optimizer. All answers matched Python. Empirical cost is unweighted mean per-case fractional excess over best; total ticks is a different measure. Oracle 756,723 ticks, fixed proxy 756,726 (mean excess below 0.005%, not literally zero). No evidence the proposed model should replace this simple heuristic.

Label-averaged readouts combine label exchanges on identical prompts. `native` averages signed native responses; `first` is single-order native. `raw` is layer 15, `one` first view only, `early` layer 7, `late` 23, `head` pre-vocabulary. `contrast` adds three times the centered loss, `shuffled` uses false pairings, `independent` uses separate workloads, `ordinary` matches the same observations as contrast. `exact` uses log row count, repeats, matching percentage and their repeats × fraction term; `additive` drops that term. Standard translated field R² 0.955/0.993/0.991/0.939; alternate −23.79/−1.85/−2.38/−3.03. Secondary comparisons unadjusted. Effects below count changes in paired success, not individual queries. Stream bootstrap conditional on one host and source cohort. Paid resources shared with the [single-view test](../2026-12-16-single-pass-plan-patch/summary.md).

## Audit

[Pregrade chain seals](both.sha), [model capture](capture-seal.json), [cost](resource.json). Frozen Qwen3.5-9B one L40S. 256 smoke prompts twice; 11,264 trial calls (1,365,064 tokens in 704 batches); 194.60 s main forward window, peak allocation 17.28 GiB. 91.96% GPU in 103 phase samples; 38.83% in 259 trace samples including startup, not full rental utilization. The large archive took additional export time. VM gone after 780.626 s running, ~$0.507. Local full tensor archive `ignored/experiment-artifacts/query-e73dedb/results.tar`, SHA in the ledger. Main run checkout `e73dedb`, patch checkout `73edc7a`, interleaved via `lab/query_patch/execute.sh`. Auditor reconstructed independent table inserts and results for 6,144 plans, 46 spot checks at single-instruction resolution (zero winner changes, max difference 219 opcodes for the indexed alternative), and separate QR refit for every raw contrast model (worst coefficient error 1.96e−14). Replay `lab.query_voice.score.evaluate` from the two `.npz` score banks and first two columns of `cost.npz` observations. Do not treat the reworded text as changing just one token: order, position of quantities, label ordering and paraphrase all change together.

## Reworded descriptions

| Arm | Both /315 | Optimal /1,536 | Mean excess | Index | False switch /448 | Total ticks |
|---|---:|---:|---:|---:|---:|---:|
| `proxy` | 314 | 1533 | 0.00% | 860 | 2 | 756,726 |
| `exact.contrast` | 305 | 1499 | 0.09% | 897 | 23 | 757,009 |
| `exact.shuffled` | 304 | 1498 | 0.09% | 903 | 23 | 757,033 |
| `exact.ordinary` | 296 | 1479 | 0.19% | 920 | 34 | 757,536 |
| `exact.independent` | 291 | 1467 | 0.24% | 928 | 37 | 757,676 |
| `additive.shuffled` | 238 | 1377 | 0.78% | 1000 | 57 | 762,207 |
| `additive.contrast` | 236 | 1374 | 0.82% | 1007 | 60 | 762,587 |
| `additive.ordinary` | 233 | 1371 | 0.83% | 1012 | 58 | 762,914 |
| `additive.independent` | 225 | 1368 | 0.85% | 1018 | 55 | 762,827 |
| `frequency` | 242 | 1215 | 2.35% | 769 | 152 | 773,265 |
| `queries` | 0 | 1101 | 4.24% | 1018 | 0 | 785,982 |
| `late.ordinary` | 5 | 890 | 7.57% | 1503 | 4 | 803,762 |
| `index` | 0 | 867 | 7.96% | 1536 | 0 | 805,659 |
| `late.independent` | 5 | 868 | 8.11% | 1497 | 6 | 806,099 |
| `late.contrast` | 1 | 866 | 8.32% | 1449 | 3 | 808,686 |
| `late.shuffled` | 3 | 873 | 8.35% | 1409 | 4 | 808,154 |
| `head.independent` | 17 | 898 | 8.72% | 1397 | 9 | 808,812 |
| `head.ordinary` | 13 | 881 | 8.80% | 1422 | 11 | 808,541 |
| `head.shuffled` | 17 | 888 | 9.23% | 1375 | 15 | 809,220 |
| `head.contrast` | 11 | 873 | 9.62% | 1382 | 8 | 811,287 |
| `one.independent` | 3 | 803 | 14.47% | 1093 | 8 | 832,996 |
| `raw.independent` | 5 | 785 | 16.68% | 945 | 5 | 843,817 |
| `early.independent` | 13 | 812 | 17.59% | 663 | 19 | 850,564 |
| `one.ordinary` | 21 | 810 | 17.59% | 615 | 23 | 850,608 |
| `one.contrast` | 18 | 804 | 18.03% | 645 | 13 | 853,718 |
| `one.shuffled` | 7 | 789 | 18.13% | 668 | 10 | 852,924 |
| `raw.shuffled` | 1 | 761 | 20.33% | 542 | 9 | 862,458 |
| `raw.ordinary` | 7 | 771 | 20.77% | 520 | 3 | 862,972 |
| `sham.shuffled` | 2 | 749 | 20.97% | 536 | 11 | 866,243 |
| `raw.contrast` | 6 | 748 | 21.52% | 501 | 10 | 866,347 |
| `early.shuffled` | 14 | 778 | 21.74% | 361 | 8 | 870,616 |
| `sham.independent` | 3 | 747 | 21.78% | 647 | 3 | 866,190 |
| `sham.ordinary` | 6 | 728 | 21.78% | 501 | 3 | 870,320 |
| `early.ordinary` | 19 | 775 | 22.13% | 318 | 11 | 872,942 |
| `random.ordinary` | 5 | 759 | 22.23% | 413 | 13 | 872,378 |
| `random.shuffled` | 0 | 723 | 22.57% | 468 | 5 | 875,029 |
| `sham.contrast` | 2 | 698 | 22.79% | 505 | 7 | 873,359 |
| `early.contrast` | 14 | 760 | 22.89% | 329 | 7 | 875,168 |
| `random.contrast` | 2 | 710 | 24.27% | 299 | 5 | 880,892 |
| `random.independent` | 0 | 688 | 27.04% | 144 | 0 | 894,245 |
| `native` | 1 | 676 | 28.75% | 2 | 1 | 903,311 |
| `first` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |
| `scan` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |
| `translated.contrast` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |
| `translated.independent` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |
| `translated.ordinary` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |
| `translated.shuffled` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |

| Contrast | Both-correct difference [95%], pp | Improved / worsened | Streams up / down |
|---|---:|---:|---:|
| `additive.contrast-additive.ordinary` | +0.95 [-1.71, +3.64] | 8 / 5 | 6 / 4 |
| `early.contrast-early.ordinary` | -1.59 [-5.30, +1.83] | 4 / 9 | 1 / 3 |
| `exact.contrast-exact.ordinary` | +2.86 [+1.24, +4.79] | 10 / 1 | 8 / 0 |
| `head.contrast-head.ordinary` | -0.63 [-4.94, +3.20] | 7 / 9 | 3 / 3 |
| `late.contrast-late.ordinary` | -1.27 [-4.20, +0.65] | 1 / 5 | 1 / 2 |
| `raw.contrast-exact.contrast` | -94.92 [-97.67, -91.06] | 1 / 300 | 0 / 32 |
| `raw.contrast-native` | +1.59 [-0.60, +4.68] | 6 / 1 | 3 / 1 |
| `raw.contrast-one.contrast` | -3.81 [-11.04, +2.19] | 6 / 18 | 3 / 4 |
| `raw.contrast-proxy` | -97.78 [-99.70, -94.70] | 0 / 308 | 0 / 32 |
| `raw.contrast-raw.ordinary` | -0.32 [-4.75, +3.67] | 5 / 6 | 2 / 2 |
| `raw.contrast-raw.shuffled` | +1.59 [-0.60, +4.68] | 6 / 1 | 3 / 1 |
| `raw.ordinary-raw.independent` | +0.63 [-3.56, +5.81] | 7 / 5 | 2 / 2 |
| `translated.contrast-exact.contrast` | -96.83 [-98.44, -95.03] | 0 / 305 | 0 / 32 |
| `translated.contrast-native` | -0.32 [-1.01, +0.00] | 0 / 1 | 0 / 1 |
| `translated.contrast-random.contrast` | -0.63 [-1.59, +0.00] | 0 / 2 | 0 / 2 |
| `translated.contrast-raw.contrast` | -1.90 [-4.92, +0.00] | 0 / 6 | 0 / 3 |
| `translated.contrast-sham.contrast` | -0.63 [-1.60, +0.00] | 0 / 2 | 0 / 2 |
| `translated.contrast-translated.ordinary` | +0.00 [+0.00, +0.00] | 0 / 0 | 0 / 0 |

## Standard descriptions

| Arm | Both /315 | Optimal /1,536 | Mean excess | Index | False switch /448 | Total ticks |
|---|---:|---:|---:|---:|---:|---:|
| `proxy` | 314 | 1533 | 0.00% | 860 | 2 | 756,726 |
| `exact.contrast` | 305 | 1499 | 0.09% | 897 | 23 | 757,009 |
| `exact.shuffled` | 304 | 1498 | 0.09% | 903 | 23 | 757,033 |
| `exact.ordinary` | 296 | 1479 | 0.19% | 920 | 34 | 757,536 |
| `exact.independent` | 291 | 1467 | 0.24% | 928 | 37 | 757,676 |
| `translated.contrast` | 241 | 1384 | 0.68% | 969 | 64 | 761,877 |
| `translated.shuffled` | 243 | 1384 | 0.70% | 968 | 61 | 761,582 |
| `translated.independent` | 248 | 1385 | 0.70% | 978 | 63 | 761,108 |
| `translated.ordinary` | 243 | 1385 | 0.70% | 979 | 61 | 761,600 |
| `additive.shuffled` | 238 | 1377 | 0.78% | 1000 | 57 | 762,207 |
| `additive.contrast` | 236 | 1374 | 0.82% | 1007 | 60 | 762,587 |
| `additive.ordinary` | 233 | 1371 | 0.83% | 1012 | 58 | 762,914 |
| `additive.independent` | 225 | 1368 | 0.85% | 1018 | 55 | 762,827 |
| `late.shuffled` | 222 | 1332 | 1.08% | 1009 | 78 | 764,737 |
| `late.ordinary` | 221 | 1330 | 1.12% | 1017 | 75 | 765,101 |
| `late.contrast` | 222 | 1331 | 1.13% | 1002 | 73 | 764,754 |
| `late.independent` | 193 | 1316 | 1.19% | 1038 | 67 | 766,212 |
| `head.contrast` | 201 | 1291 | 1.60% | 1040 | 86 | 766,815 |
| `head.independent` | 184 | 1278 | 1.61% | 1077 | 82 | 767,984 |
| `head.shuffled` | 197 | 1290 | 1.62% | 1037 | 85 | 767,128 |
| `head.ordinary` | 198 | 1290 | 1.63% | 1041 | 84 | 767,279 |
| `raw.independent` | 147 | 1249 | 1.65% | 1092 | 66 | 771,680 |
| `raw.shuffled` | 172 | 1268 | 1.71% | 1058 | 67 | 770,803 |
| `raw.contrast` | 177 | 1274 | 1.73% | 1050 | 62 | 770,504 |
| `raw.ordinary` | 169 | 1266 | 1.74% | 1068 | 67 | 771,067 |
| `early.shuffled` | 150 | 1259 | 1.74% | 1081 | 57 | 771,129 |
| `early.contrast` | 160 | 1268 | 1.77% | 1066 | 58 | 770,824 |
| `early.independent` | 141 | 1244 | 1.86% | 1084 | 65 | 772,976 |
| `early.ordinary` | 150 | 1259 | 1.88% | 1083 | 55 | 771,722 |
| `one.independent` | 133 | 1225 | 1.97% | 1126 | 63 | 774,464 |
| `one.shuffled` | 157 | 1243 | 2.00% | 1091 | 76 | 773,006 |
| `one.contrast` | 155 | 1237 | 2.04% | 1087 | 80 | 773,004 |
| `one.ordinary` | 153 | 1236 | 2.06% | 1102 | 77 | 773,476 |
| `frequency` | 242 | 1215 | 2.35% | 769 | 152 | 773,265 |
| `queries` | 0 | 1101 | 4.24% | 1018 | 0 | 785,982 |
| `native` | 115 | 1037 | 7.03% | 1010 | 119 | 796,649 |
| `index` | 0 | 867 | 7.96% | 1536 | 0 | 805,659 |
| `random.independent` | 53 | 929 | 9.19% | 1175 | 107 | 812,063 |
| `random.ordinary` | 47 | 918 | 9.92% | 1203 | 107 | 814,399 |
| `random.shuffled` | 49 | 924 | 9.96% | 1179 | 110 | 814,567 |
| `random.contrast` | 53 | 909 | 10.10% | 1200 | 105 | 816,787 |
| `sham.ordinary` | 31 | 849 | 11.29% | 1313 | 89 | 818,534 |
| `sham.independent` | 27 | 826 | 11.64% | 1320 | 85 | 821,777 |
| `sham.contrast` | 42 | 838 | 12.15% | 1259 | 103 | 821,238 |
| `sham.shuffled` | 51 | 857 | 12.31% | 1236 | 110 | 822,193 |
| `first` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |
| `scan` | 0 | 674 | 28.79% | 0 | 0 | 903,500 |

| Contrast | Both-correct difference [95%], pp | Improved / worsened | Streams up / down |
|---|---:|---:|---:|
| `additive.contrast-additive.ordinary` | +0.95 [-1.71, +3.64] | 8 / 5 | 6 / 4 |
| `early.contrast-early.ordinary` | +3.17 [+0.32, +6.04] | 15 / 5 | 11 / 4 |
| `exact.contrast-exact.ordinary` | +2.86 [+1.24, +4.79] | 10 / 1 | 8 / 0 |
| `head.contrast-head.ordinary` | +0.95 [-1.92, +3.68] | 10 / 7 | 7 / 5 |
| `late.contrast-late.ordinary` | +0.32 [-2.30, +2.86] | 10 / 9 | 5 / 3 |
| `raw.contrast-exact.contrast` | -40.63 [-45.91, -34.94] | 4 / 132 | 1 / 30 |
| `raw.contrast-native` | +19.68 [+12.54, +27.33] | 106 / 44 | 26 / 5 |
| `raw.contrast-one.contrast` | +6.98 [+1.62, +12.38] | 40 / 18 | 21 / 8 |
| `raw.contrast-proxy` | -43.49 [-48.53, -38.11] | 0 / 137 | 0 / 31 |
| `raw.contrast-raw.ordinary` | +2.54 [+0.00, +5.18] | 12 / 4 | 9 / 3 |
| `raw.contrast-raw.shuffled` | +1.59 [-0.32, +3.70] | 7 / 2 | 6 / 2 |
| `raw.ordinary-raw.independent` | +6.98 [+0.31, +13.85] | 60 / 38 | 17 / 8 |
| `translated.contrast-exact.contrast` | -20.32 [-25.00, -15.88] | 1 / 65 | 0 / 30 |
| `translated.contrast-native` | +40.00 [+32.01, +47.70] | 152 / 26 | 30 / 1 |
| `translated.contrast-random.contrast` | +59.68 [+52.90, +66.01] | 201 / 13 | 32 / 0 |
| `translated.contrast-raw.contrast` | +20.32 [+12.89, +27.19] | 90 / 26 | 24 / 4 |
| `translated.contrast-sham.contrast` | +63.17 [+56.96, +69.45] | 204 / 5 | 32 / 0 |
| `translated.contrast-translated.ordinary` | -0.63 [-3.38, +2.19] | 6 / 8 | 5 / 6 |
