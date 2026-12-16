# Equal training data, different estimators

The primary empirical table used **exactly the same** 538 anchor and uniform-alternative outcomes as the frozen size vector. No new practice compression, test refitting or target calibration. Each compares both rivals to the same anchor; `table` estimates mean improvement separately per size bucket, using a global mean for an unobserved cell. The table won slightly. Its advantage on Go source was 2,778 bytes on a total over 5.6 million packed bytes. That advantage is not a strong practical argument against using the generic writer where convenient. Neither estimator universally minimizes bytes or latency.

[Protocol](../../../codec_transfer/PROTOCOL.md) · [original evidence](../2026-12-16-lossless-tool-routing/summary.md) · [Go decision records](rows.json.gz) · [results](result.json) · [lookup estimates](tables.json). Registered `df9fed4`, measured `9afa8d5430e4d2a4e120d0432cea41151cba6a18`. Go 1.23.4, no source execution, content digests disjoint including earlier training. Original size vector matched bit for bit. Choice digest `b38e1429336060d325a9f17bd5f026a675233e34bac4f9aa80f231fbcf2994e0`. All 10,641 evaluation round trips succeeded. Receipts and all paired intervals independently checked. `lab.codec_transfer.run.compare` replays the decompressed rows. For a fresh run execute `lab/codec_transfer/execute.sh` with the same base directory populated by the original four stages and the pinned Go source, `smoke` then `trial` at the measured revision.

`size` is the transferred linear preference reader with both smooth and binned length. `binonly` keeps only intercept and size indicators. `runner` retains the size representation but its rival was selected by calibration instead of uniformly. `sign` discards magnitude. `global` has no length, `binned` uses calibration alone. `oracle` is hindsight. Savings are positive if the reader beats its comparator. Intervals resample packages, not independent training streams. On Go tests the uniform design reduced average encoded fraction versus runner-up but **used 31,488 more total bytes**. These metrics weight large files differently.

## source · 2414 files in 299 packages

| Method | Best | Packed bytes | Mean packed / raw |
|---|---:|---:|---:|
| binned | 1971/2414 | 5,678,154 | 44.1674% |
| binonly | 2020/2414 | 5,667,735 | 44.1572% |
| bz2 | 354/2414 | 5,749,818 | 49.2891% |
| global | 1726/2414 | 5,918,770 | 44.4614% |
| oracle | 2414/2414 | 5,523,240 | 44.0216% |
| runner | 1228/2414 | 5,653,107 | 44.9976% |
| sign | 1949/2414 | 5,609,738 | 44.1960% |
| size | 2029/2414 | 5,611,890 | 44.1597% |
| table | 2022/2414 | 5,609,112 | 44.1465% |
| xz | 340/2414 | 5,727,254 | 51.2351% |
| zlib | 1726/2414 | 5,918,770 | 44.4614% |

| Size vs comparator | Saving pp [95% interval] | Bytes saved | Smaller / larger / tied |
|---|---:|---:|---:|
| binned | +0.0078 [-0.0179, +0.0299] | +66,264 | 114 / 76 / 2224 |
| binonly | -0.0025 [-0.0173, +0.0134] | +55,845 | 35 / 46 / 2333 |
| bz2 | +5.1295 [+4.2946, +6.0104] | +137,928 | 1880 / 140 / 394 |
| global | +0.3017 [+0.1934, +0.4369] | +306,880 | 541 / 92 / 1781 |
| oracle | -0.1381 [-0.1833, -0.0976] | -88,650 | 0 / 385 / 2029 |
| runner | +0.8379 [+0.6926, +0.9830] | +41,217 | 1042 / 240 / 1132 |
| sign | +0.0363 [+0.0116, +0.0586] | -2,152 | 257 / 159 / 1998 |
| table | -0.0132 [-0.0244, -0.0023] | -2,778 | 30 / 46 / 2338 |
| xz | +7.0755 [+5.7565, +8.6071] | +115,364 | 1930 / 240 / 244 |
| zlib | +0.3017 [+0.1934, +0.4369] | +306,880 | 541 / 92 / 1781 |

## tests · 1133 files in 227 packages

| Method | Best | Packed bytes | Mean packed / raw |
|---|---:|---:|---:|
| binned | 928/1133 | 2,870,373 | 39.0565% |
| binonly | 891/1133 | 2,891,317 | 39.0953% |
| bz2 | 23/1133 | 2,978,395 | 43.5359% |
| global | 853/1133 | 2,923,319 | 39.1574% |
| oracle | 1133/1133 | 2,797,970 | 38.8864% |
| runner | 545/1133 | 2,842,279 | 40.0800% |
| sign | 912/1133 | 2,858,306 | 39.1559% |
| size | 887/1133 | 2,873,767 | 39.1390% |
| table | 893/1133 | 2,868,379 | 39.0854% |
| xz | 259/1133 | 2,867,165 | 43.5273% |
| zlib | 853/1133 | 2,923,319 | 39.1574% |

| Size vs comparator | Saving pp [95% interval] | Bytes saved | Smaller / larger / tied |
|---|---:|---:|---:|
| binned | -0.0825 [-0.1062, -0.0595] | -3,394 | 11 / 85 / 1037 |
| binonly | -0.0437 [-0.0620, -0.0236] | +17,550 | 5 / 42 / 1086 |
| bz2 | +4.3970 [+4.0850, +4.6962] | +104,628 | 907 / 11 / 215 |
| global | +0.0184 [-0.0161, +0.0567] | +49,552 | 180 / 137 / 816 |
| oracle | -0.2525 [-0.3155, -0.2020] | -75,797 | 0 / 246 / 887 |
| runner | +0.9410 [+0.8082, +1.0658] | -31,488 | 527 / 215 / 391 |
| sign | +0.0169 [-0.0280, +0.0582] | -15,461 | 106 / 108 / 919 |
| table | -0.0536 [-0.0706, -0.0374] | -5,388 | 1 / 42 / 1090 |
| xz | +4.3883 [+3.8628, +4.8939] | -6,602 | 814 / 215 / 104 |
| zlib | +0.0184 [-0.0161, +0.0567] | +49,552 | 180 / 137 / 816 |
