# No target feedback on Django

All selections for both projects were signed by the same digest before **any** test encoding: `cabb5937fc45710d46889a780e0cd3e0a5c8062dee981f9e5afc01194a461501`. The primary on Django source was inconclusive. That does not erase the positive comparison against a fixed choice: the content model saved 55,378 bytes relative to always using zlib, but **lost 470 bytes** versus the stronger length table. The trained size-only vector saved 60,953 bytes over zlib and 5,105 over the table on source. It was a secondary analysis here. The matched-outcome Go study is separate.

[Protocol](../../../codec_choice/PROTOCOL.md) · [per-file choices](rows.json.gz) · [statistics](result.json) · [shared calibration, checks, timings and method definitions](../2026-12-16-lossless-tool-routing/summary.md). Django 5.1.4 PyPI sdist, BSD-3-Clause, digest in protocol. Frozen `ee3980b890118e8d8839aaac8ffd9009dc91cba8`. No Django outcomes trained or selected any policy. Excluded exact duplicates, not near duplicates. Report positive for fewer bytes. Whole groups resampled, not exchangeable individual files. The `primary` field here is specifically the precommitted Python contrast `content_minus_binned`, replacing the default docs primary in the shared scorer. `diagnostic` is stored in `reversals.json.gz`.

## docs · 604 files in 28 groups

| Method | Smallest, ties included | Mean packed / raw | Total bytes | zlib / bz2 / xz |
|---|---:|---:|---:|---:|
| fixed | 434/604 | 43.8536% | 1,899,501 | 604 / 0 / 0 |
| binned | 481/604 | 43.5415% | 1,816,606 | 429 / 66 / 109 |
| action | 434/604 | 43.8536% | 1,899,501 | 604 / 0 / 0 |
| size | 523/604 | 43.4546% | 1,786,007 | 427 / 121 / 56 |
| content | 521/604 | 43.4876% | 1,790,764 | 487 / 107 / 10 |
| runner | 407/604 | 43.6745% | 1,831,698 | 425 / 0 / 179 |
| inverted | 11/604 | 50.4703% | 1,906,340 | 56 / 5 / 543 |
| always_zlib | 434/604 | 43.8536% | 1,899,501 | 604 / 0 / 0 |
| always_bz2 | 156/604 | 47.7291% | 1,807,445 | 0 / 604 / 0 |
| always_xz | 14/604 | 50.3452% | 1,866,832 | 0 / 0 / 604 |
| oracle | 604/604 | 43.3394% | 1,777,837 | 434 / 156 / 14 |

| A vs B | Mean saving in pp [95% interval] | Bytes saved | Smaller / larger / tied |
|---|---:|---:|---:|
| content vs action | +0.3660 [+0.2365, +0.7754] | +108,737 | 101 / 15 / 488 |
| content vs always_zlib | +0.3660 [+0.2365, +0.7754] | +108,737 | 101 / 15 / 488 |
| content vs binned | +0.0539 [+0.0004, +0.1560] | +25,842 | 88 / 44 / 472 |
| content vs fixed | +0.3660 [+0.2365, +0.7754] | +108,737 | 101 / 15 / 488 |
| content vs inverted | +6.9827 [+2.8919, +8.7874] | +115,576 | 558 / 45 / 1 |
| content vs oracle | -0.1482 [-0.3695, -0.0763] | -12,927 | 0 / 83 / 521 |
| content vs runner | +0.1869 [+0.1021, +0.4423] | +40,934 | 132 / 37 / 435 |
| content vs size | -0.0330 [-0.1296, +0.0044] | -4,757 | 45 / 50 / 509 |
| size vs binned | +0.0869 [+0.0552, +0.1942] | +30,599 | 50 / 5 / 549 |
| size vs fixed | +0.3991 [+0.2570, +0.8233] | +113,494 | 139 / 37 / 428 |

Unique-winner diagnostic, both matched files routed correctly (pairs overlap across codec combinations):

| Winners | Matched | Global preference | Size | Content | Binned |
|---|---:|---:|---:|---:|---:|
| bz2_vs_xz | 14 | 0 | 2 | 3 | 3 |
| zlib_vs_bz2 | 156 | 0 | 98 | 88 | 57 |
| zlib_vs_xz | 14 | 0 | 5 | 3 | 7 |

## python · 725 files in 50 groups

| Method | Smallest, ties included | Mean packed / raw | Total bytes | zlib / bz2 / xz |
|---|---:|---:|---:|---:|
| fixed | 549/725 | 36.8026% | 1,448,566 | 725 / 0 / 0 |
| binned | 603/725 | 36.6440% | 1,392,718 | 529 / 78 / 118 |
| action | 549/725 | 36.8026% | 1,448,566 | 725 / 0 / 0 |
| size | 621/725 | 36.6244% | 1,387,613 | 529 / 123 / 73 |
| content | 585/725 | 36.6662% | 1,393,188 | 537 / 98 / 90 |
| runner | 333/725 | 37.4951% | 1,430,934 | 308 / 0 / 417 |
| inverted | 37/725 | 42.9048% | 1,484,933 | 141 / 97 / 487 |
| always_zlib | 549/725 | 36.8026% | 1,448,566 | 725 / 0 / 0 |
| always_bz2 | 151/725 | 41.0679% | 1,419,144 | 0 / 725 / 0 |
| always_xz | 28/725 | 42.8436% | 1,455,369 | 0 / 0 / 725 |
| oracle | 725/725 | 36.5377% | 1,380,168 | 549 / 151 / 25 |

| A vs B | Mean saving in pp [95% interval] | Bytes saved | Smaller / larger / tied |
|---|---:|---:|---:|
| content vs action | +0.1364 [+0.0579, +0.2477] | +55,378 | 124 / 64 / 537 |
| content vs always_zlib | +0.1364 [+0.0579, +0.2477] | +55,378 | 124 / 64 / 537 |
| content vs binned | -0.0222 [-0.0487, +0.0100] | -470 | 52 / 74 / 599 |
| content vs fixed | +0.1364 [+0.0579, +0.2477] | +55,378 | 124 / 64 / 537 |
| content vs inverted | +6.2386 [+5.2518, +7.3624] | +91,745 | 654 / 70 / 1 |
| content vs oracle | -0.1285 [-0.1730, -0.0892] | -13,020 | 0 / 140 / 585 |
| content vs runner | +0.8290 [+0.5206, +1.3023] | +37,746 | 291 / 35 / 399 |
| content vs size | -0.0418 [-0.0659, -0.0172] | -5,575 | 34 / 77 / 614 |
| size vs binned | +0.0196 [+0.0051, +0.0411] | +5,105 | 30 / 15 / 680 |
| size vs fixed | +0.1782 [+0.0932, +0.2975] | +60,953 | 133 / 62 / 530 |

Unique-winner diagnostic, both matched files routed correctly (pairs overlap across codec combinations):

| Winners | Matched | Global preference | Size | Content | Binned |
|---|---:|---:|---:|---:|---:|
| bz2_vs_xz | 25 | 0 | 10 | 6 | 11 |
| zlib_vs_bz2 | 150 | 0 | 86 | 64 | 65 |
| zlib_vs_xz | 25 | 0 | 14 | 8 | 17 |
