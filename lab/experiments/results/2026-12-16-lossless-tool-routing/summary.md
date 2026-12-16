# Lossless routing on CPython

The size-only reader beat the content reader on the primary per-file objective. The weights are the existing generic `GapStore` on engineered features, **not** hidden language-model states. No file name, package identity, content hash or outcome is an input. The size reader has 51 FP64 coefficients (408 bytes excluding metadata); the content reader has 93. The learner sees only the permitted two outcomes per practice file. It uses no stored reference file or compression trial when ranking. No retention experiment or live application to private work.

[Protocol](../../../codec_choice/PROTOCOL.md) · [decision records](rows.json.gz) · [estimates](result.json) · [paired diagnostic](reversals.json.gz) · [readers](readers/) · [assignments](assignments.json.gz) · [choice receipt](choose-receipt.json). Registered `e2b9d6d`, paired project `2428263`, shared execution `ee3980b890118e8d8839aaac8ffd9009dc91cba8`. 666 unique practice-source files from the public release: 128 calibration × three methods, 538 practice × two per policy. Calibration chose zlib globally, then a frozen order per size bucket. Across study arms, 1,338 distinct practice compressions after shared choices were merged. All train/audit byte digests disjoint. No compressed or raw source texts distributed here, only numeric outcomes, roles and identifiers.

On 956 CPython test files plus 503 CPython docs and [1,329 Django files](../2026-12-16-unseen-project-routing/summary.md), the size reader saved 699,332 bytes versus zlib (9,975,149 vs 10,674,481). It chose a smallest payload 2,209/2,788 times. Descriptive pooling only. The content reader cost 2.57 CPU seconds in aggregate to featurize and choose, compared with 2.79, 3.99 and 19.20 CPU seconds just to encode all files with zlib, bzip2 and xz respectively. This is a byte objective, **not** evidence of a faster compressor. A smaller choice can be slower. All 8,364 test encodings decoded exactly. The observer called every tool after freezing for measurement, not at inference.

`action` is just an intercept per codec. `size` includes smooth and binned log length. `content` additionally reads at most 4,096 bytes. `runner` uses the same content representation but tries the strongest calibrated alternative to the global default in each bucket. `inverted` negates preferences. `binned` is the 128-file lookup, not a matched practice comparison. Always-encoder rows and hindsight minimum include the same one-byte tag as every other policy. For paired savings, positive means fewer bytes for A. Intervals resample whole groups, 10,000 draws; only docs versus size is primary. Selection of file families is a sensitivity analysis, not an independent sample of projects.

From the project root use the pinned archives and `bash lab/codec_choice/execute.sh /absolute/corpus-root smoke`, then `trial` in a clean checkout. For replay use `lab.codec_choice.stats.compare` on decompressed rows, with `diagnostic` stored separately. Independent grouped-count bootstrap and receipt checks reproduced the results. Local detailed archive `ignored/experiment-artifacts/codec-ee3980b/`.

## docs · 503 files in 283 groups

| Method | Smallest, ties included | Mean packed / raw | Total bytes | zlib / bz2 / xz |
|---|---:|---:|---:|---:|
| fixed | 238/503 | 36.0757% | 3,414,521 | 503 / 0 / 0 |
| binned | 339/503 | 35.3311% | 3,198,548 | 231 / 120 / 152 |
| action | 238/503 | 36.0757% | 3,414,521 | 503 / 0 / 0 |
| size | 412/503 | 35.1402% | 3,125,637 | 225 / 213 / 65 |
| content | 397/503 | 35.1975% | 3,136,232 | 287 / 189 / 27 |
| runner | 209/503 | 35.5883% | 3,218,373 | 201 / 1 / 301 |
| inverted | 28/503 | 38.9854% | 3,369,865 | 124 / 9 / 370 |
| always_zlib | 238/503 | 36.0757% | 3,414,521 | 503 / 0 / 0 |
| always_bz2 | 234/503 | 37.0935% | 3,138,552 | 0 / 503 / 0 |
| always_xz | 32/503 | 38.6072% | 3,235,555 | 0 / 0 / 503 |
| oracle | 503/503 | 35.0353% | 3,118,009 | 238 / 233 / 32 |

| A vs B | Mean saving in pp [95% interval] | Bytes saved | Smaller / larger / tied |
|---|---:|---:|---:|
| content vs action | +0.8782 [+0.6423, +1.2111] | +278,289 | 197 / 19 / 287 |
| content vs always_zlib | +0.8782 [+0.6423, +1.2111] | +278,289 | 197 / 19 / 287 |
| content vs binned | +0.1336 [+0.0732, +0.2022] | +62,316 | 113 / 58 / 332 |
| content vs fixed | +0.8782 [+0.6423, +1.2111] | +278,289 | 197 / 19 / 287 |
| content vs inverted | +3.7879 [+3.2716, +4.3735] | +233,633 | 442 / 60 / 1 |
| content vs oracle | -0.1622 [-0.2242, -0.1124] | -18,223 | 0 / 106 / 397 |
| content vs runner | +0.3907 [+0.3008, +0.4789] | +82,141 | 225 / 51 / 227 |
| content vs size | -0.0573 [-0.1086, -0.0124] | -10,595 | 45 / 70 / 388 |
| size vs binned | +0.1909 [+0.1295, +0.2567] | +72,911 | 82 / 11 / 410 |
| size vs fixed | +0.9355 [+0.6898, +1.2665] | +288,884 | 244 / 33 / 226 |

Unique-winner diagnostic, both matched files routed correctly (pairs overlap across codec combinations):

| Winners | Matched | Global preference | Size | Content | Binned |
|---|---:|---:|---:|---:|---:|
| bz2_vs_xz | 32 | 0 | 11 | 2 | 7 |
| zlib_vs_bz2 | 233 | 0 | 161 | 155 | 91 |
| zlib_vs_xz | 32 | 0 | 14 | 4 | 14 |

## python · 956 files in 486 groups

| Method | Smallest, ties included | Mean packed / raw | Total bytes | zlib / bz2 / xz |
|---|---:|---:|---:|---:|
| fixed | 618/956 | 32.3568% | 3,911,893 | 956 / 0 / 0 |
| binned | 652/956 | 32.1866% | 3,791,618 | 548 / 176 / 232 |
| action | 618/956 | 32.3568% | 3,911,893 | 956 / 0 / 0 |
| size | 653/956 | 32.1557% | 3,675,892 | 521 / 315 / 120 |
| content | 600/956 | 32.2184% | 3,675,212 | 456 / 157 / 343 |
| runner | 492/956 | 32.4852% | 3,680,159 | 302 / 8 / 646 |
| inverted | 147/956 | 39.3607% | 3,943,665 | 441 / 105 / 410 |
| always_zlib | 618/956 | 32.3568% | 3,911,893 | 956 / 0 / 0 |
| always_bz2 | 155/956 | 36.5027% | 3,721,417 | 0 / 956 / 0 |
| always_xz | 188/956 | 39.0937% | 3,705,080 | 0 / 0 / 956 |
| oracle | 956/956 | 31.9956% | 3,630,729 | 618 / 154 / 184 |

| A vs B | Mean saving in pp [95% interval] | Bytes saved | Smaller / larger / tied |
|---|---:|---:|---:|
| content vs action | +0.1384 [+0.0663, +0.2199] | +236,681 | 294 / 206 / 456 |
| content vs always_zlib | +0.1384 [+0.0663, +0.2199] | +236,681 | 294 / 206 / 456 |
| content vs binned | -0.0317 [-0.0736, +0.0183] | +116,406 | 120 / 173 / 663 |
| content vs fixed | +0.1384 [+0.0663, +0.2199] | +236,681 | 294 / 206 / 456 |
| content vs inverted | +7.1423 [+5.2184, +9.5303] | +268,453 | 765 / 191 / 0 |
| content vs oracle | -0.2228 [-0.2528, -0.1929] | -44,483 | 0 / 356 / 600 |
| content vs runner | +0.2668 [+0.1788, +0.3527] | +4,947 | 201 / 111 / 644 |
| content vs size | -0.0627 [-0.0909, -0.0305] | +680 | 116 / 175 / 665 |
| size vs binned | +0.0310 [+0.0007, +0.0663] | +115,726 | 69 / 70 / 817 |
| size vs fixed | +0.2011 [+0.1398, +0.2704] | +236,001 | 266 / 169 / 521 |

Unique-winner diagnostic, both matched files routed correctly (pairs overlap across codec combinations):

| Winners | Matched | Global preference | Size | Content | Binned |
|---|---:|---:|---:|---:|---:|
| bz2_vs_xz | 150 | 0 | 11 | 29 | 23 |
| zlib_vs_bz2 | 150 | 0 | 97 | 35 | 54 |
| zlib_vs_xz | 184 | 0 | 14 | 73 | 55 |
