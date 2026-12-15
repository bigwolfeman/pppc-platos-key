# Does rehearsal transfer to single-pass Banking decisions?

No demonstrated benefit of additional write-time views. This is an offline selector over paired **archived synthetic** ServeLearnBench Banking actions, not an official deployment. The policies' earlier aggregate outcomes were known. The model never received the policy identity or test reward; the stronger fixed comparator does know which policy it is executing. Even the diagnostic combining four-view margins with memory (694/938) trailed cumulative rules (792/938). Native was 638, single-view learning 684, four-write/one-read 672, word-count learning 687. The better available action would get 829: neither policy solved 109. No variant can generate a third action.

## What changed?

- Of 1,100 training comparisons only 399 had different rewards (225 at L2 and 174 at L3). All test outcomes were held out. At test 499 of 938 choices were identical, 39 differed without changing reward and 400 could change reward. Among those 400, cumulative rules won 363 and nearest won 37. Always using cumulative rules is a serious baseline, not a gold rule supplied to the selector.
- Four-write/one-read fixed 61 and broke 31 Hidden decisions versus the native reader, but fixed only 16 and broke 88 versus cumulative rules. The inverted-feedback control fell to 237/499. The signed update points to the higher reward on 177/271 unequal Hidden pairs versus 174 for one write; nevertheless the realized higher-return choices fell from 180 to 168. Positive direction alone does not establish useful correction.
- Combining the four native margins and the four-view memory improved over four-view memory with the original margin by +3.10 points [1.53, 4.53], 27 better, 11 worse. This needs repeated inference. There was no corresponding Fully Specified gain. These are secondary, not corrected for the multiple comparisons.
- At a single read, replacing the full four-view write by rank two changed just three decisions across 938, all Hidden, one fixed and two lost. The *numerical ranks* at the endpoints were 27 and 25, yet the leading two singular directions retained 98.48% and 99.28% of squared mass. Compression did not literally preserve these weights. No equivalence claim. Dense 4096×32 FP32 costs 512 KiB; two FP32 factors at rank two would be 32.25 KiB. The saved full-rank factors for all historical comparisons cost more, not less.

## Window curve

Hidden successes at each timestamp, using that tier's own state after the indicated number of serving events. `result.json` includes the full breakdown by category, window, form and arm.

| Tier | Through | Tasks | 1 write / 1 read | 4 write / 1 read | Fixed rules |
|---|---:|---:|---:|---:|---:|
| L2 | 100 | 35 | 22 | 20 | 28 |
| L2 | 200 | 37 | 27 | 27 | 30 |
| L2 | 300 | 36 | 18 | 17 | 29 |
| L2 | 400 | 39 | 23 | 25 | 34 |
| L2 | 500 | 39 | 23 | 22 | 23 |
| L3 | 100 | 30 | 9 | 6 | 10 |
| L3 | 200 | 51 | 39 | 42 | 47 |
| L3 | 300 | 51 | 24 | 20 | 24 |
| L3 | 400 | 62 | 40 | 39 | 46 |
| L3 | 500 | 65 | 43 | 41 | 50 |
| L3 | 600 | 54 | 35 | 32 | 42 |

## Joint receipt and limitations

[Protocol](../../../field_views/PROTOCOL.md), [decision rows](rows.json), [statistics](result.json), [training curves](write/fit.json), [single](read/manifest.json) and [multiple](multi/manifest.json) reader gates. Registered at `e65528e`, amended before model scoring to restore the full Farm catalogs. Sealed code `cb785bc09ac43f2a68b4552049b44229f25e375c`. The four stage folders here are shared with the [Farm adaptation](../2026-12-14-farm-plan-transfer/summary.md); their row records are opaque IDs and model outputs, no prompt histories. `resource_shared` contains the evaluator identity, archive (`ignored/experiment-artifacts/field-cb785bc/results.tar`) SHA256 and choice seal. Concatenate the two studies' `rows.json` arrays, call `lab.field_views.score.compare`, and compare the `banking` and `farm` fields with the respective result files. A separate count-based bootstrap reproduced all reported paired intervals. The temporal unit is a whole window within tier, five and six windows respectively, not 499 independent units.

The 20-case disjoint smoke scored 20/20, checkpoint replay and frozen hashes matched, and all 280 fits reduced their initial training loss. Maximum relative FP32 SVD reconstruction error was 1.53×10⁻⁷ or less. One source history per tier plus one Farm stream, 56 checkpoint times, refit from all strict prior preferences every 20 events. Not online constant-cost learning. There is no trained project selector or free-form response test. Stored checkpoints contain fast weights only; batch size at most 16, no past examples or KV at read. No benchmark test results trained the writer. One ordinary forward per distinct case; each post-head ablation reuses the same parent representation.

| Shared feature pass | Prompts | Actual tokens | Forward batches | Seconds |
|---|---:|---:|---:|---:|
| Practice, all views | 1,964 | 216,952 | 240 | 51.41 |
| Single read | 479 | 71,726 | 35 | 13.50 |
| Separate four-read | 1,916 | 286,904 | 140 | 52.81 |

Two-view controls use subsets of the four passes, not separately timed runs. The repeated original margins matched in both readers. One L40S for both studies, 642.714 running seconds including download, restarts, verification and export. $0.418 estimated from $2.340064/h, not an invoice. [Telemetry](gpu.csv) every 2 seconds averaged 94.1% utilization across 61 samples in stage compute intervals, 26.2% over the 245-sample trace including the 193-second weight fetch and process transitions. The trace excludes provisioning and most final archive transfer; it is not whole-rental utilization. Peak allocated 18.31 GiB. VM confirmed deleted. W&B waived. No repeated seed or follow-up rental.

`one_four` means one view to write and four to read. `combined` changes both evidence and the parent prior; `vote` averages only signed parent margins. `baseline` is cumulative rules, `rival` five-nearest, `oracle` hindsight choice between the two. `lexical` uses word-count interactions with the same prior. Fully Specified is the upstream category; this selector sees the rendered public fields, not the original full tool workflow.

## Hidden

306 different actions, 271 different rewards. Include all matched cases.

| Arm | L2 /186 | L3 /313 | Equal-tier % | Higher when unequal | Fixes / losses vs native |
|---|---:|---:|---:|---:|---:|
| native | 102 | 159 | 52.82 | 138/271 | +0/−0 |
| one_one | 113 | 190 | 60.73 | 180/271 | +84/−42 |
| four_one | 111 | 180 | 58.59 | 168/271 | +61/−31 |
| one_four | 116 | 189 | 61.37 | 182/271 | +70/−26 |
| four_four | 116 | 184 | 60.58 | 177/271 | +72/−33 |
| exchange | 116 | 184 | 60.58 | 177/271 | +72/−33 |
| relist | 116 | 186 | 60.90 | 179/271 | +74/−33 |
| swap | 99 | 138 | 48.66 | 114/271 | +17/−41 |
| vote | 108 | 170 | 56.19 | 155/271 | +52/−35 |
| combined | 121 | 195 | 63.68 | 193/271 | +95/−40 |
| double_gain | 119 | 186 | 61.70 | 182/271 | +85/−41 |
| rank2 | 110 | 180 | 58.32 | 167/271 | +60/−31 |
| lexical | 119 | 185 | 61.54 | 181/271 | +74/−31 |
| baseline | 144 | 219 | 73.69 | 240/271 | +113/−11 |
| rival | 51 | 103 | 30.16 | 31/271 | +20/−127 |
| oracle | 158 | 236 | 80.17 | 271/271 | +133/−0 |

Paired differences in equal-tier percentage points. Counts pool tasks. Secondary comparisons are descriptive, not adjusted for multiplicity.

| Arm minus comparator | Difference | 95% interval | Better / worse / tied |
|---|---:|---:|---:|
| combined − double_gain | +1.9753 | [+0.8669, +3.0706] | 16 / 5 / 478 |
| combined − four_four | +3.1013 | [+1.5251, +4.5271] | 27 / 11 / 461 |
| combined − vote | +7.4882 | [+0.0506, +14.4658] | 85 / 47 / 367 |
| exchange − relist | -0.3195 | [-0.6494, +0.0000] | 0 / 2 / 497 |
| four_four − four_one | +1.9831 | [-0.3533, +4.1023] | 18 / 9 / 472 |
| four_four − one_one | -0.1520 | [-1.8072, +1.4963] | 30 / 33 / 436 |
| four_one − baseline | -15.1010 | [-20.2359, -10.1389] | 16 / 88 / 395 |
| four_one − lexical | -2.9493 | [-6.2088, +0.4889] | 15 / 28 / 456 |
| four_one − native | +5.7740 | [-0.5630, +12.1046] | 61 / 31 / 407 |
| four_one − one_one | -2.1351 | [-4.5653, +0.3612] | 26 / 38 / 435 |
| four_one − swap | +9.9351 | [+3.6863, +16.2772] | 94 / 40 / 365 |
| one_four − one_one | +0.6467 | [-1.5211, +2.7616] | 34 / 32 / 433 |
| rank2 − four_one | -0.2688 | [-0.9361, +0.3226] | 1 / 2 / 496 |

## Fully specified

133 different actions, 129 different rewards. Include all matched cases.

| Arm | L2 /201 | L3 /238 | Equal-tier % | Higher when unequal | Fixes / losses vs native |
|---|---:|---:|---:|---:|---:|
| native | 172 | 205 | 85.85 | 71/129 | +0/−0 |
| one_one | 168 | 213 | 86.54 | 75/129 | +28/−24 |
| four_one | 169 | 212 | 86.58 | 75/129 | +23/−19 |
| one_four | 169 | 211 | 86.37 | 74/129 | +23/−20 |
| four_four | 169 | 212 | 86.58 | 75/129 | +24/−20 |
| exchange | 169 | 212 | 86.58 | 75/129 | +24/−20 |
| relist | 169 | 212 | 86.58 | 75/129 | +24/−20 |
| swap | 162 | 200 | 82.32 | 56/129 | +8/−23 |
| vote | 163 | 208 | 84.24 | 65/129 | +19/−25 |
| combined | 170 | 208 | 85.99 | 72/129 | +30/−29 |
| double_gain | 171 | 209 | 86.44 | 74/129 | +27/−24 |
| rank2 | 169 | 212 | 86.58 | 75/129 | +23/−19 |
| lexical | 173 | 210 | 87.15 | 77/129 | +28/−22 |
| baseline | 198 | 231 | 97.78 | 123/129 | +56/−4 |
| rival | 131 | 181 | 70.61 | 6/129 | +2/−67 |
| oracle | 200 | 235 | 99.12 | 129/129 | +58/−0 |

Paired differences in equal-tier percentage points. Counts pool tasks. Secondary comparisons are descriptive, not adjusted for multiplicity.

| Arm minus comparator | Difference | 95% interval | Better / worse / tied |
|---|---:|---:|---:|
| combined − double_gain | -0.4588 | [-1.2925, +0.4257] | 4 / 6 / 429 |
| combined − four_four | -0.5916 | [-1.4228, +0.2786] | 6 / 9 / 424 |
| combined − vote | +1.7413 | [-1.0026, +4.4846] | 34 / 27 / 378 |
| exchange − relist | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 439 |
| four_four − four_one | +0.0000 | [-0.8511, +1.0776] | 2 / 2 / 435 |
| four_four − one_one | +0.0387 | [-1.7544, +1.7777] | 10 / 10 / 419 |
| four_one − baseline | -11.2055 | [-14.1698, -8.2747] | 4 / 52 / 383 |
| four_one − lexical | -0.5749 | [-2.0202, +0.8231] | 7 / 9 / 423 |
| four_one − native | +0.7243 | [-2.4408, +3.6524] | 23 / 19 / 397 |
| four_one − one_one | +0.0387 | [-1.5473, +1.5878] | 9 / 9 / 421 |
| four_one − swap | +4.2623 | [+0.0000, +8.5481] | 44 / 25 / 370 |
| one_four − one_one | -0.1714 | [-2.1968, +1.7196] | 10 / 11 / 418 |
| rank2 − four_one | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 439 |
