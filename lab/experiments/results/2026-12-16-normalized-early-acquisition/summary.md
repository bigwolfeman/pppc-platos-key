# Is the bottleneck selection or readout?

**No conclusive gain from normalized acquisition on Qwen features.** Under uniform sampling, changing only the serving representation from the last token of layer 15 of the frozen 9B to 17 typed numerical attributes increased mean d5 score from 0.65353 to 0.71389. It raised best-available interventions from 61/512 to 206/512 and reference attainment from 23/512 to 53/512. The numerical reader won on mean return in 26/32 streams. This is not a comparison to Qwen generation; each model here fits a linear difference scorer on only eight outcome pairs. The numerical features include engineered interactions that the language representation is not explicitly given. The contrast does not separate data efficiency, representation quality and regularization.

Of 11 acquisition rules, the highest observed mean in the numerical column used numerical normalized selection. In the Qwen column it was Qwen geometry. Both comparisons with their own uniform baselines include zero. Neither justifies promoting an acquisition strategy after selecting the best mean. Absolute gains over continuing the unmodified policy are not gains over random exploration. Each method gets one nominated rival per situation, not a free search over many counterfactuals.

## Shared receipt

[Protocol](../../../active_voice/PROTOCOL.md), [training assignments](requests.jsonl), [feedback](feedback.json), [frozen decisions](decisions.json.gz), [outcomes](rows.json.gz), [all paired score intervals](result.json), [feature seal](capture-seal.json), [resource accounting](resource.json). Locked `a975d05`, measured extraction `1bac0d32b2efc63dd77f0093817f9ca62af7cb69`. The original pinned SelfImprove-Bench Farm executor graded actual full plans; the custom schedules are not an official benchmark run. No private data, no parent weight training. No development on these task outcomes. Across 32 disjoint streams, pairs in 256 blocks of eight situations were sampled from 2,048 practice farms. Each selector received 512 logical plays (two per block) with shared simulator deduplication reducing the cost across all selectors to 2,188 executed practice schedules. Cumulative labels are shared between the two readers **within** each selector only. All 512 test decisions and the [separate quadratic test](../2026-12-16-even-activation-readout/summary.md) were sealed before any grading; the first choice digest was `e59e29fedd967b9c4301effd5be9a260124aadc11142ebb5d9df52bbfe928cdf`. All 5,807 test continuations and 2,188 practice executions were checked by replaying the inventory ledger and matching plan hashes. Independent reduced QR fits reproduced all 1,408 linear vectors at both checkpoints within 3.35e−16 absolute coefficient difference. Task counts are descriptive; intervals resample whole streams 10,000 times with shared draws, conditional on the task generator. Only `qwen_normalized__qwen` minus `uniform__qwen` at eight is primary.

Single L40S, seed 0, 956.155 running seconds including loading and export, ~$0.622 estimated, VM confirmed deleted. Mean 97.55% GPU utilization over 288 samples in compute intervals and 65.94% over 433 trace samples including fetch/reload, not full-rental utilization. Peak allocated 18.14 GiB. Single prefill per candidate: 4,096 practice proposals (256 forward calls), 5,807 audit proposals (363 calls), 3,495,881 nonpadding tokens. No re-extraction for alternative policies. Main extraction stage 564.37 s. All subsequent training and outcome evaluation local CPU. Active-voice dual training stores differences during this short block, not a constant-cost lifelong writer. The deployed reader contains only the learned vector. Raw operator material and model banks in `ignored/experiment-artifacts/active-1bac0d3/`, GPU archive SHA256 `6cb4716af5f9649d853887faaaab35719645c9eda0b2f9070c85bf9a0067c3f1`. Use `lab.active_voice.offline.compare` on the decompressed task rows to reproduce the tables. `numeric` denotes the same 17-component input as the CPU trials, `qwen` the frozen textual representation. `normalized` selects the smallest absolute margin divided by the difference length. Each arm name below is acquisition representation and rule, then deployed reader. The hindsight ceiling is for one intervention only.

## 8 verified decisions per stream

Mean relative score, then best of menu and reference-profit counts, each out of 512. The same acquired labels are passed to both readers. No combining or voting across the columns.

| Acquisition rule | Numerical reader | Qwen reader |
|---|---:|---:|
| numeric_close | 0.71074 · 227 · 56 | 0.65219 · 72 · 17 |
| numeric_geometry | 0.72663 · 217 · 53 | 0.63941 · 62 · 21 |
| numeric_normalized | 0.73601 · 271 · 64 | 0.65495 · 66 · 22 |
| numeric_short | 0.70941 · 183 · 48 | 0.63823 · 64 · 21 |
| numeric_vote | 0.72777 · 258 · 59 | 0.64797 · 64 · 23 |
| qwen_close | 0.70059 · 192 · 44 | 0.65199 · 69 · 24 |
| qwen_geometry | 0.72488 · 240 · 58 | 0.66912 · 79 · 30 |
| qwen_normalized | 0.72366 · 218 · 56 | 0.65716 · 71 · 25 |
| qwen_short | 0.65835 · 121 · 23 | 0.63317 · 44 · 15 |
| qwen_vote | 0.70531 · 197 · 48 | 0.65360 · 66 · 28 |
| uniform | 0.71389 · 206 · 53 | 0.65353 · 61 · 23 |

Unchanged routine: 0.58654 · 17 · 15. Hindsight: 0.80799 · 512 · 98.

| Selector vs uniform, same reader | Difference [95% interval] | Better / worse / tied | Streams up / down |
|---|---:|---:|---:|
| numeric_close → numeric | -0.00316 [-0.02796, +0.01951] | 115/115/282 | 17/11 |
| numeric_close → qwen | -0.00134 [-0.01556, +0.01336] | 195/197/120 | 16/16 |
| numeric_geometry → numeric | +0.01274 [-0.01562, +0.04139] | 150/107/255 | 16/14 |
| numeric_geometry → qwen | -0.01412 [-0.03181, +0.00359] | 166/214/132 | 11/21 |
| numeric_normalized → numeric | +0.02212 [-0.00297, +0.04667] | 151/93/268 | 19/9 |
| numeric_normalized → qwen | +0.00142 [-0.01350, +0.01681] | 194/192/126 | 15/17 |
| numeric_short → numeric | -0.00449 [-0.02137, +0.01197] | 106/134/272 | 14/15 |
| numeric_short → qwen | -0.01530 [-0.03144, +0.00210] | 165/232/115 | 10/22 |
| numeric_vote → numeric | +0.01387 [-0.00929, +0.03820] | 119/65/328 | 16/8 |
| numeric_vote → qwen | -0.00557 [-0.01812, +0.00781] | 153/174/185 | 13/18 |
| qwen_close → numeric | -0.01330 [-0.04516, +0.01907] | 136/171/205 | 12/20 |
| qwen_close → qwen | -0.00154 [-0.01840, +0.01469] | 190/191/131 | 16/16 |
| qwen_geometry → numeric | +0.01099 [-0.02212, +0.04298] | 167/109/236 | 21/9 |
| qwen_geometry → qwen | +0.01558 [-0.00355, +0.03578] | 214/160/138 | 19/13 |
| qwen_normalized → numeric | +0.00977 [-0.02252, +0.04122] | 159/129/224 | 19/12 |
| qwen_normalized → qwen | +0.00363 [-0.01142, +0.01886] | 196/191/125 | 18/14 |
| qwen_short → numeric | -0.05554 [-0.08835, -0.02119] | 93/220/199 | 6/24 |
| qwen_short → qwen | -0.02036 [-0.03615, -0.00400] | 185/237/90 | 8/24 |
| qwen_vote → numeric | -0.00858 [-0.03503, +0.01761] | 99/113/300 | 11/12 |
| qwen_vote → qwen | +0.00006 [-0.01351, +0.01226] | 171/163/178 | 16/14 |
| uniform → qwen | -0.06036 [-0.08076, -0.04004] | 121/275/116 | 6/26 |

## 4 verified decisions per stream

Mean relative score, then best of menu and reference-profit counts, each out of 512. The same acquired labels are passed to both readers. No combining or voting across the columns.

| Acquisition rule | Numerical reader | Qwen reader |
|---|---:|---:|
| numeric_close | 0.66705 · 135 · 32 | 0.64421 · 60 · 20 |
| numeric_geometry | 0.66350 · 115 · 32 | 0.63998 · 52 · 20 |
| numeric_normalized | 0.65996 · 119 · 31 | 0.63961 · 52 · 17 |
| numeric_short | 0.67836 · 150 · 37 | 0.63696 · 65 · 23 |
| numeric_vote | 0.66855 · 135 · 32 | 0.64011 · 57 · 19 |
| qwen_close | 0.66473 · 134 · 32 | 0.64318 · 62 · 24 |
| qwen_geometry | 0.67000 · 141 · 34 | 0.64955 · 70 · 28 |
| qwen_normalized | 0.66084 · 126 · 35 | 0.64434 · 63 · 25 |
| qwen_short | 0.63965 · 79 · 24 | 0.63417 · 42 · 19 |
| qwen_vote | 0.63606 · 68 · 22 | 0.63956 · 48 · 22 |
| uniform | 0.65475 · 110 · 28 | 0.63681 · 61 · 23 |

Unchanged routine: 0.58654 · 17 · 15. Hindsight: 0.80799 · 512 · 98.

| Selector vs uniform, same reader | Difference [95% interval] | Better / worse / tied | Streams up / down |
|---|---:|---:|---:|
| numeric_close → numeric | +0.01231 [-0.01243, +0.03678] | 118/74/320 | 20/9 |
| numeric_close → qwen | +0.00740 [-0.00849, +0.02381] | 174/176/162 | 20/12 |
| numeric_geometry → numeric | +0.00876 [-0.02328, +0.04063] | 132/103/277 | 16/9 |
| numeric_geometry → qwen | +0.00318 [-0.01028, +0.01617] | 169/157/186 | 17/14 |
| numeric_normalized → numeric | +0.00521 [-0.01959, +0.02884] | 112/83/317 | 19/10 |
| numeric_normalized → qwen | +0.00280 [-0.01063, +0.01595] | 164/164/184 | 16/16 |
| numeric_short → numeric | +0.02362 [-0.00879, +0.05403] | 184/124/204 | 19/12 |
| numeric_short → qwen | +0.00016 [-0.01506, +0.01557] | 186/209/117 | 15/17 |
| numeric_vote → numeric | +0.01381 [-0.00565, +0.03376] | 84/48/380 | 10/6 |
| numeric_vote → qwen | +0.00330 [-0.00642, +0.01340] | 81/74/357 | 11/8 |
| qwen_close → numeric | +0.00998 [-0.02352, +0.04294] | 143/120/249 | 16/13 |
| qwen_close → qwen | +0.00638 [-0.00524, +0.01810] | 193/152/167 | 19/12 |
| qwen_geometry → numeric | +0.01525 [-0.01815, +0.04850] | 148/114/250 | 16/11 |
| qwen_geometry → qwen | +0.01275 [-0.00461, +0.02936] | 197/158/157 | 20/12 |
| qwen_normalized → numeric | +0.00609 [-0.02657, +0.03934] | 138/130/244 | 16/14 |
| qwen_normalized → qwen | +0.00753 [-0.00682, +0.02159] | 181/155/176 | 18/13 |
| qwen_short → numeric | -0.01510 [-0.04520, +0.01341] | 124/143/245 | 12/17 |
| qwen_short → qwen | -0.00264 [-0.01746, +0.01305] | 209/209/94 | 13/19 |
| qwen_vote → numeric | -0.01869 [-0.03806, -0.00035] | 42/83/387 | 5/13 |
| qwen_vote → qwen | +0.00275 [-0.00841, +0.01391] | 101/86/325 | 13/8 |
| uniform → qwen | -0.01794 [-0.04257, +0.00441] | 170/197/145 | 17/14 |
