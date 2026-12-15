# Can a frozen contextual readout choose a better intervention?

**Context lost to the simpler control on the harder cohort.** A single linear layer over frozen Qwen3.5-9B layer-15 final-token representations raised mean executed relative score versus the fixed rule (0.74258 vs 0.60151), but not versus a learned crop-only score (0.75069). Reading the situation changed 59 actions relative to crop-only. Twenty improved returns, 36 deteriorated and three changed without changing profit. Another 69 choices stayed fixed.

[Protocol and controls](../../../farm_voice/PROTOCOL.md) · [task outcomes and pre-grade scores](rows.json) · [full paired statistics](result.json) · [frozen choices](frozen.json) · [fit](fit-receipt.json) · [evaluation seal](choose-receipt.json) · [execution receipt](grade-receipt.json). These are constrained public single-event interventions within a fixed policy, not unrestricted Qwen generation or a leaderboard run. The layer-15 crop pool precedes the situation; its score is constant for the same crop triple within role. The final-token pool differs in both position and available evidence. Raw numbers are price, growing time, gross return, time left, cash, free plots and pending gross. The 17 engineered inputs additionally express ratios and harvest opportunities. `rate` always continues the old planner; `early` and `late` are alternative **layers** 7 and 23, not training times. `inverted` is equivalent to negating the fitted targets. `mlp` is a small neural readout, not tuning Qwen.

The best available intervention reached reference profit on just 27/128 d5 tasks. The new context branch chose a best-return action on 19/128; the nonlinear raw-number branch did so on 51/128. These measure different things. A better action need not salvage a whole trajectory. On the 603 overlapping, post-outcome reversal pairs, the linear context score switched 188 times, with 87 both right and 101 both wrong. The same diagnostic on d3 was 33 both right out of 36 switches. The direction matters: a changing recommendation can be worse than no change. No causal attribution to a particular layer from secondary comparisons. The later layer is promising but was not the registered primary.

## Execution receipt

Predictions `4e304d6`, split `203562b`, sealed feature run `192b52d3e5f9593347082a99ee0daafa0ba8536e`. The official simulator verified 953 practice continuations over 171 decisions on 64 farms, yielding 2,325 strict comparisons. No exact repeated prompts within or between roles. Audit contained 192 tasks with 1,783 legal candidate actions and no single-option events. All test outcomes were generated only after the batch and [streaming](../2026-12-15-incremental-activation-memory/summary.md) snapshots were sealed. An independent inventory and cash replay reproduced every profit. An independent paired resampling pass checked all relative score intervals. The registered inferential unit is the whole task, not candidate, pair or activation. Same crop universe and same training draw throughout. No direct test of generic continual learning.

[Smoke](smoke-manifest.json) and [capture](capture-manifest.json) passed repeat, zero-branch, version, parent hash and checkpoint gates. Role-separated batches of up to 16. Practice used 60 transformer calls and 307,801 tokens, audit 112 calls and 648,591 tokens; 956,392 actual vs 957,191 padded. One prefill per candidate, not per whole task. Main activation stage 153.99 seconds, smoke compute 6.55 seconds, peak 18.12 GiB. [GPU trace](gpu.csv) sampled every 2 seconds: mean 97.49% across 80 active-window samples, 43.23% over 186 trace samples including model fetch and reload; excludes provisioning and most final archive export. One L40S, 480.068 running seconds at $2.340064/h, $0.312 estimated not billed confirmation. [Resource and archive SHA](resource.json); confirmed deleted. W&B waived. No retries. CPU fits and evaluation ran locally after VM deletion. Detailed archive in `ignored/experiment-artifacts/farm-voice-192b52d/` including the frozen tensors in `results.tar`. Recompute the full statistics with `lab.farm_voice.stats.compare` on `rows.json`.

## d5 · 128 decisions

| Scorer | Mean relative | Mean profit | Reached reference /128 | Best offered /128 | Both correct /603 | Switched /603 |
|---|---:|---:|---:|---:|---:|---:|
| context | 0.74258 | 2516.29 | 13 | 19 | 87 | 188 |
| crop | 0.75069 | 2544.65 | 14 | 27 | 0 | 0 |
| early | 0.74405 | 2525.86 | 13 | 27 | 67 | 154 |
| inverted | 0.60053 | 2028.05 | 4 | 2 | 101 | 188 |
| late | 0.76229 | 2579.65 | 18 | 31 | 106 | 195 |
| mlp_context | 0.74384 | 2519.02 | 14 | 27 | 128 | 235 |
| mlp_engineered | 0.77653 | 2637.46 | 22 | 32 | 137 | 210 |
| mlp_raw | 0.77818 | 2646.68 | 22 | 51 | 118 | 167 |
| rate | 0.60151 | 2010.86 | 6 | 5 | 0 | 0 |
| raw | 0.72520 | 2471.29 | 18 | 44 | 0 | 0 |
| Hindsight | 0.82246 | 2802.85 | 27 | 128 | — | — |

| Paired change | Relative difference [95% interval] | Better / worse / tied | Different action |
|---|---:|---:|---:|
| context − crop | -0.00812 [-0.01519, -0.00096] | 20 / 36 / 72 | 59 |
| context − early | -0.00147 [-0.00876, +0.00607] | 21 / 30 / 77 | 53 |
| context − inverted | +0.14205 [+0.12513, +0.15946] | 115 / 13 / 0 | 128 |
| context − late | -0.01971 [-0.03312, -0.00848] | 15 / 36 / 77 | 54 |
| context − mlp_context | -0.00126 [-0.00622, +0.00392] | 19 / 25 / 84 | 45 |
| context − mlp_engineered | -0.03395 [-0.05013, -0.01974] | 21 / 50 / 57 | 73 |
| context − mlp_raw | -0.03561 [-0.05199, -0.02069] | 22 / 81 / 25 | 106 |
| context − rate | +0.14107 [+0.12278, +0.15983] | 103 / 5 / 20 | 108 |
| context − raw | +0.01738 [-0.00777, +0.04276] | 43 / 75 / 10 | 125 |
| mlp_context − context | +0.00126 [-0.00392, +0.00622] | 25 / 19 / 84 | 45 |
| mlp_context − crop | -0.00686 [-0.01414, -0.00008] | 16 / 24 / 88 | 43 |
| mlp_context − mlp_engineered | -0.03269 [-0.04916, -0.01846] | 24 / 43 / 61 | 70 |
| mlp_context − mlp_raw | -0.03434 [-0.05090, -0.01974] | 26 / 78 / 24 | 106 |
| mlp_context − rate | +0.14233 [+0.12518, +0.15983] | 110 / 0 / 18 | 111 |
| mlp_engineered − context | +0.03395 [+0.01974, +0.05013] | 50 / 21 / 57 | 73 |
| mlp_engineered − crop | +0.02584 [+0.01187, +0.04175] | 28 / 11 / 89 | 43 |
| mlp_engineered − rate | +0.17502 [+0.15445, +0.19623] | 111 / 2 / 15 | 113 |

## d3 · 64 decisions

| Scorer | Mean relative | Mean profit | Reached reference /64 | Best offered /64 | Both correct /75 | Switched /75 |
|---|---:|---:|---:|---:|---:|---:|
| context | 0.98746 | 1104.84 | 30 | 44 | 33 | 36 |
| crop | 0.97731 | 1095.00 | 29 | 46 | 0 | 0 |
| early | 0.96641 | 1082.66 | 27 | 38 | 21 | 25 |
| inverted | 0.64797 | 722.03 | 2 | 2 | 3 | 36 |
| late | 0.97645 | 1093.52 | 27 | 38 | 30 | 40 |
| mlp_context | 0.98219 | 1099.69 | 29 | 44 | 31 | 37 |
| mlp_engineered | 1.00819 | 1128.59 | 35 | 54 | 51 | 52 |
| mlp_raw | 0.98657 | 1105.47 | 34 | 45 | 6 | 6 |
| rate | 0.80551 | 885.78 | 18 | 18 | 0 | 0 |
| raw | 0.84238 | 937.19 | 16 | 15 | 0 | 0 |
| Hindsight | 1.01705 | 1139.45 | 38 | 64 | — | — |

| Paired change | Relative difference [95% interval] | Better / worse / tied | Different action |
|---|---:|---:|---:|
| context − crop | +0.01014 [-0.01113, +0.03330] | 10 / 12 / 42 | 22 |
| context − early | +0.02105 [+0.00191, +0.04230] | 12 / 7 / 45 | 19 |
| context − inverted | +0.33948 [+0.30636, +0.37157] | 62 / 0 / 2 | 64 |
| context − late | +0.01101 [-0.00460, +0.02704] | 11 / 6 / 47 | 17 |
| context − mlp_context | +0.00526 [-0.01037, +0.02149] | 9 / 7 / 48 | 16 |
| context − mlp_engineered | -0.02073 [-0.03305, -0.00998] | 2 / 14 / 48 | 16 |
| context − mlp_raw | +0.00089 [-0.01908, +0.02056] | 14 / 16 / 34 | 30 |
| context − rate | +0.18195 [+0.14125, +0.22163] | 44 / 3 / 17 | 47 |
| context − raw | +0.14508 [+0.11055, +0.17990] | 46 / 6 / 12 | 54 |
| mlp_context − context | -0.00526 [-0.02149, +0.01037] | 7 / 9 / 48 | 16 |
| mlp_context − crop | +0.00488 [-0.01327, +0.02457] | 8 / 11 / 45 | 19 |
| mlp_context − mlp_engineered | -0.02599 [-0.04122, -0.01187] | 5 / 16 / 43 | 21 |
| mlp_context − mlp_raw | -0.00438 [-0.02323, +0.01459] | 14 / 15 / 35 | 29 |
| mlp_context − rate | +0.17669 [+0.13500, +0.21648] | 44 / 4 / 16 | 48 |
| mlp_engineered − context | +0.02073 [+0.00998, +0.03305] | 14 / 2 / 48 | 16 |
| mlp_engineered − crop | +0.03087 [+0.01166, +0.05234] | 15 / 7 / 42 | 22 |
| mlp_engineered − rate | +0.20268 [+0.16468, +0.23909] | 45 / 0 / 19 | 45 |
