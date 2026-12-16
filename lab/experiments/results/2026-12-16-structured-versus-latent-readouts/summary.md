# Public facts give the activation reader a useful prior

[Prediction](../../successes/2026-12-16-structured-versus-latent-readouts.md) · [Protocol](../../../state_map/PROTOCOL.md) · [Results](result.json) · [Rows](rows.json.gz) · [Predictions](choices.json.gz) · [Matches](swaps.json.gz)

The primary survived even though the inferred-situation intervention did not. Statistics are for one fixed fork with complete outcomes under an unchanged continuation, not full-agent transfer or an official benchmark score. Each of 32 streams gets the same eight anchor/rival pairs across representations, then 16 harder farms. Bootstrap units are streams, conditional on one shared source, translator, task generator, activation and projection seed. Secondary contrasts are uncorrected. Best counts include ties. The reference is separate. No retraining on the test menus. The 4,096 prior rows were already captured in an earlier study. Only public inputs and features entered this translation, not past payoffs, and no old audit data. This overhead is absent for direct parser inputs.

| Reader | Mean relative score | Mean profit | Best /512 | At reference /512 |
|---|---:|---:|---:|---:|
| `oracle` | 0.80645 | 2823.63 | 512 | 97 |
| `parsed` | 0.69607 | 2441.14 | 204 | 49 |
| `exact_action` | 0.69504 | 2435.91 | 211 | 47 |
| `identity` | 0.68704 | 2405.21 | 189 | 45 |
| `learned` | 0.67466 | 2352.03 | 84 | 50 |
| `contrast` | 0.67248 | 2347.98 | 87 | 44 |
| `exact_context` | 0.66746 | 2329.47 | 79 | 47 |
| `full` | 0.64957 | 2256.01 | 60 | 33 |
| `random` | 0.64129 | 2235.82 | 54 | 23 |
| `sham` | 0.62384 | 2166.43 | 38 | 20 |
| `rate` | 0.58978 | 2009.90 | 29 | 26 |

| Difference | Mean [95% paired interval] | Better / worse / tied | Streams up / down |
|---|---:|---:|---:|
| `contrast-full` | +0.02290 [+0.00491, +0.04173] | 233 / 157 / 122 | 21 / 11 |
| `contrast-random` | +0.03118 [+0.00886, +0.05388] | 254 / 186 / 72 | 24 / 8 |
| `exact_action-exact_context` | +0.02758 [+0.01009, +0.04628] | 194 / 74 / 244 | 23 / 7 |
| `learned-contrast` | +0.00219 [-0.00518, +0.00923] | 48 / 54 / 410 | 17 / 12 |
| `learned-exact_action` | -0.02038 [-0.03453, -0.00661] | 70 / 183 / 259 | 9 / 22 |
| `learned-exact_context` | +0.00720 [-0.00023, +0.01551] | 48 / 40 / 424 | 18 / 10 |
| `learned-full` | +0.02509 [+0.00822, +0.04256] | 234 / 158 / 120 | 21 / 11 |
| `learned-identity` | -0.01238 [-0.02737, +0.00251] | 95 / 170 / 247 | 13 / 18 |
| `learned-parsed` | -0.02140 [-0.03396, -0.00919] | 77 / 187 / 248 | 8 / 23 |
| `learned-random` | +0.03337 [+0.01089, +0.05573] | 263 / 186 / 63 | 22 / 10 |
| `learned-rate` | +0.08488 [+0.06830, +0.10158] | 383 / 73 / 56 | 32 / 0 |
| `learned-sham` | +0.05082 [+0.03346, +0.06855] | 312 / 132 / 68 | 28 / 4 |
| `parsed-full` | +0.04649 [+0.02489, +0.06872] | 264 / 131 / 117 | 22 / 10 |
| `parsed-identity` | +0.00902 [+0.00261, +0.01653] | 38 / 14 / 460 | 13 / 5 |

## What the reader got right

Within the offered action menus, pooled R² for action attributes was 0.9203 and for action-by-state features 0.7048. These groups account for 89.55% and 10.45% of within-menu target sum of squares on the chosen scales; not measures of the respective causal contributions. Shared state R² across candidate rows was 0.2612. Estimated remaining time and free plots were worse than constant test-mean predictions (−5.03 and −5.77). Shared state has zero actual within-menu variance, but predicted per-option deviations (pooled centered RMSE 0.0641) can create spurious differences. Exact action fields in place of estimated ones alone improved 183 outcomes and harmed 70. Replacing only inferred context did not repair this gap. Direct model-free parsing is both cheaper at inference and higher scoring on these formatted prompts. See [computed interactions](../2026-12-16-compute-the-interactions/summary.md) for a companion test with the same outcomes.

When the same two crops had opposite verified winners in different situations, the translated reader got both right in only 112/2,655 paired comparisons (115 after exchanging inferred contextual fields); 2,646/5,310 individual choices right vs 2,688 after exchange. Original minus exchanged score −0.000860 [−0.001830, −0.000012]. For parsed fields: 61 vs 46 both right, 2,670 vs 2,640 individual; −0.000046 [−0.001612, +0.001589]. Even exact inputs did not make this global linear prediction reliable at reversals. Diagnostic sample selected using outcomes; many overlapping action pairs, not 2,655 independent trials. The original crop coordinates can still depend on context.

## Fit, audit, cost

Study lock `1db308e`, measured `32a783b` (first fixture at `58c2a69` failed before fit from swapped loader arguments). [Schedule](../../../state_map/split.json), [token/input lock](../../../state_map/lock.json), [pairs](pairs.json), [receipts](receipts/), [both pregrade seals](both.sha), [reader bank](readers.npz). Recompute all main contrasts using `lab.state_map.score.compare` on decompressed rows. Local archive `ignored/experiment-artifacts/state-map-32a783b` includes the fitted map, predictions, actions, comparison audit, and `results.tar`; prior source vectors from `active-1bac0d3`. For replay restore `trial`, `smoke`, `gpujob` structure from `lab/state_map/build.py` and `lab/state_math/execute.sh`. Primary in a separate pinned checkout; no new hardware needed with the archives. The raw role hashes are in the capture manifests. A separate independent ledger reproduced all 512 practice and 5,850 audit plays, checking every full plan hash, payoff, relative score and success; QR refit of all 288 primary non-rate readers had worst absolute error 4.45e−15. All 512 translated decisions survived collapsing map and scalar weights to one 4,096-vector (worst score error 3.34e−16 with offset). No zero-energy readers. A 32 KiB FP64 compiled ranking vector does not include the frozen model, the 544 KiB projection or any writer history.

[Resource ledger](resource.json) · [GPU samples](gpu.csv). Pinned Qwen3.5-9B, one L40S, parent unchanged. Tiny end-to-end pipeline then disjoint real smoke (55 distinct prompts twice), then 6,362 candidates once each (2,354,261 tokens). 360.53 s measured main extraction, peak 18.11 GiB. 98.02% mean in 184 active phase samples, 56.76% over 328 trace samples including download/load, not full wall-time utilization. VM deleted after 722.761 s running; ~$0.470 at $2.340064/hour for both studies combined. No retries. CPU translator fit and save 4.87 s including validation. No W&B. No inference on user data.
