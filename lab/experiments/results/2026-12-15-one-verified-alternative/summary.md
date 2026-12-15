# What should one extra practice attempt buy?

**Random alternatives taught more than the next-best option under the fixed rule.** Unlike the [retrospective mask check](../../../spikes/one-more-action/NOTES.md), each of 128 fresh practice farms supplied one decision, with its original action and at most one alternative **per learner**. No other practice decisions or earlier grades were used. The d5 advantage of +0.09543 [0.07279, 0.11924] is over the next-ranked alternative, not over exhaustive feedback. We did not run exhaustive training on this sample, so the earlier 97.8% gain recovery estimate is not a new result.

[Protocol](../../../one_dream/PROTOCOL.md) · [assignments](assignments.json) · [filtered payoffs](feedback.json) · [practice diagnostics](losses.json) · [pre-grade outputs](frozen.json) · [rows](rows.json) · [paired results](result.json). Assignment digest `02e60bc73d8e9ad2571589fa8cd779d4726962f2d5d32844e27b1dd17e348569` locked before grading practice, test choice digest `58d0ce53105d83a1508fca94e090b0368019514be3bae23271bdad4fa131b136` before test play. Every row's counterfactual is the exact complete schedule following a single changed decision and a common deterministic continuation.

## Practice coverage and controls

The runner-up **beat the original 79 times** during practice, versus 55 for a uniform rival. But among strict comparisons it covered only 25 unique unordered crop pairs (12 crops), versus 40 pairs (14 crops) for uniform. This retrospective coverage difference is a possible explanation, not a causal decomposition. There were 119 strict uniform preferences and 117 runner-up preferences. The two control designs agreed on 39 alternatives, so their union cost 345 official practice plays rather than 512. Each paired design individually sees only 256 payoffs. The random, runner-up and single feedback records share a validated container; separate functions restrict which labels enter each learner. They are not physically isolated data silos.

- `random` and `runner` fit the same layer-15 linear readout on strict verified preferences. `rate` is the original arithmetic routine, not an unassisted LM. `inverted` negates the random sign policy. `crop` uses the same sign labels before the situation text; `late` is layer 23 contextual. `raw_mlp` uses seven public numerical facts. Layer 23 did **not** beat crop-only on this prospective secondary test. At d5, the crop-only sign score again exceeded contextual sign (0.76271 vs 0.75099).
- `single` gets one randomized outcome per farm: 69 anchors and 59 uniform rivals. It estimates a centered signed profit contrast using the known 1/2 logging probability. Randomized exposure and two candidate vectors are required; this is **not** learning from a lone unrandomized success or failure bit. The other payoff never enters its fitted target. `gap` uses both actual profits with the same scaling, including equal-return pairs. Its d5 advantage over single was +0.05531 [0.03465, 0.07651], 67 gains, 13 losses. No assumption of unchosen actions being incorrect.
- `gap` had the highest observed d5 mean and reached 26/128 references vs 19 for uniform sign. It is a secondary candidate, not a promoted policy. Its 32 KiB vector in [gap.npz](gap.npz) works with the [local reader](../../../stream_voice/STORE.md). A separate replay through the complete adapter using the archived activations reproduced all 192 plan strings, **not** a second inference on new hardware. The writer's sign-only update is not interchangeable with a value-gap fit; do not append sign observations to gap weights. A crop-only gap control has not been tested. Choosing the best available forced intervention could reach only 35/128 d5 references, so most full trajectories cannot be rescued at this fork.

## Execution

`1aa2e8a` predictions, `f187ee2` assignment logic, `e8ba8274ab332420007c1615176d864078e770c0` measured source. Frozen Qwen3.5-9B and official Farm scorer as in the earlier [activation study](../2026-12-15-activation-guided-farm-decisions/summary.md). Separate nonoverlapping catalog sets, 128 d3 practice, 64 d3 and 128 d5 evaluation. Same universe of available crops; conditional on one stream and sampled rivals. No official RSI or general agent claim. Recompute `lab.one_dream.stats.compare` on `rows.json`; independent cash, order, inventory and score checks passed on 1,789 held-out schedules. All intervals paired by whole task, 10,000 percentile draws per difficulty. Secondary diagnostics are not adjusted for multiplicity.

[Rental receipt](resource.json) · [capture](capture-manifest.json) · [smoke](smoke-manifest.json) · [samples](gpu.csv). One L40S, seed 0. 401.006 s running including setup and export, $0.261 estimated at $2.340064/h, VM confirmed deleted. 96.68% mean utilization over 62 samples inside compute windows; 44.04% over the 142-sample trace including fetch/reloads but not the entire rental. 763,142 nonpadding tokens, 134 batched parent calls, 2,134 candidate prefills, no test repetition. Peak allocated 18.12 GiB. SHA-verified archive `ignored/experiment-artifacts/dream-e8ba827/results.tar`. All fit/choice/grade phases ran on CPU after release. No paid retries; W&B waived.

## d5 · 128 decisions

| Policy | Relative score | Mean profit | Reached reference /128 | Best offered /128 |
|---|---:|---:|---:|---:|
| rate | 0.62140 | 2060.59 | 13 | 8 |
| runner | 0.65556 | 2226.91 | 12 | 15 |
| random | 0.75099 | 2549.88 | 19 | 26 |
| single | 0.72040 | 2445.12 | 22 | 27 |
| gap | 0.77571 | 2644.26 | 26 | 39 |
| inverted | 0.61318 | 2055.27 | 9 | 2 |
| crop | 0.76271 | 2592.81 | 21 | 25 |
| late | 0.73740 | 2519.77 | 20 | 31 |
| raw_mlp | 0.69841 | 2408.16 | 23 | 36 |
| Hindsight | 0.84459 | 2884.69 | 35 | 128 |

| Paired change | Relative difference [95% interval] | Better / worse / tied | Different action |
|---|---:|---:|---:|
| gap − single | +0.05531 [+0.03465, +0.07651] | 67 / 13 / 48 | 82 |
| late − crop | -0.02531 [-0.04932, -0.00186] | 29 / 44 / 55 | 77 |
| random − crop | -0.01172 [-0.02089, -0.00363] | 23 / 37 / 68 | 67 |
| random − gap | -0.02472 [-0.03768, -0.01312] | 12 / 40 / 76 | 57 |
| random − inverted | +0.13781 [+0.11836, +0.15660] | 116 / 11 / 1 | 128 |
| random − late | +0.01360 [-0.00930, +0.03701] | 41 / 35 / 52 | 80 |
| random − rate | +0.12959 [+0.10831, +0.15009] | 111 / 9 / 8 | 124 |
| random − raw_mlp | +0.05258 [+0.02287, +0.08226] | 86 / 30 / 12 | 117 |
| random − runner | +0.09543 [+0.07279, +0.11924] | 87 / 19 / 22 | 108 |
| random − single | +0.03059 [+0.00823, +0.05256] | 60 / 23 / 45 | 86 |
| runner − rate | +0.03416 [+0.00634, +0.06091] | 94 / 31 / 3 | 126 |
| single − rate | +0.09900 [+0.07039, +0.12694] | 101 / 14 / 13 | 120 |

## d3 · 64 decisions

| Policy | Relative score | Mean profit | Reached reference /64 | Best offered /64 |
|---|---:|---:|---:|---:|
| rate | 0.80683 | 876.56 | 14 | 14 |
| runner | 0.86528 | 955.00 | 15 | 22 |
| random | 0.98423 | 1082.81 | 33 | 39 |
| single | 0.95957 | 1053.59 | 31 | 38 |
| gap | 1.00647 | 1107.97 | 39 | 49 |
| inverted | 0.70612 | 768.91 | 1 | 3 |
| crop | 0.99874 | 1097.50 | 35 | 45 |
| late | 0.97872 | 1076.95 | 32 | 38 |
| raw_mlp | 0.97653 | 1074.38 | 32 | 44 |
| Hindsight | 1.03065 | 1134.69 | 42 | 64 |

| Paired change | Relative difference [95% interval] | Better / worse / tied | Different action |
|---|---:|---:|---:|
| gap − single | +0.04690 [+0.02149, +0.07607] | 16 / 2 / 46 | 18 |
| late − crop | -0.02002 [-0.04370, +0.00346] | 9 / 14 / 41 | 23 |
| random − crop | -0.01451 [-0.03775, +0.00769] | 10 / 14 / 40 | 24 |
| random − gap | -0.02224 [-0.04000, -0.00581] | 3 / 13 / 48 | 16 |
| random − inverted | +0.27811 [+0.24726, +0.30933] | 61 / 0 / 3 | 64 |
| random − late | +0.00551 [-0.01204, +0.02309] | 10 / 8 / 46 | 18 |
| random − rate | +0.17740 [+0.13898, +0.21452] | 46 / 1 / 17 | 47 |
| random − raw_mlp | +0.00770 [-0.02907, +0.04724] | 12 / 20 / 32 | 32 |
| random − runner | +0.11895 [+0.07717, +0.16327] | 31 / 6 / 27 | 37 |
| random − single | +0.02466 [+0.00247, +0.05045] | 14 / 7 / 43 | 21 |
| runner − rate | +0.05846 [+0.00311, +0.11205] | 35 / 19 / 10 | 54 |
| single − rate | +0.15274 [+0.11113, +0.19260] | 43 / 4 / 17 | 47 |
