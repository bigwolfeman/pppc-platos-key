# Local reference transfer · after a genuine process reset

**Can't tell.** Subtracting the mean of four prior same-rule name-score triples gave **382/1,024** correct future decisions vs **375/1,024** untreated: +0.68 percentage points, paired 95% interval **[−3.81, +5.18]**. It changed 625 decisions, fixing 231 and breaking 224. Fifty-two of 128 rule families improved, 53 worsened, 23 tied. No reason to deploy a fixed subtraction; the interval does not establish equivalence.

## What was frozen

[Prediction and verdict](../../refuted/2026-12-11-local-reference-transfer.md) · [protocol](../../../local_reference/PROTOCOL.md) · [generated streams](../../../local_reference/world.py) · [estimator](../../../local_reference/analysis.py). Prediction `91a771a`, method lock `46a6a08`, measurement `fcb7fa2edd8ff412a739fd2bcdfa820cbad09139`. Four domains, 32 rules each: spatial grids, signed ledgers, numerical sequences and categorical symbols. Each has two implementations and disjoint low, middle and high intervals with one shuffled destination each. Decide among three single-token continuations, never sample a token. Native chat used its actual non-thinking template. No chain of thought, free generation or tools for the actor. Separate checked controls supply the computed integer y, **not** its destination.

Only unlabelled model scores entered the external memory: one three-number mean per rule per interface. The history process exited, the [memory](history/memory.json) and [result](history/result.json) were copied off-host and [verified](sealed.sha) before the future process drew its inputs. No cross-request context. Future seed streams do not condition on previous class frequencies. Zero of 1,024 future inputs repeated a same-rule history input, and no within-rule future duplicates. Out of 128 histories, 54 split 2:1:1 between destinations, 38 split 2:2, 31 split 3:1 and 5 were unanimous. These are not balanced holdouts or independent real projects. The expression types and templates are related. The two later streams and the individual probes never feed the stored means.

## All primary-stream comparisons

Intervals in points, 10,000 paired percentile bootstrap draws of 128 whole rule families in sorted order, seed 0. Fixed/broken are against the named control. Nominal, not simultaneous coverage. First canonical maximum wins except letters, where the first displayed wins and is then mapped to the destination. No top ties dropped.

| Method vs control | Correct / 1,024 vs control | Fixed / broken | Difference [95%] |
|---|---:|---:|---:|
| **Local name subtraction vs raw** | **382 vs 375** | **231 / 224** | **+0.68 [−3.81, +5.18]** |
| Local vs preceding rule in domain | 382 vs 373 | 239 / 230 | +0.88 [−3.42, +5.08] |
| Old A/B/C correction vs raw letters | 364 vs 373 | 131 / 140 | −0.88 [−4.20, +2.64] |
| Add local reference vs raw | 374 vs 375 | 20 / 21 | −0.10 [−1.37, +1.46] |
| Withheld input alone vs raw | 348 vs 375 | 171 / 198 | −2.64 [−6.05, +0.78] |
| Subtract withheld-input scores vs raw | 352 vs 375 | 51 / 74 | −2.25 [−4.98, +0.29] |
| Native chat vs raw | 369 vs 375 | 108 / 114 | −0.59 [−3.22, +2.05] |
| Local chat subtraction vs chat | 404 vs 369 | 251 / 216 | +3.42 [−1.56, +8.40] |
| Verified y vs raw | 770 vs 375 | 403 / 8 | +38.57 [+34.57, +42.68] |
| Verified y in chat vs chat | 925 vs 369 | 568 / 12 | +54.30 [+50.39, +58.20] |

Both secondary predictions (rows 2 and 3) remain inconclusive. On the raw name arm, 123/1,024 exact top ties before, 178 after; on 740 with neither tie, raw 268 vs local 282. The independent executable tool using the alternative implementation and rendered clauses solved 1,024/1,024 by construction; it is an upper benchmark for these deterministic operations, not an agent tool-use rate. Even the easy practice rules gave 18/48 raw and 19/48 chat vs 44/48 with checked y in chat. This reader is heavily constrained and should not be treated as the model's general programming ability.

| Family (256 requests) | Raw → local | Fixed / broken | Difference [95%] |
|---|---:|---:|---:|
| Grids | 99 → 90 | 44 / 53 | −3.52 [−12.11, +5.47] |
| Ledgers | 92 → 102 | 66 / 56 | +3.91 [−3.13, +11.33] |
| Sequences | 90 → 99 | 68 / 59 | +3.52 [−6.64, +13.28] |
| Symbols | 94 → 91 | 53 / 56 | −1.17 [−10.16, +7.81] |

As a diagnostic after scoring, bucket by how often the correct destination occurred in that rule's four historical answers. Zero times: 60 → 71 / 186; once: 109 → 137 / 364; twice: 165 → 135 / 371; three times: 38 → 34 / 92; four times: 3 → 5 / 11. This was not an input to the decoder or a gate. Always guessing the historical gold majority with earliest-index tie break got 375/1,024. Ties, small strata and selection by the answer constrain interpretation.

## Damage and shift probes

One anchor per rule, each with two one-cell edits, one requiring a switch and one requiring stability. The two comparisons share an anchor. Evaluate both decisions correct, not a switch alone. Corrected raw names switched on **49/128** required switches and **50/128** edits that should not switch. More switching does not establish better detection.

| Probe | Unadjusted → local | Fixed / broken | Difference [95%] |
|---|---:|---:|---:|
| Name, both correct on change | 1 → 12 / 128 | 11 / 0 | +8.59 [+3.91, +14.06] |
| Name, both correct on stay | 41 → 34 / 128 | 25 / 32 | −5.47 [−16.41, +6.25] |
| Chat, both correct on change | 2 → 10 / 128 | 10 / 2 | +6.25 [+0.78, +11.72] |
| Chat, both correct on stay | 35 → 39 / 128 | 30 / 26 | +3.12 [−8.59, +14.06] |
| Name, skewed inputs | 144 → 227 / 512 | 164 / 81 | +16.21 [+9.38, +23.24] |
| Chat, skewed inputs | 167 → 202 / 512 | 128 / 93 | +6.84 [0.00, +14.06] |

Each skew probe cell used the alphabet's first element half the time, otherwise an independent uniform draw. This is a prespecified stress test, not the primary. After rotating the destination binding, uncorrected names got 375/1,024; applying stale memory gave 371 (106 fixes, 110 losses; −0.39 [−3.13, +2.34]); rotating the stored scores gave 373 (178/180; −0.20 [−4.49, +4.30]) and collapsed toward Blue on 957/1,024. Simply changing coordinates is not reliable migration. No claims of generative skill, stable user preferences, retention or learning inside the model.

## Cost, gates and replay

One frozen Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16, one seed 0, local only, no W&B or weight training. Checked distinct expressions by AST, two implementations, all recorded inputs, exact native chat template, prompt identities and token boundaries, no truncation, nonconstant raw selection, complete finite grids. One L40S, 411.909 seconds running to deleted (0.1144 GPU hours), ~$0.268 at $2.340064/h, not an invoice. No remaining VMs. GPU utilization 97.6% over 85 sampled future scoring points, 90.4% over 11 history scoring points, 52.8% over all 187 two-second log points including download and reloads. Peak torch allocation 18.94 GB. [GPU samples](gpu.csv).

426 disjoint smoke prompts. 1,024 historical scores, 8,064 future scores across controls, 1,281,257 registered input tokens; 21.22 s and 169.00 s scoring respectively. For the primary method only: 68,804 historical + 137,608 future tokens, i.e. 1.5× unassisted cost over the first eight requests per rule if the history has to be replayed, or no extra future forward pass if retained from actual use. Chat analog: 73,412 + 146,824 tokens. No free reuse of labels.

[History rows](history/rows.jsonl), [manifest](history/manifest.json), [future rows](future/rows.jsonl), [manifest](future/manifest.json), [all metrics](future/result.json), [independent checks](audit.json), [smoke](smoke_future/result.json). The exported prior matched the later archive byte for byte. All 9,514 cache entries verified locally. Full local `ignored/experiment-artifacts/localref-fcb7fa2/results.tgz` SHA-256 `61c0d12448a34b7f1c892582ef844bef0d32457ab2fdb6a7f18c272d217f821d`. Compact reconstruction and second implementation from repository root, environment active:

```bash
D=lab/experiments/results/2026-12-11-local-reference-transfer
python -m lab.local_reference.run mode=verify root="$PWD/$D"
python -m scripts.verify_local_reference "$D"
```
