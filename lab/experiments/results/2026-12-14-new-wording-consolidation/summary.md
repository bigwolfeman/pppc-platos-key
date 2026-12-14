# New wording consolidation · shared results

**Inconclusive.** Verified rewording solved 4/64 complete groups phrased a third way vs 6/64 with matched incidental edits. One group improved, three regressed, −3.13 percentage points [−9.38, +3.13]. Of 32 families, one improved, 28 tied and three regressed. On individual decisions the two got 149 vs 150 of 256. The experiment did not demonstrate that verified rehearsal of new wording caused better transfer.

## What the learner had to do

Two projects share a fast memory. Each follows one of two properties. In practice each project gets six verified answers in wording A. During replay the host chooses between a meaning-preserving phrase B and a same-property opposite, with the order reversed on a second pass. An external dictionary checks its proposal. In a new process the model makes individual choices using the memory and the current prompt, not a lookup or text history. It sees an unseen wording C for both properties. In each conflict the right answer changes when only the project name changes. Then the evidence reverses both answers. Only four correct decisions solve a group. Two separate layouts per family share the same semantic inventory; uncertainty is over families, not 64 independent environments.

All arms share the original practice evidence. Exact replay repeats A. Incidental edits change tags and presentation, keeping the property wording. Verified rewrite uses the same incidental edits but replaces accepted descriptions. Perfect rewrite supplies all intended alternatives. All three use the same eight-step budget. Rewording is constrained choice among curated descriptions, not unconstrained generation. Qwen's proposal view changed or tied in 34/128 instances, and it chose the opposite consistently in 11/128; the remaining 83 were accepted. Four families accepted one of four, ten accepted two, 13 accepted three, five accepted all four. The system kept the original phrases in the 45 rejected cases. Correct proposal choices do not reveal which property a project follows.

## Counts

“All four” is the primary complete-group metric on novel conflicts. “Twins” counts both projects correct on one evidence state. “Directed” means the change in the East-minus-North margin was higher in the project that needed East; a tie is not a hit. It need not change the decision. “Agree” and “Unrelated” are guardrails on fresh cases. Fourfold gain and calibrated gain use the verified-rewrite checkpoint, not differently trained memories. The word control adds lexical corrections to the same native scores. The explicit criterion is privileged. Native repeat matched exactly and is omitted.

| Reader | All four / 64 | Twins / 128 | Directed / 128 | Novel / 256 | Familiar / 128 | Agree / 128 | Unrelated / 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Qwen | 0 | 1 | — | 128 | 60 | 123 | 126 |
| Exact replay | 4 | 24 | 82 | 144 | 119 | 118 | 125 |
| Incidental edits | 6 | 28 | 81 | 150 | 126 | 117 | 125 |
| Verified rewrite | 4 | 27 | 87 | 149 | 114 | 119 | 125 |
| Perfect rewrite | 5 | 32 | 93 | 153 | 112 | 117 | 123 |
| Project swap | 0 | 4 | 36 | 105 | 12 | 117 | 126 |
| Word counts | 0 | 7 | 68 | 134 | 127 | 122 | 126 |
| Prepare paraphrase | 2 | 16 | 58 | 132 | 116 | 119 | 124 |
| Prepare copy | 1 | 11 | 70 | 127 | 117 | 119 | 126 |
| Fourfold gain | 17 | 51 | 87 | 162 | 123 | 99 | 113 |
| Calibrated gain | 14 | 44 | 87 | 158 | 126 | 113 | 123 |
| Explicit criterion | 30 | 87 | 127 | 215 | 102 | 126 | 126 |

### Registered and descriptive contrasts

| First minus second | Metric | Difference (pp) | Paired 95% interval | Families up / tied / down |
|---|---|---:|---:|---:|
| Calibrated gain − Fourfold gain | All four | -4.69 | [-10.94, 1.56] | 1 / 27 / 4 |
| Prepare paraphrase − Prepare copy | All four | +1.56 | [0.00, 4.69] | 1 / 31 / 0 |
| Prepare paraphrase − Verified rewrite | All four | -3.12 | [-9.38, 3.12] | 1 / 28 / 3 |
| Perfect rewrite − Verified rewrite | All four | +1.56 | [0.00, 4.69] | 1 / 31 / 0 |
| Verified rewrite − Word counts | All four | +6.25 | [1.56, 12.50] | 4 / 28 / 0 |
| Verified rewrite − Incidental edits | All four | -3.12 | [-9.38, 3.12] | 1 / 28 / 3 |
| Verified rewrite − Project swap | All four | +6.25 | [1.56, 12.50] | 4 / 28 / 0 |
| Verified rewrite − Exact replay | All four | +0.00 | [-6.25, 6.25] | 2 / 28 / 2 |
| Prepare paraphrase − Prepare copy | Directed | -9.38 | [-25.00, 5.47] | 8 / 14 / 10 |
| Prepare paraphrase − Verified rewrite | Directed | -22.66 | [-40.62, -4.69] | 6 / 10 / 16 |
| Verified rewrite − Incidental edits | Directed | +4.69 | [-3.12, 12.50] | 8 / 19 / 5 |
| Calibrated gain − Fourfold gain | Prior losses | -8.73 | [-13.49, -4.10] | 0 / 22 / 10 |

### Changes relative to the frozen host

| Reader | Novel fixed / broken | Familiar fixed / broken | Agreement fixed / broken | Unrelated fixed / broken | Total correct / 640 |
|---|---:|---:|---:|---:|---:|
| Frozen Qwen | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 437 |
| Exact replay | 25 / 9 | 60 / 1 | 2 / 7 | 0 / 1 | 506 |
| Incidental edits | 28 / 6 | 66 / 0 | 2 / 8 | 0 / 1 | 518 |
| Verified rewrite | 28 / 7 | 54 / 0 | 2 / 6 | 0 / 1 | 507 |
| Perfect rewrite | 32 / 7 | 52 / 0 | 2 / 8 | 0 / 3 | 505 |
| Project swap | 4 / 27 | 2 / 50 | 1 / 7 | 0 / 0 | 360 |
| Word counts | 7 / 1 | 67 / 0 | 1 / 2 | 0 / 0 | 509 |
| Prepare paraphrase | 17 / 13 | 57 / 1 | 1 / 5 | 0 / 2 | 491 |
| Prepare copy | 14 / 15 | 58 / 1 | 2 / 6 | 0 / 0 | 489 |
| Fourfold gain | 62 / 28 | 67 / 4 | 3 / 27 | 1 / 14 | 497 |
| Calibrated gain | 47 / 17 | 67 / 1 | 3 / 13 | 0 / 3 | 520 |
| Explicit criterion | 88 / 1 | 42 / 0 | 5 / 2 | 0 / 0 | 569 |

The directional comparison, 87/128 vs 81/128 for rewrite vs incidental, was +4.69 points [−3.13, +12.50]. Relative to the lexical control the verified correction solved four extra groups, +6.25 [1.56, 12.50]. Exact replay without rewording also solved four. The language control got 215/256 individual decisions and 30/64 groups, so the task was not impossible for the parent, though it could not always execute the supplied rule. The lexical control got 127/128 familiar singles and 134/256 reworded singles. Total scores weight the four question types by their counts and are not either registered primary.

## Amplitude and retention

Eight independent calibration families selected a gain of 2 when the magnitude of Qwen's preference was ≤9.5, and zero above. On novel conflicts this solved 14 groups rather than four unamplified. Fourfold global gain solved 17. The calibrated arm broke 3/126 previously correct unrelated decisions vs 14/126 at fourfold gain: −8.73 points [−13.49, −4.10] for the rate of losses. It still broke 13 originally correct agreement decisions and 17 originally correct individual novel decisions. It is not safe to deploy. The registered comparison does **not** isolate the benefit of a conditional switch over using a smaller gain everywhere. The calibration threshold did not suppress any novel conflict or familiar intervention.

**Example (illustrative, selected afterward):** Brio Bay required free disk space. Alta Isle required updated build tools. East had ample space but outdated tools; North was full but current. Qwen preferred North on both. Brio Bay's East-minus-North margin was −2.125; the sidecar suggested +1.898. The realized BF16 margin was −0.25 at normal strength and +1.625 with the calibrated gain. Alta Isle still selected North. The calibrated reader solved this group, while the unscaled one did not. This example does not establish the cause of generalization.

## Audit and reconstruction

Prediction and method `5377bd8`, measured source `b2cf9848490973a59a6f525d226c766c9224a23a`; [method and cohort](../../../meaning/PROTOCOL.md), [frozen inputs](../../../meaning/lock.json). 32 independent new streams, 8 calibration, 4 disjoint smoke. All 528 property descriptions mapped correctly to their intended category and polarity in the revised blind model-based review. A match does not make a loosely related description an exact synonym. Every possible subset of accepted edits was checked for preserving the programmed label. The generator remains available in the repository, but the audit key was kept local and never passed to inference. The writer exited and its manifest was exported before new questions arrived. Raw held-out [neural scores](read/rows.json), [practice and proposals](write/practice.json), [text scores](reference/reference.json), [calibration](calibration/calibration.json), [scored rows](rows.json) and [summary intervals](result.json). The stored `d` and confidence limits in the JSON count correct groups or directed twins per family, not a fraction: multiply by 50 and 25 respectively to obtain points. `other_breaks` is a fraction. The bootstrap uses 10,000 paired family resamples, seed 0; primary endpoints are reported separately without selecting the best readout.

Frozen BF16 Qwen3.5-9B at `c202236235762e1c871ad0ccb60c8ee5ba337b9a`; prior interface and frozen state hashes matched at every phase. No parent changes, no gradient updates to the interface, only the 4 KiB fast matrix per condition and stream. Smoke explicit rule 23/32, rewrite loss 1.2691 → 0.1822. Every scored family's training loss decreased under all seven neural writers. Resume, native-repeat and zero-addition checks passed. The compact archive is independently reconstructible with `python -m lab.meaning.run mode=verify root=lab/experiments/results/2026-12-14-new-wording-consolidation`. The raw local tensors are in `ignored/experiment-artifacts/meaning-b2cf984/results.tar`, SHA256 `3126ca2cae2994d167e4477935d4ad42ce29942a8b4467d1c3f716a183f43802`. Extract to a fresh directory and run the same check with the `meaning` child as root to verify the actual fast-matrix bytes. Independent reconstruction checked the full cohort, gate decisions, paired differences and intervals.

One L40S, 486.657 seconds connected, estimated $0.316 at $2.340064/hour; verified deleted. Smoke 21.0 s, calibration 33.6 s, writing 70.3 s, reads 58.3 s and text reference 19.7 s. Peak allocated 18.83 GiB. [Sampled GPU utilization](gpu.csv) approximately 93% over 100 two-second samples during stage computation, 43.4% over the 228 trace samples including downloads, reloading and integrity checks. The second [activation readout study](../2026-12-14-meaning-before-binding/summary.md) uses these same calls and data, not an independent replication. No repeated run, hidden trial selection or deployment.
