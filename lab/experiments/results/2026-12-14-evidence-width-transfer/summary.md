# Evidence width transfer · shared archive

**Full width did worse on the primary action test.** In the same single-view setup, full 4,096-dimensional evidence got 6/64 complete new-wording groups vs 16/64 with the previously learned 32-dimensional projection. One group gained, 11 lost; −15.63 points [−28.13, −4.69]. One family improved, 23 tied, eight worsened. This is not evidence that every compression helps. The random projection solved 9/64. Representation width, learned metric and capacity are not interchangeable.

## Task and inference boundary

32 new families, each with two visible projects that need opposite actions on the same conflict. Each project has a distinct convention, inferred from practice rather than injected or selected by an external router. Each family starts at zero. Practice supplies 32 decisions covering two wordings, conflicts, agreement and tag instructions. A third wording is withheld from the writer. At test there are 256 individual novel conflicts (128 matched twins), 128 familiar conflicts, 128 agreement and 128 unrelated explicit-tag cases. These are not open-ended tasks. Neural and score variants share inputs and controls; see the complete table below. A **complete group** requires four right answers: both projects on the same input, then both under reversed evidence. The 64 groups use two layouts per family. The independent unit for the interval is the 32 paired streams. The old privileged project-routing probe is not an arm here.

The frozen project-name encoder is identical across the neural conditions. The fast matrix has 1,024 trainable FP32 entries at width 32, 131,072 at full width, one matrix per two-project stream, no per-project adapter. All use eight ordinary practice steps and a fixed 2× gain for the main tests. Only the shared interface from an earlier study is retained across streams. At inference each neural input receives no earlier tokens, KV cache, labels, criterion or prior question. `note` alone supplies the rule. `lexical` uses offline word counts with the native margin. Multi-view feature extraction and output-margin aggregation use different operations. “Vote” is the arithmetic mean of the four sign-aligned logits differences, **not majority vote**. “Vote + balanced correction” adds the realized BF16 effect of the balanced branch to that mean; it was a predeclared diagnostic, not a primary result. Native repeat matched exactly and is omitted.

| Reader | Complete /64 | Twins /128 | Directed /128 | Novel /256 | Familiar /128 | Agree /128 | Unrelated /128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen parent | 0 | 1 | — | 125 | 64 | 102 | 127 |
| Learned 32 | 16 | 52 | 104 | 174 | 120 | 101 | 124 |
| Random 32 | 9 | 34 | 95 | 158 | 111 | 92 | 125 |
| Full 4096 | 6 | 32 | 113 | 159 | 115 | 97 | 125 |
| Clause order ×4 | 8 | 36 | 114 | 163 | 116 | 98 | 125 |
| Balanced ×4 | 15 | 59 | 116 | 186 | 125 | 110 | 125 |
| Balanced ×4 → learned 32 | 17 | 59 | 109 | 180 | 124 | 104 | 120 |
| Three depths | 6 | 37 | 108 | 164 | 117 | 98 | 126 |
| Balanced ×4, wrong project | 0 | 1 | 10 | 68 | 6 | 110 | 125 |
| Vote only | 0 | 1 | 60 | 129 | 67 | 115 | 128 |
| Vote + balanced correction | 32 | 79 | 118 | 206 | 128 | 121 | 127 |
| Calibrated full | 5 | 31 | 115 | 158 | 114 | 103 | 126 |
| Unswitched full | 3 | 23 | 115 | 150 | 98 | 103 | 128 |
| Word counts | 6 | 19 | 72 | 132 | 126 | 97 | 126 |
| Explicit rule | 48 | 112 | 128 | 240 | 120 | 126 | 127 |

## Paired differences on complete groups

| First minus second | Fixed / broken | Percentage points [95%] | Families better / tied / worse |
|---|---:|---:|---:|
| Full 4096 − Learned 32 | 1 / 11 | -15.62 [-28.12, -4.69] | 1 / 23 / 8 |
| Balanced ×4 − Clause order ×4 | 8 / 1 | +10.94 [3.12, 20.31] | 6 / 26 / 0 |
| Full 4096 − Random 32 | 1 / 4 | -4.69 [-12.50, 3.12] | 1 / 28 / 3 |
| Balanced ×4 → learned 32 − Learned 32 | 5 / 4 | +1.56 [-7.81, 10.94] | 5 / 23 / 4 |
| Balanced ×4 − Full 4096 | 9 / 0 | +14.06 [6.25, 23.44] | 8 / 24 / 0 |
| Vote + balanced correction − Balanced ×4 | 18 / 1 | +26.56 [12.50, 40.62] | 12 / 19 / 1 |
| Vote + balanced correction − Vote only | 32 / 0 | +50.00 [32.81, 67.19] | 17 / 15 / 0 |
| Three depths − Full 4096 | 0 / 0 | +0.00 [0.00, 0.00] | 0 / 32 / 0 |
| Full 4096 − Calibrated full | 3 / 2 | +1.56 [-6.25, 9.38] | 2 / 28 / 2 |
| Full 4096 − Word counts | 5 / 5 | +0.00 [-10.94, 10.94] | 4 / 24 / 4 |
| Calibrated full − Unswitched full | 2 / 0 | +3.12 [0.00, 7.81] | 2 / 30 / 0 |
| Balanced ×4 − Balanced ×4, wrong project | 15 / 0 | +23.44 [12.50, 35.94] | 11 / 21 / 0 |

## Individual fixes and regressions vs native

| Reader | Novel | Familiar | Agree | Unrelated | Total /640 |
|---|---:|---:|---:|---:|---:|
| Frozen parent | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 | 418 |
| Learned 32 | +65 / −16 | +58 / −2 | +11 / −12 | +1 / −4 | 519 |
| Random 32 | +53 / −20 | +50 / −3 | +8 / −18 | +1 / −3 | 486 |
| Full 4096 | +50 / −16 | +53 / −2 | +8 / −13 | +1 / −3 | 496 |
| Clause order ×4 | +52 / −14 | +54 / −2 | +8 / −12 | +1 / −3 | 502 |
| Balanced ×4 | +64 / −3 | +61 / −0 | +12 / −4 | +0 / −2 | 546 |
| Balanced ×4 → learned 32 | +70 / −15 | +60 / −0 | +12 / −10 | +0 / −7 | 528 |
| Three depths | +52 / −13 | +55 / −2 | +8 / −12 | +1 / −2 | 505 |
| Balanced ×4, wrong project | +3 / −60 | +0 / −58 | +12 / −4 | +1 / −3 | 309 |
| Vote only | +51 / −47 | +24 / −21 | +19 / −6 | +1 / −0 | 439 |
| Vote + balanced correction | +99 / −18 | +64 / −0 | +21 / −2 | +1 / −1 | 582 |
| Calibrated full | +43 / −10 | +52 / −2 | +5 / −4 | +1 / −2 | 501 |
| Unswitched full | +34 / −9 | +36 / −2 | +5 / −4 | +1 / −0 | 479 |
| Word counts | +22 / −15 | +62 / −0 | +4 / −9 | +0 / −1 | 481 |
| Explicit rule | +116 / −1 | +56 / −0 | +24 / −0 | +0 / −0 | 613 |

## Distinctions and trade-offs

- Direction is measured relative to native: did the change in East-minus-North score favor the East-requiring project more than the opposite twin? Ties miss. This is weaker than both being correct. Full 113/128 vs learned 104/128, +7.03 points [−2.34, +17.19]. The higher nominal ordering of corrections did not translate into better actions. Opposed answer requirements can be learned without overcoming the frozen host's confidence. The direction of an output vote alone has no memory interpretation.
- Mean practice BCE from 0.8016 fell to 0.2512 at full width, 0.1970 at learned 32, 0.2802 at random 32 and 0.1448 for balanced full. The swapped writer also fit its intentionally inverted feedback, 0.7962 → 0.1416. [Training traces and exact matrix bytes](write/practice.json). This is not held-out learning evidence.
- Calibrated gain was 1 up to 2.375 absolute native margin, 2 above. The unswitched reference kept gain 1. The conditional rule broke two of 127 originally correct unrelated cases vs zero at gain 1, interval on rate difference [0, 3.94] points. Conditional protection was not established. Nonzero harm blocks automatic deployment. The unrelated and agreement tests are narrow, not long-term retention.
- [Excluding one subject bank at a time](leave.json) left the full-minus-learned effect negative (−20.83 to −8.33 points) and the balanced-minus-clause effect positive (+8.33 to +12.50). These are sensitivity checks, not replications. Shared templates and authors can correlate outcomes. One seed, synthetic tasks, fixed hyperparameters and two projects per memory limit generality.

## Integrity, timing and replay

Prediction `ff95621`, code `446aaa04549f84ca1fa152e01c8de1301d628a44`; [methods](../../../evidence_width/PROTOCOL.md), [input hashes](../../../evidence_width/lock.json), [decisions](rows.json), [results and 95% intervals](result.json), [raw margins](read/rows.json), [explicit criterion reference](reference/reference.json). All 528 revised phrases were classified correctly by a separate blind review of property and polarity; this is not human semantic validation. All 16,720 distinct rendered inputs passed tokenizer and boundary checks. Four disjoint smoke streams: explicit criterion 27/32, both labels, mean losses reduced, checkpoint resume and numerical gates passed. Eight disjoint calibration streams, then 32 new evaluation streams. No audit labels supplied to the machine. All stage seals, parent and interface hashes, state bytes and restart diagnostic hashes checked. A separate local implementation reconstructed all 640 decisions per arm, group totals and paired intervals. Intervals in the tables are whole-family percentiles with 10,000 draws at seed 0, rounded to two places; the JSON has exact values. Both registered primaries are filed separately and the same underlying experiment is not counted twice.

Full and learned matrix-only SGD update times for the whole cohort: 4.9 and 3.9 ms, respectively; matrix-only read 0.43 and 0.21 ms. Single measurements including synchronization, excluding feature extraction, query prep and the output head. Not serving latency. Shared costs dominate. Four distinct presentations require four parent computations for deployed balanced inference unless the result can be distilled. No gain in speed is claimed.

One L40S, 1,024.341 connected seconds, ~$0.666 at $2.340064/hour, VM deleted. Phase compute intervals: 58.1 s smoke, 111.6 s calibration, 287.8 s write, 173.4 s read, 19.7 s explicit criterion. Peak 20.11 GiB allocated. Approximate GPU activity 96.9% over 325 compute samples using stage starts + setup and compute durations, 72.1% across the 448 samples of the [trace](gpu.csv) including downloads and reloading but excluding most export. Full non-GPU suite from the measurement commit: 1,442 passed, six skipped.

Run `python -m lab.evidence_width.run mode=verify root=lab/experiments/results/2026-12-14-evidence-width-transfer` with the project environment active from the root. Compact replay reconstructs metrics and checks the archived JSON. The full local archive `ignored/experiment-artifacts/views-446aaa0/results.tar` has SHA256 `d258cdf8e37fd4c5bcecb60e31b0120f7f289d42e1ac9ee01649f497f1a71adb`. Extract to a new directory and verify its `evidence_width` child for the weight-file check. No production change, external publication or parent-weight update.
