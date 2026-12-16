# Experiment: Fresh families, fresh prices

Status: refuted

<!-- can't tell on the main prediction -->

Date proposed: 2026-12-16 UTC
Date run: 2026-12-16 UTC
Algorithm: none, standard ridge regression and lookup tables ([policies](../../tool_worlds/policies.py))
Owner: PPPC home · tool-world decision learning (agent session)
Artifacts: [results/2026-12-16-tool-worlds-followup](../results/2026-12-16-tool-worlds-followup/)

## Question

Does the small advantage of the content-aware decomposed reader over the size-bin table survive on test families nobody measured before and on a different grid of unseen prices, and does a bounded-target gap reader repair the failure of the raw conditional gap reader?

## Hypothesis

The [first priced-choice trial](../successes/2026-12-16-tool-worlds-priced-choice.md) found +0.00289 of file size for the decomposed reader over the table, mixed across families (it lost on gettext `.po` text), and a conditional gap reader that failed at low prices. If the gain is real it repeats on Python test sources, decimal test data and Go fixtures. If it came from the four trial families, it disappears or flips. The gap reader's targets are unbounded normalized gaps that the highest training price dominates; clipping them to the range where an action can still beat `store` should remove that.

## Predictions

Copied unchanged from the planned file (commit `dc285a5`).

Main prediction (only this one answers the Question):

- On the fresh test families at the six new prices, the decomposed reader again has lower mean normalized priced cost than the price-conditioned size-bin table, with the paired whole-group interval strictly favouring the reader.

Other predictions:

- The bounded-target gap reader costs less than the raw-target gap reader.
- The decomposed reader again costs less than its size-only ablation.

If supported, we do: price a deterministic decoder-work counter and test a serve-time trial of one cheap action on another project.

If not supported, we do: treat the trial gain as family-specific, default to the size-bin table and stop adding content features for this decision.

Gates (the run is broken if one fails; gates are not predictions): the trial gates in the [protocol](../../tool_worlds/PROTOCOL.md#gates-a-failed-gate-is-a-broken-run-nothing-is-graded-then), plus: calibration files identical to the trial's, test digests new to this study, no shared group, test and training prices disjoint.

## Method

```
reuse the trial's 750 calibration files and all six actions unchanged
for each fresh test file (Django tests .py, CPython .decTest, Go fixtures; 600 files):
    for p in {0.005, 0.05, 0.5, 5, 50, 500}: pick with every chooser from features and p only; seal the picks
    then encode and decode with all six actions (identical bytes, identical traced memory) and score
        cost = (shipped bytes + p * peak decoder KiB) / (n + 1)
extra chooser: gap_world_scaled = gap_world fitted on targets clip(cost gap, -1, 1)
compare by whole-group paired interval exactly as in the protocol; report the regression world p = 0 too
```

Data, split, counts, sealed manifest digest and all other rules are in the [protocol follow-up section](../../tool_worlds/PROTOCOL.md#follow-up-registered-after-the-trial-verdict-before-any-follow-up-encoding). CPU, one thread, 2 GB, seed 0, no network, no spend. Results go to `results/2026-12-16-tool-worlds-followup/`.

## Results

Full tables: [summary](../results/2026-12-16-tool-worlds-followup/summary.md), [result.json](../results/2026-12-16-tool-worlds-followup/result.json), [portable rows](../results/2026-12-16-tool-worlds-followup/rows.json.gz), [receipts](../results/2026-12-16-tool-worlds-followup/). Registered `dc285a5`, run on the sealed manifest (digest in the [protocol](../../tool_worlds/PROTOCOL.md)). All gates passed (3,600 test and 4,500 calibration encodings round-tripped, calibration files identical to the trial's, 588 of 600 files verified reversals, independent re-score matched).

Unit: 171 whole groups, 600 files (Django test sources 300 in 116 groups, decimal test data 100 in 26, Go fixtures 200 in 29), six unseen prices 0.005 to 500.

- Main: decomposed vs the size-bin table +0.00078 [−0.00131, +0.00337] of file size (298 file-price pairs cheaper, 482 dearer, 2,820 tied of 3,600). The interval includes zero. Mean cost 0.50662 vs 0.50740, oracle 0.50136.
- The sign depends on the price: priced totals decomposed vs table were 885,914 vs 851,991 at price 0.005 (reader 4.0% dearer), 909,198 vs 909,167 at 5, 1,355,186 vs 1,376,391 at 50 (1.5% cheaper) and 2,583,478 vs 2,599,136 at 500. Regression world (price 0): −0.00331 (reader worse), unlike the trial's +0.00116. By family the reader was worse on decimal test data (0.2865 vs 0.2797) and better on Django tests (0.4924 vs 0.4945) and Go fixtures (0.6380 vs 0.6406).
- Still large: exact price-conditioned accounting beats price alone, +0.10107 [+0.07543, +0.12709] (table vs best single action per world) and the reader beats it by +0.10185 [+0.07610, +0.12821]. The price-blind frequency table cost 1.33775 and zlib 1.67250 on the mean because prices of 50 and 500 punish a fixed compress-everything choice; the best single action costs 0.60847.
- Content: decomposed vs size-only readers −0.00019 [−0.00232, +0.00272]; shuffled content −0.00008 [−0.00219, +0.00286]. No evidence content columns helped here.
- Bounded gap reader: clipping targets to [−1, 1] cost less than the raw gap reader, +0.08429 [+0.05863, +0.11011], but still 0.11512 [0.09826, 0.13317] dearer than the table and optimal at both ends on only 182 of 588 reversal files, the same as the raw reader.
- Calibration budget (descriptive): the reader was ahead of the table at every size from 50 files, by +0.00056 to +0.00177, with intervals that include zero except at 100 (+0.00177 [+0.00027, +0.00402]); unlike the trial it was not worse with small budgets.

## Verdict

can't tell: decomposed vs the table is +0.00078 [−0.00131, +0.00337] on 600 fresh files in 171 groups. The trial advantage (+0.00289) is neither confirmed nor excluded; the interval covers zero and the trial value. The next test needs more fresh groups and families, and the follow-up showed what to look for: low prices, where the reader's priced totals were 4.0% above the table's, and the decimal test data family, where it lost (the cause was not examined). Next planned experiment: [serve-time sample trial](../planned/2026-12-16-tool-worlds-sample-trial.md).

## Updated hypothesis

The reliable part is exact, price-conditioned accounting: a size-bin table fitted on 750 fully measured files beat every price-blind control by far in both runs. Whether content features add anything is unresolved; across the two runs the reader gained in 5 of 7 test families and lost in 2 (gettext text, decimal data), so a pooled estimate is not claimed. A gap regression on raw or clipped gap targets did not learn when to reverse, in either run.

## Limitations

Same as the [trial](../successes/2026-12-16-tool-worlds-priced-choice.md#limitations): memory only, no CPU work; bzip2 memory from the documented formula; per-file normalization; correlated groups; three observed projects; the same 750 calibration files in both runs, so the two runs are not independent replications of the fit. The follow-up price grid and families were chosen after seeing the trial. Not an official benchmark.

## Related

[Priced compression choice](../successes/2026-12-16-tool-worlds-priced-choice.md), [world-paired learning](../planned/2026-12-16-world-paired-learning.md).
