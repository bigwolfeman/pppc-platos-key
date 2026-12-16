# Experiment: Fresh families, fresh prices

Status: planned

Date proposed: 2026-12-16 UTC
Algorithm: none, standard ridge regression and lookup tables ([policies](../../tool_worlds/policies.py))
Owner: PPPC home · tool-world decision learning (agent session)

## Question

Does the small advantage of the content-aware decomposed reader over the size-bin table survive on test families nobody measured before and on a different grid of unseen prices, and does a bounded-target gap reader repair the failure of the raw conditional gap reader?

## Hypothesis

The [first priced-choice trial](../successes/2026-12-16-tool-worlds-priced-choice.md) found +0.00289 of file size for the decomposed reader over the table, mixed across families (it lost on gettext `.po` text), and a conditional gap reader that failed at low prices. If the gain is real it repeats on Python test sources, decimal test data and Go fixtures. If it came from the four trial families, it disappears or flips. The gap reader's targets are unbounded normalized gaps that the highest training price dominates; clipping them to the range where an action can still beat `store` should remove that.

## Predictions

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

## Related

[Priced compression choice](../successes/2026-12-16-tool-worlds-priced-choice.md), [world-paired learning](2026-12-16-world-paired-learning.md).
