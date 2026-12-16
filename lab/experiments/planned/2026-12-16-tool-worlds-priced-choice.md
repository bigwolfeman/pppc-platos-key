# Experiment: Priced compression choice

Status: planned

Date proposed: 2026-12-16 UTC
Algorithm: none, standard ridge regression and lookup tables ([policies](../../tool_worlds/policies.py))
Owner: PPPC home · tool-world decision learning (agent session)

## Question

When the price of decoder memory changes from world to world and the same six real compression actions stay fixed, does a reader trained on a few verified worlds choose the cheaper action on files from fresh families and unseen prices better than the strongest cheap scripted control that gets the same budget?

## Hypothesis

Which action wins depends on both the file and the price, and sometimes the winner reverses between two prices. A reader that predicts each action's encoded fraction from cheap byte statistics and combines it with exact priced memory can pick the right side of such reversals in a new family. A control that uses only file length and exact accounting may already be enough; this study asks whether content information adds anything, not whether learning is fashionable.

## Predictions

Main prediction (only this one answers the Question):

- On held-out families at unseen prices, the content-aware decomposed reader has lower mean normalized priced cost than the price-conditioned size-bin table that sees the same calibration outcomes, with a paired whole-group interval strictly favouring the reader.

Other predictions:

- The price-alone switch and the price-blind winner-frequency table both cost more than the decomposed reader.
- Removing the content columns, or shuffling them across calibration files, costs more than keeping them.

If supported, we do: test a second resource that costs deterministic decoder work and a serve-time trial-compression budget on a different project.

If not supported, we do: keep the size-bin table as the default, report how much headroom the oracle still leaves, and ask whether a serve-time trial of one cheap action closes it.

Gates (the run is broken if one fails; gates are not predictions): see the [protocol](../../tool_worlds/PROTOCOL.md#gates-a-failed-gate-is-a-broken-run-nothing-is-graded-then): hashes and disjointness, exact round trips with repeatable accounting, store costs one, sealed picks, at least one verified reversal, independent re-score, tests and template check.

## Method

```
for each public archive file of 64 B to 64 KiB in a pinned family:
    prices(world) = (bytes: 1, decoder memory: p per KiB)         # p changes per world
    for action in {store, zlib sized, zlib 512 B window, bz2 level 1, xz sized dictionary, xz 4 KiB dictionary}:
        blob = tag + encode(file); decode twice; require identical bytes and identical traced memory
        outcome(file, action) = (len(blob), peak decoder KiB)       # no clock anywhere
fit every chooser on 750 calibration files, all six actions each (equal budget); training prices {0, .03, .3, 3, 30}
choose(file features, p) for each test file and each test price {.01, .1, 1, 10, 100}; seal the picks
only then encode and decode the 1,200 test files and score cost = (bytes + p * KiB) / (n + 1)
compare by whole-group paired interval; report reversals, the p = 0 regression world, per-family means
```

The test families are Django gettext `.po` and `.mo`, Go assembly and Go test programs from the pinned [Python, Django and Go archives](../../codec_transfer/PROTOCOL.md). Calibration families are CPython C and headers, Django web assets and Go binary test data. The earlier codec studies used none of these classes and none of these content digests. Everything else (actions, accounting, split, counts, choosers, statistics, gates, smoke rule, stop rule) is in the [protocol](../../tool_worlds/PROTOCOL.md). Code: [`lab/tool_worlds`](../../tool_worlds/), [config](../../../configs/tool_worlds.yaml), [tests](../../../tests/unit/test_tool_worlds.py). Fixed controls include each constant action, the price-alone switch and two tables; the oracle is hindsight and not deployable. CPU, one thread, 2 GB, seed 0, no GPU, no network, no spend. Results go to `results/2026-12-16-tool-worlds-trial/`.

## Related

[Lossless tool routing](../refuted/2026-12-16-lossless-tool-routing.md), [matched feedback tool choice](../refuted/2026-12-16-matched-feedback-tool-choice.md), [world-paired learning](2026-12-16-world-paired-learning.md).
