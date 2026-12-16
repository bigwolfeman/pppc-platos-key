# Experiment: Priced compression choice

Status: success

Date proposed: 2026-12-16 UTC
Date run: 2026-12-16 UTC
Algorithm: none, standard ridge regression and lookup tables ([policies](../../tool_worlds/policies.py))
Owner: PPPC home · tool-world decision learning (agent session)
Artifacts: [results/2026-12-16-tool-worlds-trial](../results/2026-12-16-tool-worlds-trial/)

## Question

When the price of decoder memory changes from world to world and the same six real compression actions stay fixed, does a reader trained on a few verified worlds choose the cheaper action on files from fresh families and unseen prices better than the strongest cheap scripted control that gets the same budget?

## Hypothesis

Which action wins depends on both the file and the price, and sometimes the winner reverses between two prices. A reader that predicts each action's encoded fraction from cheap byte statistics and combines it with exact priced memory can pick the right side of such reversals in a new family. A control that uses only file length and exact accounting may already be enough; this study asks whether content information adds anything, not whether learning is fashionable.

## Predictions

Copied unchanged from the planned file (commit `cd0a180`).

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

## Results

Full tables: [summary](../results/2026-12-16-tool-worlds-trial/summary.md), [result.json](../results/2026-12-16-tool-worlds-trial/result.json), [portable rows](../results/2026-12-16-tool-worlds-trial/rows.json.gz), [calibration outcomes](../results/2026-12-16-tool-worlds-trial/calibration.json.gz), [receipts](../results/2026-12-16-tool-worlds-trial/). Registered `cd0a180`, smoke `6abb479`. Every gate passed: 7,200 test encodings and 4,500 calibration encodings round-tripped with repeatable memory accounting, store cost exactly 1, 1,152 of 1,200 test files were verified reversals, the pure-Python re-score matched every paired mean, and the codec and tool-world tests pass.

Unit: 229 whole groups (1,200 files in 4 families; 96 gettext languages shared by `.po` and `.mo`, the rest directories or issue-number buckets). Calibration: 750 files in 4 other families, all six actions each.

- The decomposed reader cost 0.57199 of the uncompressed size on average over the five unseen prices, the size-bin table 0.57488, the hindsight oracle 0.56915. Paired saving vs the table +0.00289 [+0.00231, +0.00348] (697 file-price pairs cheaper, 461 dearer, 4,842 tied of 6,000). It closes about half of the table-to-oracle gap. Priced totals: 2,988,405 vs 3,045,804 at price 100 and 1,962,930 vs 2,012,354 at price 10 (−1.9% and −2.5%), but at price 0.1 the table was cheaper (1,745,848 vs 1,746,316) and at 0.01 the reader was 6,485 lower.
- Price alone is not enough: the best single action per world cost 0.61583 (the reader saves +0.04384 [+0.03852, +0.04874]); it picks the optimal action at both the cheapest and dearest price on 522 of 1,152 reversal files vs 756 for the decomposed reader and 733 for the table. The price-blind frequency table and the old default (zlib) cost 0.71782 and 0.72352, because they are ruinous at price 100 (1.52, 1.54 vs 1.00 for store).
- Content matters a little: size-only and shuffled-content readers cost 0.57470 and 0.57474, the same as the table; the real content columns saved +0.00271 [+0.00205, +0.00344] and +0.00275 [+0.00210, +0.00345]. The effect is not uniform: per family the reader beat the table on `.mo` (0.5796 vs 0.5873), assembly (0.5043 vs 0.5062) and Go test programs (0.7339 vs 0.7371) and lost on `.po` text (0.4701 vs 0.4689).
- Budget: with 50 or 100 calibration files per action the reader was worse than the table (−0.00486 [−0.00701, −0.00304] at 50, −0.00409 [−0.00599, −0.00241] at 100); it wins from 200 (+0.00191 [+0.00117, +0.00256]) and 400. This curve is descriptive.
- Regression world (price 0, old bytes objective): reader 0.48548, table 0.48664, zlib 0.49068, oracle 0.48274; total bytes 1,742,964 vs 1,748,880 vs 1,841,885 for the best single action at price 0. No regression there.
- The pre-registered conditional gap reader failed: mean cost 0.62549, worse than the table by −0.05061 [−0.05653, −0.04534] and optimal at both ends on only 60 of 1,152 reversal files. It was close at price 1 (0.4965) and bad at 0.01 and 0.1 (0.5553, 0.6082). Suspected cause, unverified: unbounded normalized gap targets from the high training prices dominate the least-squares fit.

## Verdict

supported: the content-aware decomposed reader was cheaper than the equal-budget price-conditioned size-bin table by +0.00289 [+0.00231, +0.00348] of file size over five unseen prices on 1,200 files in 229 groups from four fresh families. The practical gain is small (about half of a 0.0057 headroom to the oracle, 2 to 3 percent of priced totals at the high prices), the table is a strong cheap control, and the reader needs 200 or more fully measured calibration files before it helps.

## Updated hypothesis

What carries the result is price-aware exact accounting (table vs price-alone: +0.04095 [+0.03556, +0.04583]); content statistics add a small, heterogeneous increment on top, and a world-conditioned gap regression with raw cost gaps does not learn the reversal. Next: a pre-registered follow-up on fresh families and a changed price grid, with a bounded-target gap reader as the only new arm ([follow-up](../planned/2026-12-16-tool-worlds-fresh-prices.md)).

## Limitations

Only memory is priced; CPU work is not. Bzip2 memory is the documented formula, not a traced measurement. Costs are normalized per file, so many small files weigh as much as a few large ones. Groups within a language or app are correlated, so the 229 units are not independent projects. The conclusion is for the observed three projects (Python, Django, Go source distributions) and these four test families. Calibration reused the same 750 files for every arm, so arm differences are not seed spread. Not an official benchmark.

## Related

[Lossless tool routing](../refuted/2026-12-16-lossless-tool-routing.md), [matched feedback tool choice](../refuted/2026-12-16-matched-feedback-tool-choice.md), [world-paired learning](../planned/2026-12-16-world-paired-learning.md).
