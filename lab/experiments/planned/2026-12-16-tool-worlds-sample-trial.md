# Experiment: Serve-time sample trial

Status: planned

Date proposed: 2026-12-16 UTC
Algorithm: none, standard method (trial compression of a prefix)
Owner: PPPC home · tool-world decision learning (agent session)

## Question

If the learned reader and the size-bin table cannot be separated on fresh families, is a cheap scripted alternative better than both: encode only the first 4 KiB of the file with every action at serve time and choose from the measured sample ratio and exact priced memory?

## Hypothesis

The [first](../successes/2026-12-16-tool-worlds-priced-choice.md) and [second](../refuted/2026-12-16-tool-worlds-fresh-prices.md) priced-choice runs left the content features' contribution unresolved (+0.00289 then +0.00078 against the table). Byte statistics are a weak proxy for compressibility; an actual encoder on a prefix is a direct measurement and needs no calibration, but it spends encoder work at serve time. The question is whether that spend buys cost reductions the calibrated arms cannot reach, and how much of the oracle headroom it leaves.

## Predictions

Main prediction (only this one answers the Question):

- On fresh families at fresh unseen prices, the sample-trial chooser has lower mean normalized priced cost than the size-bin table, with a paired whole-group interval strictly favouring the trial; it has lower cost than the decomposed reader too.

Other predictions:

- The advantage is largest where the reader lost before (repetitive text) and smallest on tiny files, where the prefix is the whole file.
- The sample-trial chooser is within the interval of the oracle on files smaller than 4 KiB, by construction.

If supported, we do: report encoder bytes spent per file and test a half-size prefix; stop adding byte statistics.

If not supported, we do: keep the size-bin table as the default and look at the headroom the oracle leaves at the dearest prices before any further learned reader.

Gates (the run is broken if one fails; gates are not predictions): the [protocol](../../tool_worlds/PROTOCOL.md) gates, a fresh manifest with at least 1,500 test files in at least 300 groups drawn from classes no run here or earlier measured, a pre-registered count of sample encoder bytes per file, and the same 750 calibration files for the calibrated arms.

## Method

```
for each fresh test file and each unseen price p:
    sample = first 4096 bytes
    for action a: ratio_a = len(encode(sample, a)) / len(sample); mem_a = bin-mean memory from calibration
    pick argmin_a ratio_a + p * mem_a / (n + 1)        # no decode of the sample, no use of the rest of the file
    seal the picks, then grade with the full six-action outcomes and the same cost
report encoder bytes spent on samples next to cost; whole-group paired intervals vs table, decomposed, oracle
```

No code or measurement exists for this plan. Everything not stated follows the protocol. CPU, one thread, no network, no spend.

## Related

[Priced compression choice](../successes/2026-12-16-tool-worlds-priced-choice.md), [fresh families, fresh prices](../refuted/2026-12-16-tool-worlds-fresh-prices.md).
