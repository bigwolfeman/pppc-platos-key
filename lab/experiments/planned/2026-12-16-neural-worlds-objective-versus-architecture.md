# Experiment: Objective versus architecture bias

Status: planned

Date proposed: 2026-12-16 UTC
Algorithm: none; same objectives and readers as [PROTOCOL.md](../../neural_worlds/PROTOCOL.md)
Owner: PPPC home · neural worlds

## Question

In the [matched-world study](../successes/2026-12-16-neural-worlds-matched-reversals.md) the mean + difference-of-difference (DoD) objective raised reversal accuracy, but only the neural reader with the world fed into every job encoder showed a large gain; linear controls gained little. Is the gain an effect of the objective, of an architecture that couples each job with the constraint, or of both?

## Hypothesis

DoD upweights the batch-by-constraint interaction. A reader can exploit that only if it can represent job-level interactions with the world. A reader that fuses world and batch only after pooling can represent interactions less flexibly, so it should gain less from the same objective; an additive reader cannot reverse at all whatever the loss.

## Predictions

Main prediction: on fresh-family test cases, the gain in reversal both-correct from DoD weight 4 over the ordinary objective (matched practice) is larger for the interaction reader than for the late-fusion reader, as a paired difference of gains over whole cases with interval above zero.

Other predictions:

- The late-fusion reader also gains from DoD over ordinary (interval above zero), so the objective matters beyond the architecture.
- Raising the DoD weight from 4 to 16 increases both-correct for the interaction reader.

If supported, the objective is the portable part and the interaction architecture is the amplifier; the next test is a second environment. If not supported, report which factor carries the effect and stop adding objectives. If inconclusive, add practice quads before more arms.

Gates (not predictions): the additive reader gets exactly 0 on reversal pairs (an architecture that cannot interact cannot reverse); oracle gets 1.0; losses fall below half for every reader; identity disjointness from every earlier role; ledger recheck; disjoint tiny smoke of the follow-up pipeline.

## Method

```
fresh roles: practice 1000 matched quads (75000000), test 6000 fresh-family cases (76000000)
for arch in interaction | late_fusion | additive:                # world meets each job | only the pooled batch | additive
    for lam in 0 (ordinary) | 4 | 16:                              # DoD weight, loss = ordinary + lam * DoD^2
        train 5 matched initializations on the same practice outcomes (lr 0.03, 400 steps, as locked before)
        read each test cell independently
grade reversal both-correct; paired whole-case bootstrap; difference of gains between architectures
```

Same environment constants, same hyperparameters as locked for the first study, no tuning for this follow-up. Interval: 10,000 whole-case draws, `default_rng(0)`; initializations averaged within case. No new comparators beyond oracle and public simulator. Code: `stages.followup`, `configs/neural_worlds.yaml`.

### Amendment 1 · 2026-12-16 · after the disjoint pipeline smoke, before the full run

The smoke (80 practice and 200 test quads at disjoint role seeds 77000000 and 78000000, 30 steps, one initialization) ran end to end with peak memory 724 MB. The gate "loss below half" cannot apply to the additive reader under DoD, which cannot fit an interaction term, so it is restated: every reader's loss must fall, and the interaction and late-fusion readers at the ordinary objective must fall below half. Predictions unchanged.

## Related

[Matched-world reversal learning](../successes/2026-12-16-neural-worlds-matched-reversals.md).
