# Experiment: Objective versus architecture bias

Status: refuted

Date proposed: 2026-12-16 UTC
Date run: 2026-12-16 UTC, plan commit 449b829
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

## Results

Tables, per-arm loss ratios and portable rows: [summary.md](../results/2026-12-16-neural-worlds-objective-versus-architecture/summary.md). Fresh roles: 1000 practice quads, 6000 fresh-family test cases (721 reversal pairs, 5279 stable). Reversal both-correct, mean of five initializations:

| Reader | Ordinary | DoD weight 4 | DoD weight 16 |
|---|---:|---:|---:|
| interaction | 0.341 | 0.393 | 0.353 |
| late fusion | 0.351 | 0.383 | 0.321 |
| additive (cannot interact) | 0.000 | 0.000 | 0.000 |

Public simulator 0.487, oracle 1.000 on the same cases. Paired differences over 721 cases (95% interval):

- Interaction, weight 4 minus ordinary: +0.0513 [+0.0305, +0.0732] (249 better, 155 worse, 317 tied). This reproduces the first study's direction on new practice and test roles.
- Late fusion, weight 4 minus ordinary: +0.0316 [+0.0086, +0.0552].
- Difference of gains at weight 4, interaction minus late fusion: +0.0197 [-0.0083, +0.0469] (the main prediction). At weight 16 the same difference is +0.0416 [+0.0130, +0.0707], but weight 16 was not the prespecified comparison and both readers are worse there than at weight 4.
- Weight 16 minus weight 4: interaction -0.0399 [-0.0605, -0.0200]; late fusion -0.0619 [-0.0824, -0.0413]. Weight 16 also raised regret (2.30 and 2.51 vs 1.69 and 1.56 at ordinary) and false reversals (0.099 and 0.090 vs 0.074 and 0.073).
- Architecture at ordinary loss, interaction minus late fusion: -0.0103 [-0.0311, +0.0103].
- Gates: additive reader exactly 0 on every reversal pair at every weight; oracle 1.0; final over first loss below half for interaction and late-fusion readers at ordinary objective (0.095 and 0.076) and falling for all; identity disjoint from all earlier roles; peak memory 865 MB.

## Verdict

can't tell — the gain from DoD weight 4 over ordinary is +0.0197 larger for the interaction reader than for the late-fusion reader [95% paired case interval -0.0083, +0.0469] over 721 reversal pairs (263 cases better, 242 worse, 216 tied). Second prediction supported: late fusion gains +0.0316 [+0.0086, +0.0552]. Third prediction not supported: weight 16 lowered both-correct for the interaction reader by 0.0399 [-0.0605, -0.0200] relative to weight 4.

So both architectures gained from the objective, the point estimate favors the interaction architecture, and the test was too small to separate the two; this is not evidence that architecture is irrelevant. The objective weight matters: more is not better, and a larger weight trades accuracy on the other cases for reversal pairs that it then also gets wrong. Limitations: one environment, one hidden mechanism, one late-fusion design among many, five initializations averaged inside cases (intervals do not carry initialization variance; interaction weight-4 initializations ranged 0.336-0.423), a 0/4/16 weight grid chosen before the run but not tuned, and the first study's practice data had the same distribution so this checks replication within the environment only. Not an official benchmark.

## Updated hypothesis

The DoD gain is mostly an objective effect (it appears for both fusion designs and replicates on fresh roles), with weight near 4 helpful and 16 harmful; architecture's share is at most a few points and unresolved. Before another architecture test, size it: about twice as many reversal pairs would be needed to resolve a 0.02 difference of gains at this noise. A better next step is a second environment with a different interaction form, where an exact scripted executor is not available, because here the structural fit beats every learned reader by 0.4-0.5.

## Related

[Matched-world reversal learning](../successes/2026-12-16-neural-worlds-matched-reversals.md).
