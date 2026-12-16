# Experiment: Matched-world reversal learning

Status: success

Date proposed: 2026-12-16 UTC
Date run: 2026-12-16 UTC, commit locking the protocol fd413c5 (amended efd48e7 and following)
Algorithm: none; objective and reader pseudocode in [PROTOCOL.md](../../neural_worlds/PROTOCOL.md)
Owner: PPPC home · neural worlds

## Question

In a fresh synthetic scheduling environment with hidden mechanics, does a small neural reader learn *when to reverse* its choice between two job batches better from verified practice that changes one constraint and keeps both batches fixed (with a mean + difference-of-difference objective) than from the same number of independently drawn worlds with ordinary regression, and is a learned reader needed at all next to a strong scripted comparator?

## Hypothesis

A job batch's profit is a sum of effects of its jobs interacting with the world's constraints (price x demand x duration, capacity contention, deadlines). A reversal is the interaction between the batch and the one constraint that changed. Matched quads cancel batch main effects, so a loss on the difference of differences concentrates capacity on the interaction. The [earlier plan](../refuted/2026-12-16-world-paired-learning.md) proposed this; a one-line change in how data are drawn could also be doing the work, so sampling and objective are separated. Hidden surcharges and overruns shift every reversal threshold, so a scripted comparator using posted rules should be good but not perfect; the question is whether practice can close that gap better than the comparator's rules already do.

## Predictions

Main prediction: for the neural interaction reader on fresh-family test cases, training on matched one-constraint quads with the mean + difference-of-difference objective yields a higher fraction of verified reversal pairs with both decisions correct than training on independently drawn worlds with ordinary regression at equal verification cost (paired over whole cases, interval above zero).

Other predictions:

- On the identical matched outcomes, the mean + difference-of-difference objective beats the ordinary objective for the neural reader on the same measure.
- No learned arm beats the public-information simulator (the exact executor without the hidden mechanics) on reversal pairs; a learned reader is therefore not shown to be needed.

If supported, run the objective-versus-architecture follow-up (the same objective in the linear controls, and an architecture without job-by-world interaction). If not supported, report which of data pairing, objective or reader capacity separates, using the same grid. If inconclusive, count how many reversal pairs and what share of initializations moved before adding practice.

Gates (broken run if one fails; not predictions): environment headroom and control gates on a disjoint dev split; training smoke gates (loss falls below half, learning rate grid has no divergence, interrupted training resumes bit-near-identically, saved reader reloads identically, memory below 2 GB); identity disjointness across all roles; ledger recheck; positive controls (oracle 1.0) and negative controls (fixed routines and world-blind reader exactly 0) on reversals. Full list in the protocol.

## Method

```
environment: two job batches A,B (5 jobs, DAG) + world (3 prices, 3 capacities, deadline scale)
             verified discrete-event execution; hidden surcharge + overrun absent from every descriptor
practice quad = (A, B, w, w')  w' = w with ONE constraint changed (matched)  or independent (random)
for arch in neural DeepSets | linear main | bilinear | cubic ridge, objective in ordinary | mean+DoD | shuffled DoD:
    train f(batch, world) -> profit on 4n verified cells (same cost for matched and random)
at test: per cell independently, choose A iff f(A,w) > f(B,w); no paired world visible
grade vs verified outcomes on reversal pairs (both correct), all cells, regret, false reversals
controls: oracle, public simulator (strongest scripted), structural fit (informed upper reference),
          posted formula, fixed routines, world-blind reader, shuffled pairing
```

Details, split, gates and decision rules: [PROTOCOL.md](../../neural_worlds/PROTOCOL.md), [split.json](../../neural_worlds/split.json), [config](../../../configs/neural_worlds.yaml). Code: `lab/neural_worlds/`, tests `tests/unit/test_neural_worlds*.py`. Primary budget 1000 practice quads (4000 verified cells), curve 250/500/1000/2000, five matched initializations, 6000 fresh-family and 3000 in-family test cases. One CPU thread. Practice outcomes are never selected by result. Test-set outcomes are not used to choose anything; learning rate and ridge alpha come from the disjoint smoke split.

### Amendments before the trial (dated 2026-12-16 UTC; no learned-reader outcome had been seen)

1. Hidden mechanics weakened after the first dev headroom gate failed with comparators only. 2. Learning rate 0.03 and ridge alpha 0.01/0.01/0.1 locked from the disjoint smoke split by the precommitted rules; the blind negative-control arm was excluded from the "loss below half" gate. Predictions were not edited. Details: [PROTOCOL.md](../../neural_worlds/PROTOCOL.md) amendments 1 and 2.

## Results

Full tables, per-constraint breakdown, curve, gates and portable rows: [summary.md](../results/2026-12-16-neural-worlds-matched-reversals/summary.md), `result.json`, `rows.json.gz`, `gates.json`, tiny init-0 readers in `weights/` (each about 15 KB, reload verified). Primary budget 1000 practice quads (4000 verified cells per data kind); 5 matched initializations; test cases are the independent unit.

Fresh families (6000 cases: 673 reversal pairs, 5327 stable, 0 ties). Reversal pairs with both decisions correct:

| Arm | Both correct |
|---|---:|
| oracle (positive control) | 1.000 |
| structural fit (informed upper reference) | 0.878 |
| public simulator (strongest public-information script) | 0.533 |
| neural, matched worlds + mean+DoD | 0.388 |
| neural, random worlds + ordinary (ordinary learning) | 0.351 |
| neural, matched worlds + ordinary | 0.311 |
| neural, matched + shuffled pairing | 0.344 |
| cubic ridge / bilinear / main-effect (matched + DoD) | 0.309 / 0.264 / 0.000 |
| world-blind neural, fixed routines (negative controls) | 0.000 |

Paired differences on reversal both-correct, fresh families (95% interval over 673 cases):

- Main: matched + DoD minus random + ordinary +0.0374 [+0.0149, +0.0597]; 229 better, 152 worse, 292 tied. Per initialization +0.083, +0.019, -0.021, +0.076, +0.030 (4 of 5 positive). Practice families (397 reversals): +0.0952 [+0.0660, +0.1249], 5 of 5.
- Objective on the same matched outcomes: +0.0776 [+0.0544, +0.1001].
- Matched sampling with ordinary loss minus random worlds: -0.0401 [-0.0571, -0.0232]. Sampling alone hurt.
- DoD on random worlds minus random ordinary: +0.0181 [-0.0059, +0.0422] fresh (can't tell); +0.0685 [+0.0383, +0.0992] in-family. Real pairing minus shuffled pairing: +0.0449 [+0.0226, +0.0672].
- Neural minus cubic ridge on the same data: +0.0793 [+0.0458, +0.1117]; minus bilinear +0.1239 [+0.0874, +0.1593]. Objective effect in the linear controls: bilinear +0.0223 [+0.0015, +0.0431], cubic +0.0267 [+0.0045, +0.0490].
- Neural minus public simulator: -0.1450 [-0.1869, -0.1022] on reversal pairs (188 better, 300 worse); in-family -0.0237 [-0.0811, +0.0343]. Minus structural fit: -0.4897 [-0.5251, -0.4535].
- All non-tied cells: neural DoD minus random ordinary accuracy +0.0018 [-0.0018, +0.0055], regret +0.0195 [-0.0531, +0.0898] (no gain on all cases). False reversals on stable pairs +0.0047 [+0.0004, +0.0090]. Neural accuracy 0.859 vs public simulator 0.816 (+0.0430 [+0.0331, +0.0528]), regret 1.71 vs 4.25.
- By changed constraint (fresh reversals), neural both-correct: price 0.480 (n=410), deadline 0.286 (114), capacity 0.215 (149); public simulator 0.544, 0.588, 0.463; structural fit 0.880, 0.860, 0.886.
- Curve (fresh, both-correct at 250/500/1000/2000 quads): matched DoD 0.363, 0.368, 0.388, 0.429; matched ordinary 0.353, 0.331, 0.311, 0.322; random ordinary 0.358, 0.333, 0.351, 0.341.
- Structural fit recovered h=(0.2,-0.2,0.2), kappa 1.5 against truth h=(0.2,-0.1,0.15), kappa 1.5.

Gates: all passed (identity disjointness, ledger recheck, reload equals retrain with maximum prediction difference 0.0, peak memory 1705 MB, oracle 1.0, routines and blind reader exactly 0).

## Verdict

supported — matched worlds with the mean + DoD objective beat random worlds with ordinary regression on fresh-family reversal pairs by +0.0374 both-correct [95% paired case interval +0.0149, +0.0597], 229 cases better, 152 worse, 292 tied of 673; four of five matched initializations agree, so the effect is small and the interval over cases does not include initialization variance (initialization spread for matched DoD alone was 0.345-0.467). Second prediction supported: objective on identical matched outcomes +0.0776 [+0.0544, +0.1001]. Third prediction held: no learned arm reached the public simulator on reversal pairs (0.388 best vs 0.533; interval of the contrast -0.1869 to -0.1022), so a learned reader is not shown to be needed for reversals.

The mechanism is the objective, not the matched sampling: matched sampling with ordinary loss was worse than random worlds (-0.040), and shuffled pairing lost 0.045 of the DoD gain, but DoD on independent worlds helped in-family (+0.069) and was undetermined on fresh families. Post hoc by changed constraint, the gain over random ordinary is largest on price changes (+0.047, versus +0.014 capacity and +0.033 deadline; intervals not computed). It does not appear in all-case accuracy or regret, and slightly raises false reversals.

Limitations: one synthetic environment with a single reader family and one fixed hidden mechanism; five initializations; the interval treats the initialization-averaged reader as fixed; DoD weight 4 was a single precommitted value; the neural reader loses to a scripted simulator on the exact pairs it was meant to learn, and only an informed white-box fit (which assumes the true mechanism class) comes near the oracle; cubic ridge contains the cost monomial among 815 generic terms; hidden mechanics and gate thresholds were adjusted once on dev with comparators only (amendment 1); the matched worlds change exactly one constraint, so conclusions concern single-constraint reversals. This is not an official benchmark.

## Updated hypothesis

Reversal skill is learnable from a few verified matched worlds only if the loss weights the interaction contrast, and the gain was largest for price changes (post hoc, intervals not computed); a scripted executor plus four fitted hidden constants beats the neural reader by a wide margin, so the learned reader is the right tool only where such an exact model is unavailable. Next: separate how much of the gain needs a job-by-world interaction architecture and how it scales with the DoD weight ([follow-up](../planned/2026-12-16-neural-worlds-objective-versus-architecture.md)).

## Related

[World-paired decision learning plan](../refuted/2026-12-16-world-paired-learning.md), [candidate familiarity spike](../../spikes/candidate-familiarity/NOTES.md).
