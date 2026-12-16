# Experiment: Matched-world reversal learning

Status: planned

Date proposed: 2026-12-16 UTC
Algorithm: none; objective and reader pseudocode in [PROTOCOL.md](../../neural_worlds/PROTOCOL.md)
Owner: PPPC home · neural worlds

## Question

In a fresh synthetic scheduling environment with hidden mechanics, does a small neural reader learn *when to reverse* its choice between two job batches better from verified practice that changes one constraint and keeps both batches fixed (with a mean + difference-of-difference objective) than from the same number of independently drawn worlds with ordinary regression, and is a learned reader needed at all next to a strong scripted comparator?

## Hypothesis

A job batch's profit is a sum of effects of its jobs interacting with the world's constraints (price x demand x duration, capacity contention, deadlines). A reversal is the interaction between the batch and the one constraint that changed. Matched quads cancel batch main effects, so a loss on the difference of differences concentrates capacity on the interaction. The [earlier plan](2026-12-16-world-paired-learning.md) proposed this; a one-line change in how data are drawn could also be doing the work, so sampling and objective are separated. Hidden surcharges and overruns shift every reversal threshold, so a scripted comparator using posted rules should be good but not perfect; the question is whether practice can close that gap better than the comparator's rules already do.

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

## Related

[World-paired decision learning plan](2026-12-16-world-paired-learning.md), [candidate familiarity spike](../../spikes/candidate-familiarity/NOTES.md).
