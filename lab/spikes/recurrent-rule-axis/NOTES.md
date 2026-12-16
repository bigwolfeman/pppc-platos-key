# Recurrent rule axis

Mechanism diagnostic motivated by [Schutzeichel et al.](https://arxiv.org/abs/2612.21961), on the controlled delayed-instruction test only. Written while the measured training job was underway, before examining trial outputs. Not their continuous-time Bayesian model or a test of their equilibrium distribution. No sweep for a transition. Test what actually carries the rule between observing the earlier cue and evaluating the alternatives. Swapping the entire preceding history gives little localization; swapping one learned direction while preserving the other is more informative.

```
for every matched seed and recurrent training arm, reduce the state passed to the next decision to z=nᵀh/N
verify exact readout reconstruction from z with W,b,m and the candidate alone
use training pairs only to fit a unit axis from the average plus-cue minus minus-cue state difference
on primary audit pairs at delays 4–8, exchange just the projection onto this axis across partners
contrast exchange of the orthogonal projection, exchange of both, and no exchange
report both-correct and correctly oriented singles; no tuning of axis or selected seed on the audit
also run each cue through a deterministic blank distractor drive for 0..64 steps at zero nuisance
measure endpoint separation and local Jacobian spectral radius of the 2D map at both endpoints and at origin
```

The discrete tanh update is `z_next = nᵀ tanh(Wx + b + (2m)z) / N`. The Jacobian is `(2/N)nᵀ diag(1−tanh²) m`. A radius at the origin is not a stability test unless the origin is fixed; also report step residuals and avoid claiming a bifurcation. The axis is defined in the trained parameterization's Euclidean coordinates; a non-orthogonal factor rescaling can change it. Swaps are privileged diagnostic interventions, not available to the running system. This is a synthetic one-bit dependency, not evidence of context-free knowledge storage in one scalar.

## First diagnostic and follow-up

On 640 decisions at delays 4–8 the training mean-axis exchange changed correct answers from 640 to 0 in seeds 0 and 2, but **640 to 640** in seed 1. Swapping the perpendicular component gave the opposite pattern, and exchanging both failed all. Under a blank distractor sequence, one state in seed 1 visibly alternates. This calls for a check of phase versus excursion, not a general claim of one universal rule axis.

```
for all three fully trained seeds, define the mean axis on the 512 practice pairs and take its perpendicular
after subtracting the pooled training mean, split the perpendicular projection into sign and magnitude
compare exchanging only magnitude, only sign, and reflecting the sign on every case; hold the mean coordinate fixed
fit nearest centroids to signed and absolute perpendicular coordinates on practice, test on 4–8 distractors
track alternating signs under ordinary noisy distractors by comparing adjacent projected states on actual cases
under constant zero-noise distractors iterate 2048 steps from each rule, compare one- and two-step residuals
compute eigenvalue magnitudes of two-step Jacobian products at both endpoints
```

Keep the original pairing and all three seeds. Report all outcomes. A small residual plus local contraction is numerical evidence about a particular fixed point of the driven two-step map, not a global theorem. Synthetic noise and constant forcing differ. No refit of network weights, no new training sequences.

## What the interventions identified

[Computed diagnostics](phase.json). At 4–8 distractors, the fully adaptive networks all gave 640/640 correct decisions. Exchanging the training-defined mean axis alone gave 0, 640 and 0 correct decisions for seeds 0, 1 and 2 respectively. In seed 1, absolute deviation along the perpendicular from its training mean, rather than its sign, separated the rules. A scalar nearest-centroid classifier on that absolute coordinate got 640/640; the corresponding signed classifier got 445/640. These classifiers used practice labels, not terminal test answers.

| Intervene only on the centered perpendicular | Seed 0 correct /640 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Exchange magnitude, keep sign | 640 | 0 | 640 |
| Exchange sign, keep magnitude | 640 | 640 | 640 |
| Reflect sign on each example | 640 | 640 | 640 |

In seed 1 at the decision the minus-cue absolute projection spanned 0.499–0.573 and the plus-cue projection 0.000005–0.042. The last distractor flipped the sign in 320/320 minus and 277/320 plus sequences, so the sign is not itself a reliable rule code. These swaps intervene at decision time and isolate a coordinate sufficient to reverse the model here; they do not prove a unique representation, an oscillation frequency code, or that the whole trajectory must be exchanged.

Under deterministic repeated blank distractors, seeds 0 and 2 approached distinct fixed points. At step 2,048, seed 1 instead occupied **the same two-cycle in opposite phases**. One-step residual about 1.165, two-step residual zero to recorded precision; two-step Jacobian radius 0.218. The separation by magnitude on the tested short delays thus should not be called a pair of permanent attractors. A finite temporal computation can look like a stable category over a short observation window. This is an exploratory mechanism check, not an asymptotic training theorem, a natural-work result or an illustration of the paper's Bayesian phase transition.

Replay from root with project Python, `PYTHONPATH=.:src OMP_NUM_THREADS=1`, passing `lab/experiments/results/2026-12-16-delayed-rule-control` to `check.py` and no arguments to `phase.py` in this folder. `torch.load` uses weights-only mode.
