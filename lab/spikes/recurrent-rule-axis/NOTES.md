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
