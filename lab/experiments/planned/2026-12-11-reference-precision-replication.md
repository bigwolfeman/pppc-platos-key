# Experiment: Reference precision replication

Status: planned

Date proposed: 2026-12-11
Owner: PPPC home · deferred; no run scheduled

## Question

Across more genuinely independent rule families, does subtracting a same-rule history improve one-pass raw destination decisions after reset?

## Hypothesis

Repeated preferences may obscure useful responses to a change of input, but a four-observation estimate is noisy. If a general positive effect remains it will transfer to new functions without class balancing.

## Predictions

Main prediction: raw local subtraction increases accuracy over untreated name scores with a paired family interval above zero.

If supported, require retention and damage evidence before considering a gated correction. If not, stop using fixed local subtraction. If still inconclusive, leave it undeployed and prioritize a causal test rather than tuning on the trial.

## Method

```
qualify a larger set of unrelated new functions against the old inventory
freeze four unlabeled history readings; restart and sample eight new inputs without replacement constraints
apply unchanged subtraction to raw name logits; compare against the same calls without adjustment
resample whole functions and report both rescues and harms
```

Follow [the original protocol](../../local_reference/PROTOCOL.md), never duplicate its families. Observed family-difference SD 0.2584 implies roughly 582 independent families for a 3-point effect at 80% power under a two-sided normal approximation. Plan 600; this is sensitivity, not a cutoff or assurance. Six hundred templates for variations of four operations would not qualify. Require independent data, frozen test generator and budget review before funding. Lower priority than locating the measured bottleneck.
