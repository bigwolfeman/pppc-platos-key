# Experiment: Exception aware replay

Status: planned

Date proposed: 2026-12-11
Owner: home learning follow-up, not funded

## Question

Does balanced replay of past ordinary and exceptional decisions select rules that prevent more future errors than equally costly ordinary-only replay?

## Hypothesis

An otherwise familiar rule can contain a rare, consequential exception. Spending all rehearsal on defaults can hide that benefit, as suggested by the [pilot](../refuted/2026-12-11-counterfactual-write-selection.md). A diverse rehearsal set should better approximate future mixed work.

## Predictions

Main prediction: under perfect routing and equal bank capacity, the mixed-rehearsal bank solves more later decisions on a balanced ordinary and exception audit than the ordinary-rehearsal bank (paired interval above zero).

Other prediction: the mixed bank fixes more exception decisions than it breaks relative to ordinary-only selection.

If supported, test whether the advantage survives real deployment frequencies and lexical routing. If not, favor retaining all verified exceptions externally over ranking them by simulated utility. An inconclusive interval does not justify a larger parameter intervention.

## Method

```
freeze new independent project streams; exclude the pilot families and all their variants
per stream, give each policy identical trusted scoped rules; store one third, ties by recency
use four earlier decision pairs per rule (with and without the supplied rule)
ordinary-only sees four ordinary; mixed sees two shared ordinary and two exceptions
rank by mean net rescue; also report recency, surprise, seeded random and unrestricted notes
on a later previously unseen ordinary and exception case per rule, force rule iff retained
score before feedback with the same checker and equal action budget for every policy
pair on case, average within stream, bootstrap whole independent streams for 95% interval
```

The balanced mix is a stress test, not a deployment prevalence estimate. Report separate rescues, regressions, total input tokens, ties, and cost. Require rights-cleared chronological sources, verifiable outcomes, and independent work items before running. Keep the same pinned 9B and seed 0. Gate on a written sample-size analysis using independent streams, an immutable source and checker manifest, and budget approval before scoring. More repeats of Cedar and Slate do not count. If suitable streams do not exist, do not run this protocol.
