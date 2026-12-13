# Experiment: Evidence triggered replacement

Status: planned

Date proposed: 2026-12-13
Owner: PPPC home · fresh matched simulation

## Question

Does updating a small distribution over alternative rules only on relevant observations improve future decisions over global decay without a hurdle?

## Hypothesis

Strong accumulated evidence can coexist with a nonzero probability of change. A filter that allows changes between relevant observations and conditions on each new binary score may switch faster after a real change while preserving most stable decisions. Overreaction to transient feedback is a risk.

## Predictions

Main prediction: the change-aware filter beats the global unpenalized score on equally weighted second-half decisions, with a positive paired world interval.

Other predictions: allowing changes beats the identical static filter on already changed scopes; requiring a fourfold challenger lead improves stable-scope accuracy over the ungated change-aware filter.

If supported, require independent cross-domain tests with unknown scopes and different drift frequencies. If not, prefer the simpler global baseline and isolate the cost of abrupt noise. If inconclusive, use additional independently generated change processes. No user or benchmark decisions in this test.

## Method

```
use synthetic worlds 10000..10255, fresh under the earlier protocol, no repeat of a selected world
track a probability vector over three possible controlling signals in each explicitly supplied project
on arrival: mix with uniform, apply the logged action's hit/miss likelihood, normalize
compare most probable rule with a sticky incumbent, a static posterior and global evidence decay
report paired gains and losses, changed and stable splits, noisy and clean, and by switch timing
```

Use [the archived simulation design](../../scoped_retirement/PROTOCOL.md) with the same analysis, horizons, unobserved changes, permutations, project activity and noise regimes. Only the world seeds are new. Lock in advance: uniform initial probabilities; a 1/64 share reset to uniform before a project observation, zero elsewhere, static filter share zero; assume a 15% bit error, not fitted to the world. Model the reset as a mixture, not guaranteed change. Working in log space avoids numerical underflow. On a success, the chosen signal receives likelihood 0.85 and each alternative 0.15; reverse on a miss. Select argmax, ties lowest index. Add a sticky variant which keeps its previous selection (initially index zero) until a challenger becomes at least four times as probable as that incumbent. Compare to global unpenalized (half-life 64 tasks), also log local unpenalized. No learner sees true changes, test feedback or scores of unchosen actions. Always assess all 12 projects after each 12-row block. Pair over 256 independent worlds, six cells per world, 10,000 resamples seed 0, percentile 95%. If main interval overlaps zero the answer is inconclusive. Verify the two decay controls and generator on disjoint smoke worlds, normalization and an independent scalar update; archive complete test curves. No real benchmark claims, model calls, GPU or paid services.
