# Experiment: Archived banking consolidation

Status: planned

Date proposed: 2026-12-14
Owner: PPPC home · external decision pilot

## Question

Does training a fast sidecar from four aligned views of past scored actions improve future decisions at ordinary single-pass inference on the Banking L2 and L3 streams?

## Hypothesis

The [matched synthetic study](../successes/2026-12-14-aligned-evidence-views.md) improved when the representations used for writing and reading were both averaged. A useful offline learner would retain that advantage without repeated inference. Recorded tool outcomes provide more realistic supervision, but policy drift and an unbalanced mix of working strategies may make the extra rehearsal ineffective.

## Predictions

Main prediction: four-view writing with one-view reading beats one view at both stages on the equally weighted mean of Banking L2 and L3 Hidden reward, paired window interval above zero.

Other predictions: four-view reading with single-view writing improves that same metric over a single view at both stages; two-view label exchange at both stages beats equally many views that change listing order only.

If supported, test a live streaming policy on an independent unexamined scenario with a native tool agent. If not, prefer the cheaper writer unless it demonstrably improves safety or both stages are required. If inconclusive, inspect the number of informative disagreements and recruit new domains rather than repeat the same windows.

## Method

```
verify earlier paired simulated task archives; use only pre-decision public tool observations and proposed actions
train from the two recorded serving scores per request; equally scored choices carry no preference
serialize time-appropriate memories for each tier; withhold all future prompts and test scores from fitting
cross one- and four-view training with one- and four-view reading in separate processes
use only one current prompt in single-pass mode; count actual parent calls
select an action and charge the original simulated reward for the exact selected action
compare to each original strategy unchanged and count gains, losses and tasks neither can solve
```

[External transfer protocol](../../field_views/PROTOCOL.md). This is adapted off-policy paired-log evaluation, not an official leaderboard result. Prior aggregate scores are already known. Only serving comparisons supervise the new selector. This changes cohort, labels and estimand from the pending synthetic four-answer test and cannot satisfy that prediction.
