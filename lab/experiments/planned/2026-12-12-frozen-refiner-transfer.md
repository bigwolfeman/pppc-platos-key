# Experiment: Frozen refiner transfer

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · secondary RSI track, not scheduled

## Question

Does a system that refines its own rule for choosing what to rehearse improve more on unseen harder Farm tasks than one that can update its notes but not its learning rule?

## Hypothesis

Different mistakes warrant different checks. A refiner that can change how it ranks and tests hypotheses may learn more transferable behavior than a fixed selector with the same evidence. A memory gain alone would not show recursive improvement.

## Predictions

Main prediction: on the unmodified SelfImprove-Bench Farm harder within-game holdout, final-minus-initial score gain is larger for an adaptive selector than for a fixed selector under matched refinement resources.

Other prediction: the adaptive selector's gain is also positive on unseen same-difficulty instances.

If supported, test whether the improved selector accelerates new learning after clearing task-specific notes, using a fresh independent stream. If not, prefer fixed consolidation over recursive changes. If inconclusive, preserve the initial and frozen final artifacts and plan additional independent schedules without inspecting holdouts for selection.

## Method

```
use the official Farm schedule and generated task manifests with the pinned benchmark
compare frozen initial, fixed-policy note updates, and a learner whose ranking policy can change
only the adaptive learner can change its choice of review signal, using earlier training evidence
share actor, memory limits, replay schedule and cap on total review and selection resources
save decisions and provenance; no feedback from read-only replay or evaluation reaches the updater
freeze final artifacts; evaluate initial and final on identical untouched holdouts
compute the paired difference of gains; report all official groups and failed trials
```

[Feedback boundary](../../introspection/PROTOCOL.md). No weakened or binary-choice Farm version qualifies. The [development spike](../../spikes/weak-spans/NOTES.md) is not a trial. The existing bridge does not implement a full RSI lifecycle. Restrict changes to a versioned controller choosing among predefined review operations; never let it modify grading, budgets or task access. A successful adaptive ranking policy is bounded meta-learning, not proof of open-ended recursive capability.

Before measurement, implement checkpoint/restore and holdout isolation; lock the actual public schedule, role models, intermediate selection test, metric aggregation, matched budget, seed replication, statistical rule, scope, smoke gates and cost approval. Use the original one-plan interface, not per-day interactive feedback. No run is authorized by this plan.
