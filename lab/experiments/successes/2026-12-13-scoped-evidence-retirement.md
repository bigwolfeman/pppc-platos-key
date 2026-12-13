# Experiment: Scoped evidence retirement

Status: success

Date proposed: 2026-12-13
Owner: PPPC home · independent CPU mechanism test

## Question

On identical streams of logged decisions, is discounting by subsequent evidence in the same scope better than discounting by elapsed global work?

## Hypothesis

Time spent elsewhere need not invalidate a rare skill. Global decay can discard it even when its own evidence has not changed. Local decay may retain it but lag a calendar-time reversal. A fixed admission penalty could exaggerate this difference.

## Predictions

Main prediction: scope-local decay beats global decay on mean correctness after a change, paired world interval above zero, averaged equally over the two drift schedules and three noise regimes.

Other predictions: local decay improves retention on unchanged scopes, and its advantage over global decay shrinks when the admission penalty is removed.

If supported, compare a scope clock against explicit supersession using new application traces. If not, keep calendar-time decay as the simple reference. If inconclusive, test independently sampled scope definitions and differing recurrence rates. No tuning on these worlds.

## Method

```
for independent synthetic worlds and each fixed schedule and noise condition:
    produce one common log of choices from a uniform three-action logging policy
    learners see (scope, action, success bit), no correct action, change label or hidden time
    update evidence for the tried action only, with global, local or no decay
    evaluate every scope on separate unseen contexts after each logging block, never feed test results back
    split outcomes by scopes that never change versus those assigned to change; pair by world
```

[Simulation protocol](../../scoped_retirement/PROTOCOL.md). This isolates clocks and regularization. No real application, no LLM, no hidden benchmark policies or evaluator calls.

## Results

[Paired outcomes, rates and full archive](../results/2026-12-13-scoped-evidence-retirement/summary.md). Local vs global time: 1,076,622 vs 897,701 of 1,179,648 second-half decisions, 200,008 rescued and 21,087 lost. On unchanged projects 573,904 vs 465,038 of 589,824. Without the fixed margin: 1,108,745 vs 1,116,041, a reversal.

## Verdict

supported: +15.17 percentage points [14.52, 15.82] over 256 paired worlds with the registered admission hurdle. The effect shrinks and changes sign without that hurdle, −0.62 [−0.81, −0.42]. These are synthetic worlds with supplied project membership and shared random action logs, not an agent benchmark.

## Updated hypothesis

Separate the confidence needed to adopt a rule from the confidence needed to keep it. Preserve the incumbent during unrelated work and require relevant contradictory evidence to replace it. Compare change-sensitive updating against the strongest unpenalized decay control before transferring it to application logs.
