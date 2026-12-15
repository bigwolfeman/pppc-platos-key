# Experiment: One verified alternative

Status: planned

Date proposed: 2026-12-15 UTC
Owner: PPPC home · minimum practice feedback

## Question

With only one extra verifiable outcome per practice farm, does a uniformly sampled rival teach a better frozen-activation policy than always using the original planner's next choice?

## Hypothesis

[A retrospective replay](../../spikes/one-more-action/NOTES.md) recovered much of the return gain with a random rival but not the runner-up. The original examples were selected at several times per farm; shifting to one event may remove important contrasts. A random rival may cover a broader action set, but its wins need not inform the most consequential decisions.

## Predictions

Main prediction: the uniform-rival reader beats the runner-up reader in mean executed relative score on fresh d5 worlds, with a positive paired task interval.

Other predictions: its return beats a single-observation inverse-propensity control on those same tasks; it improves on the fixed routine at d5.

If supported, make sparse uniform comparison the baseline in a different domain. If not, look at action coverage and missing contrasts before expanding replay. If inconclusive, assess variability over practice streams rather than repeating this held-out schedule. Do not select a lucky mask or a preferred depth after grading.

## Method

```
freeze fresh public tasks, the decision time, uniform challenger and independent logging coin before practice grades
run original plan and at most one alternative per experimental learner per training task
compare a verified direct preference to a one-outcome estimate from only the randomized logged action
fit the same stage and penalty of the frozen activation readout without evaluation outcomes
seal each action and all scores before playing the held-back interventions
compare returns, reference successes, coverage, policy changes, and actual branch counts
```

[Locked implementation and controls](../../one_dream/PROTOCOL.md). This is an offline comparison of information budgets and a new activation extraction, not an official RSI run. Same fixed policy before and after the intervention, no update of any parent parameters.
