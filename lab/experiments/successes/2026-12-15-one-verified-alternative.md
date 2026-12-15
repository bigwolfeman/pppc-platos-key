# Experiment: One verified alternative

Status: success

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

## Results

[Score tables, exposure and receipts](../results/2026-12-15-one-verified-alternative/summary.md). The random-rival sign readout attained 19/128 d5 reference profits, versus 12/128 trained against the runner-up. Its mean relative score also exceeded the single-observation control (+0.03059 [0.00823, 0.05256], 60 better, 23 worse) and the unchanged rate policy (+0.12959 [0.10831, 0.15009], 111 better, nine worse). The gap target, rather than the sign, gave a further descriptive improvement (+0.02472 [0.01312, 0.03768], 40 better, 12 worse vs random sign). The one-observation arm reached 22 references, more than the random sign policy despite lower mean score.

## Verdict

supported: on the 128 harder tasks the uniform rival beat the runner-up by +0.09543 [0.07279, 0.11924] mean paired relative score (0.75099 vs 0.65556). There were 87 improvements, 19 regressions and 22 ties. The same direction held at d3 (+0.11895 [0.07717, 0.16327]). The scope is one sampling design, training draw and simulator, not universal superiority of random search.

## Updated hypothesis

Sampling for informative coverage may be different from sampling for immediate reward. Preserving a verified value difference may matter more than a binary preference, but the gap comparison also retains nine ties. Test cheap targeted exploration against uniform alternatives in a different, independently verifiable task. Compare the same magnitude target on crop-only and contextual features before crediting contextual learning.
