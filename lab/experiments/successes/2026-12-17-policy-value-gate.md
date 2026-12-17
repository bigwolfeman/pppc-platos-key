# Experiment: Predict correction value

Status: success

Date proposed: 2026-12-17 UTC
Owner: PPPC · conditional promotion

## Question

If we have a second batch of verified outcomes, does predicting *benefit from switching* give lower excess work than classifying whether an input resembles the update's practice set?

## Hypothesis

Input similarity need not imply that the new decision rule works. A correction can be applied selectively by relating old and new gate margins to the actual cost difference. This can also fail if new-expression outcomes alone cannot reveal harm on the original support.

## Predictions

Main prediction: a single shared ridge applied on top of the domain guard reduces mean excess over unconditional domain-guarded promotion on the full matched grid, paired interval strictly positive.

Other predictions: the value guard beats an equally informed all-or-nothing deployment decision per learner within support; dropping the support check makes the same estimated correction more costly.

If supported, require an equal-price direct-gate update test. If not, measure the utility of just spending additional labels to improve the candidate. If inconclusive, inspect agreement and how many gate decisions could matter.

## Method

```
use earlier paid practice observations not selected for each 16-shot fit; never read earlier test outcomes
for each new switch candidate and its old baseline, learn a pooled conditional savings head on their disagreements
replay both with and without the input support test, and contrast simply refitting the original gate with 48 labels
seal before opening any costs of the independent mixed test grid
```

[Protocol](../../meta_gate/PROTOCOL.md). This uses an additional supervised batch compared with the domain-only control. The same physical evaluations serve the separate scope question.

## Results

[Details](../results/2026-12-17-policy-value-gate/summary.md). Value head: 3,223/4,608 optimal vs domain-only 3,243, yet less mean excess work. Saved 0.45 pp [0.19,0.70] vs validation-only. The unchecked alternative was numerically cheaper (7.46% vs 7.61%), a difference with no clear sign. No evidence of net payback.

## Verdict

supported — 0.242 pp [0.068,0.414] less mean excess work over domain-only activation; 22 of 32 streams better, 47 decisions improved and 67 worse. The improvement is small, involves extra reserved practice outcomes and does not imply a gain on correctness.

## Updated hypothesis

Loss severity matters, but this gain does not justify paying to collect additional returns here. Evaluate directly on operational costs and new task families. Do not use accuracy as a proxy for intervention value, or assume a support rule is always helpful.
