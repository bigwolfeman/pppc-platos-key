# Experiment: Disagreement guided practice

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC home · sparse acquisition

## Question

When just one verified comparison can be made among eight new situations, does a committee's disagreement about which action wins buy more useful learning than uniform exploration?

## Hypothesis

In [one verified alternative](../successes/2026-12-15-one-verified-alternative.md), uniform selection beat the runner-up. [Direction coverage](../../spikes/coverage-transfer/NOTES.md) did not consistently improve on uniform in replay. Disagreement is different: it depends on which returns were actually verified. Sampling a decision where learned priorities straddle zero could expose a useful boundary. But equally good alternatives could consume the budget while a large avoidable mistake goes unexamined.

## Predictions

Main prediction: joint vote-disagreement selection improves mean executed relative score over uniform task and rival selection on fresh d5 tasks after 32 comparisons, with a paired whole-stream interval above zero.

Other predictions: disagreement when choosing the situation alone beats uniform on this endpoint; disagreement when choosing the rival alone beats uniform on this endpoint.

If supported, test the mechanism prospectively with frozen language-model features. If not, distinguish disagreement about sign from spread in value and examine whether the queried decisions had any consequences. If inconclusive, use between-stream dispersion and acquisition overhead before expanding. No selecting a more favorable checkpoint or loss to change the verdict.

## Method

```
partition fresh practice and held-out worlds into disjoint streams
for each new block of eight, expose legal options and a fixed policy action per situation
    compute disagreement and controls before opening either return
    commit one situation and one alternative per method and verify both full continuations
    teach only the method's own pair to its persistent reader and resampled shadow readers
save the single all-observations reader after 4, 8, 16 and 32 comparisons
restart without the committee; seal one action per test situation per checkpoint
verify full schedules and compare mean profits and relative scores using stream-level uncertainty
```

[Protocol, feedback constraints and gates](../../committee/PROTOCOL.md). This is a new task schedule in a public game, not an official benchmark submission, an LLM run or a test of forgetting.
