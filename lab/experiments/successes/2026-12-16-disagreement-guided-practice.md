# Experiment: Disagreement guided practice

Status: success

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

## Results

[Complete acquisition curve and grades](../results/2026-12-16-disagreement-guided-practice/summary.md). On the 1,536 harder decisions, choosing the situation by vote but leaving the rival random improved on uniform by +0.01935 [0.01181, 0.02840], 222 better and 11 worse. Choosing only the rival gave +0.00946 [−0.00043, 0.01799], 186 better and 58 worse, inconclusive. Joint selection versus situation-only was +0.00018 [−0.00340, 0.00360]. Maximizing predicted gap standard deviation lost to uniform by 0.09549. The direction-coverage control gave the highest observed harder mean; the interval against joint selection included zero.

## Verdict

supported: both choices by disagreement versus uniform after 32 verified pairs yielded +0.01953 [0.01244, 0.02793] mean d5 relative score. 225 tasks improved, 23 worsened and 1,288 tied. 21 streams were better, two worse and one tied. Reference successes were 245/1,536 versus 236/1,536. The inference unit is a whole stream, not an individual fork.

## Updated hypothesis

Disagreement over which action wins can guide practice on a tight budget. The results do not show that an ensemble is necessary: seeking small predicted differences or unusual directions might work just as well. Compare a single-reader margin and label-free alternatives on new opportunities before spending on a larger encoder.
