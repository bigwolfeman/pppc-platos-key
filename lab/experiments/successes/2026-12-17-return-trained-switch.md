# Experiment: Return-trained switch

Status: success

Date proposed: 2026-12-17 UTC
Owner: Home learning · addressing

## Question

Can a gate trained only on verified consequences of new jobs improve the existing activation policy without new polarity tags, equivalent restatements or updated value weights?

## Hypothesis

The earlier [automatic switch](../successes/2026-12-17-activation-addressing.md) failed on alternate wording even though forcing its negative branch worked. When two frozen branches disagree, their relative realized costs may teach which one should own this region of activation space. Prior semantic supervision of the inherited values is a real requirement. A direct policy or a trivial constant might already explain the gain.

## Predictions

Main prediction: a ridge gate taught from actual plan rankings on uniformly sampled comparisons reduces mean fractional excess cost vs the frozen gate on new jobs in the same two expressions. Require a strictly positive paired stream interval for savings.

Other predictions: the gain exceeds the best single branch selected on those same observations; it also transfers to the two withheld expressions without any additional practice.

If supported, test whether the extra verification can pay and whether the method works when some fixes are missing. If not, distinguish scarce useful disagreements, bad instructions and bad value experts. If inconclusive, quantify headroom and stability by number of observations before considering scale.

## Method

```
freeze a gate and two previously acquired values per stream; precompute layer-15 states without query grades
observe a fixed set of real comparisons on unpaired new jobs
if experts disagree and costs differ: label the better expert from executions alone
fit one affine switch, leave value parameters byte-identical, restart, decide unrelated new cases without pair, phrase or labels
seal every strategy then execute both alternatives and compare operational savings and failure modes
```

[Precommit](../../return_gate/PROTOCOL.md). Original and paraphrase tasks measured separately. Same sealed bank as [disagreement budget](../refuted/2026-12-17-disagreement-budget.md). No claim of unsupervised discovery of the original experts.

## Results

[All budgets and caveats](../results/2026-12-17-return-trained-switch/summary.md). At 16 uniform comparisons: 816/1,024 optimal on practiced expressions vs frozen 639 and the practice-selected constant 635. Gain vs constant 5.85 pp [4.05,7.76]. On unpracticed “meet/fail the condition” 730 vs 642 frozen, 3.96 pp saved [1.59,6.33], but not better than a constant with confidence. The pre-existing “match/violate” control was harmed (642 vs 905, all 32 streams down). A global replacement is not supported.

## Verdict

supported — 6.86 pp [4.60,9.05] less mean fractional excess work on the two practiced forms, 244 jobs improved and 67 worsened among 1,024, 27 of 32 streams up. This is a local action-selection gain, not verified net savings after learning.

## Updated hypothesis

A gate can be acquired by observing action consequences when the experts supply a meaningful disagreement. Activation must also be scoped: the same learned vector lost on the old template and does not consistently generalize to new ones. Test admission vs unconditional replacement, measuring both costs and spread over mixed expressions.
