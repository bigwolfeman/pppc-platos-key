# Can feedback from one plan replace a paired run?

Companion to the [return-trained switch](../return_gate/PROTOCOL.md). Locked before examining the new paid feature bank or trial outcomes. CPU only. No new model calls. The grader computes both outcomes for the other experiments. A separate step must write a log containing only observed costs, random assignment, propensity and public metadata before fitting; the fit stage must not read either hidden costs or test inputs. Predictions sealed with companion studies before test execution. This does not make the estimated signal itself a verified counterfactual.

```
for each stream replay random opportunities in the frozen uniform order
for each practice job select expert U ~ Bernoulli(.5) independent of features and outcomes
receive C = tick count of that expert's action only; record outcome, public row count N and repeat count Q
on strict action disagreements (regardless of true ties) use sign=+1 for U=0 or −1 for U=1
cost = 100*C/N; target = 2*sign*(cost − b); b=3*Q for centered and zero for uncentered
refit the same source-free centered ridge gate at fixed prefixes, then seal and grade
```

The control variate uses a simple public loop assumption of three VM instructions per row per query (not fitted, no knowledge of polarity). The estimator has conditional mean `100*(C0−C1)/N`; its sign is **not** an unbiased winner classification. Agreed actions carry no gate information. Baseline uses only N,Q, not the predicate percentage or syntax. On agreement the same action is served at either assignment. Uniform order is identical to the existing study; choice RNG per stream `default_rng(777100+stream).integers(0,2,size=48)`, one seed, one realization. Debit the observed physical ticks of exploration against the inherited choice as a separate diagnostic using evaluator-only data. Compare centered and uncentered (same draws), inherited frozen, exact paired sign method at half as many verified opportunities (same plan count, different distinct jobs and physical cost, not equal new rival budget). Also provide a paired reference on identical opportunities where possible. Checkpoints 4,8,16,32,48 observations; no novel words seen during practice. Calibration note: if exact branch values are inherited from semantic supervision it is not legitimate to describe the whole system as reward-only.

Smoke and split inherited, exact prediction seal and role isolation mandatory. Primary mean frozen minus centered fractional test regret on the matched wording at 32 of 48 logged jobs, 32 stream-paired 10,000-draw percentile interval seed 0. If strictly positive supported, strictly negative contrary, otherwise inconclusive. Include recovered/failed plan counts, amount of test savings net of randomized practice over/underspend, disagreement and false switches. No causal extrapolation to different logging policies. All results conditional on the earlier policy, paired semantics, stylized SQLite task and frozen rendering. No trial decisions rely on an unseen alternative. Paired comparator sees both verified plan costs. Keep masked paths and access tests, and run clean smoke first.
