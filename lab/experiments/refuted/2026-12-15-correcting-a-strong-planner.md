# Experiment: Correcting a strong planner

Status: refuted

Date proposed: 2026-12-15 UTC
Owner: PPPC home · verified exceptions

## Question

Can a small neural correction learned from a strong planner's own verified alternatives improve it without increasing the number of plans constructed at inference?

## Hypothesis

[Resource-aware arithmetic](../refuted/2026-12-15-resource-aware-farm-challenge.md) beat the learner trained behind weaker rules. Replaying the strong policy's own errors could expose specific exceptions to its assumptions about future cash and land use. Retaining three unmodified proposals limits, but does not eliminate, harm.

## Predictions

Main prediction: replacing one predetermined expert proposal by its practice-corrected version improves mean executed relative score on a new harder Farm sample versus all four unmodified expert proposals, paired whole-task interval above zero.

Other predictions: the targeted correction beats a crop-only learned correction; the targeted correction beats substituting the same head trained behind the earlier weak prior.

If supported, test sequential updates and retention with permanently separated public audit streams. If not, inspect how many true improvements were available at the chosen forks before increasing capacity. If inconclusive, estimate necessary independent schedules from the fraction of changed profits and stop if the attainable gain is too small to justify practice.

## Method

```
lock disjoint catalogs and a fixed proposal slot before observing any new outcomes
on practice only, intervene at a decision within that strong proposal, then finish with that same policy
compare final returns including the three retained alternatives as the fallback for every intervention
teach a bounded adjustment from differences in best available return; no directional credit on ties
match all practice and inference budgets to controls, log verified opportunities and cost of admission
freeze weights, restart, construct three original schedules plus one corrected schedule without retrieval
submit once per method, charge full denominator, report regressions where the removed schedule mattered
```

The fallback is part of the learning target: improving a weak proposal below an already better available action has no value. This is an adaptation, not the official RSI schedule. Lock prior scaling, regularization of unchanged actions, training and test sizes, simulation budget, costs, controls and gates before execution. Do not reuse either archived test set to fit or select weights. No claim about neural language models or retention from this proposal alone.

[Locked protocol and code](../../strong_repair/PROTOCOL.md) (committed before smoke and trial; the only change after the lock was a one-line receipt-hash fix in the driver, made before any smoke result). Slot, arms, loss, sizes and seeds are fixed there. Weak-prior control: earlier learned correction on the engine head 0 (`weak_swap`).

## Results

[Tables, paired intervals and files](../results/2026-12-15-correcting-a-strong-planner/summary.md). On 128 new d5 farms, replacing expert head 0 by its fallback-aware corrected version changed 5 plans and improved 2 tasks, none worse: +0.00032 [0.00000, 0.00082] relative score. The crop-only and sham-inverted heads made no profit difference to the expert (inverted won the slot 1 time but never changed the submitted profit); the earlier weak head changed 3 d5 plans with no score difference. On 64 d3 farms the repaired head gained +0.01909 [0.00504, 0.03624] (9 better, 0 worse), but the same-sized weak swap gained +0.01006 [0.00246, 0.01975] and the difference between the two was +0.00903 [-0.00138, 0.02107]. The no-fallback control, trained on raw continuation profits, did better on d5 than the fallback-aware head: +0.00918 [0.00072, 0.02011] versus the expert, and fallback-aware minus no-fallback was −0.00886 [−0.01972, −0.00037]. Practice used 1,528 verified simulator runs (167 forks); only 19 forks had a difference in fallback-aware value and 13 of 64 tasks had any alternative that beat the retained three heads.

## Verdict

can't tell: the d5 mean paired relative score of the corrected-slot arm over the four unmodified expert heads was +0.00032 [0.00000, 0.00082]. The lower bound is zero, not strictly above it, so the predeclared rule does not support the prediction; with 2 of 128 tasks changed and no losses it is a tiny, not demonstrated, effect. The other predictions: targeted over crop-only is the same d5 interval (crop-only never differed from the expert, so this is no evidence for situation dependence); targeted over the weak-prior head is +0.00032 [0.00000, 0.00082] on d5 and +0.00903 [−0.00138, 0.02107] on d3. The no-fallback learned control was the most useful arm on d5, so the fallback-aware label did not help here. No regression where the removed head mattered (head 0 was the unique best expert head in 0 of 64 practice tasks). Caveats: one slot, one seed, 64 practice tasks, d5 practice shared with d3, heads 1-3 already captured the gains (head 0 was never the unique best head in practice, so the slot had little to lose or gain); this is a CPU Farm adaptation, not an official run or a language-model result.

## Updated hypothesis

With a strong planner and three retained proposals the fallback removes almost all learnable signal: only 19 of 167 forks (199 of 4,925 pairs) carried a direction. Next planned test: put the learned residual on the proposal that is most often the winner (or add a fifth/removed-fallback-free slot at equal inference budget) and train on raw continuation profit with fallback only in selection (the no-fallback arm's recipe), with enough independent practice schedules to estimate its gain; the d5 no-fallback gain (+0.00918, 11 better 0 worse) is the lead to replicate on new seeds. Stop unless that replicates, since the attainable gain (a few thousandths of relative score) is small relative to the practice cost.
