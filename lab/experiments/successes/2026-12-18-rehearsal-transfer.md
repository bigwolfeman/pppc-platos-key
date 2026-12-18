# Experiment: Bounded rehearsal transfer

Status: success

Date proposed: 2026-12-18 UTC
Owner: PPPC home · last pre-migration study

## Question

Does interleaving 256 jobs before replay improve the eventual policy over one update per job on new simulated workspaces using a text bank disjoint from the rehearsal pilot?

## Hypothesis

[Closed own-policy simulations](../../spikes/matched-bit-refit/NOTES.md#own-policy-rehearsal--closed-simulation) favored spacing over immediate repetition. A longer stream with more opportunities to act after an update may compound the benefit, but reusing one-bit errors can lock in bad choices. The original 256 record size is fixed, not selected on this new comparison. The [second public text bank](../successes/2026-12-17-public-intent-transfer.md) has been seen in other studies of different policies, so this is a prospective intervention on held-out **assignments** and a disjoint pilot cohort, not unseen benchmark text or another domain.

## Predictions

Main prediction: the 256-record schedule improves held-out acceptance vs one update on the balanced, clean setting; 95% paired mapping-block interval above zero.

Other predictions: it beats eight immediate updates there at equal gradient count; the actor also gains in cumulative true practice acceptance over a single update.

If supported, independently test the same schedule on a different operation and a genuinely different language domain. If not, prefer a one-update baseline and identify whether replay corrupted the subsequent stream. If inconclusive, inspect blocked dispersion, changed actions, and whether a reliable bit is a plausible assumption. No tuning on this new calibration.

## Method

```
restore the pinned raw single-view public states and verify no normalized request overlap with the discovery data
permute earlier public training records; allocate new balanced and skewed local conventions
for every arriving job: choose once, receive only its acceptance bit, make one update
compare no additional work, seven immediate repeats, and seven passes over each completed 256-job buffer
save checkpoints; isolate the read process and seal greedy decisions before scoring the held-out rows
compare true cumulative and final success, rare choices, and gains and harms at matched observations
```

[Exact design](../../rehearsal_transfer/PROTOCOL.md). Simulation only. No new model calls, no private data, no paid services. The primary cannot establish that replay is optimal or works on unrestricted natural tasks.

## Results

[All curves, effects and audit files](../results/2026-12-18-rehearsal-transfer/summary.md). Each learner observed one bit from its own action on each of 1,232 arrivals. The primary 256-row schedule reached 225,491/394,240 vs 201,822 once and 192,626 with eight immediate updates. Compared to the equal-compute immediate schedule it gained 8.34 percentage points [7.82,8.87]. Practice decisions also improved vs once: 69,829/157,696 vs 63,150 (+4.24 pp [3.88,4.59]). The post-replay final evaluation is not a substitute for the latter measurement. In skewed clean work the simple learned frequency control reached 256,000, more than 229,936 for spaced. The 10% noisy skew comparison vs once was inconclusive.

## Verdict

supported — 256-row rehearsal minus one update +6.00 pp [5.56,6.42] on balanced clean held-out acceptance, all 32 mapping blocks positive, 60,216 corrected and 36,547 regressed across 394,240 simulated decisions on 3,080 held-out requests. New assignments and a disjoint pilot cohort, but not a new language domain. The primary includes more optimization steps, while the secondary comparison to immediate repetition equalizes update counts. Neither isolates the effect of elapsed time by itself.

## Updated hypothesis

Spend updates after collecting varied observations, rather than trying to force a single fresh correction into place. This strategy is a candidate for an offline consolidation stage, not a validated universal default. Next separate diversity from mere update recency with an equal-memory, equal-update shuffled or rolling buffer. Require usefulness vs a learned prior on new tasks, and price the harm on common choices as well as the benefit on unusual ones. No evidence here for letting the model generate its own ground truth.
