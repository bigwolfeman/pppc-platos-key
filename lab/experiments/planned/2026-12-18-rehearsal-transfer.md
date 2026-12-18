# Experiment: Bounded rehearsal transfer

Status: planned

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
