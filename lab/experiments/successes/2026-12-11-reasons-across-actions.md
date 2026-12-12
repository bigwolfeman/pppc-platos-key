# Experiment: Reasons across actions

Status: success

Date proposed: 2026-12-11
Owner: PPPC home · explanatory feedback

## Question

Does stating the policy behind a correction improve later decisions requiring a different action compared with recording only the corrected action?

## Hypothesis

An old action may be logically sufficient but difficult to reuse. Explaining why one of two sources is authoritative makes the invariant choice accessible when neither that reading nor that action can be copied.

## Predictions

Main prediction: in the changed-action stream, the old corrected action plus the source and its rationale yields higher new-action accuracy than the same old corrected action alone, with the paired family interval above zero.

Other predictions: the rationale improves over stating the source alone with the corrected action; a past intermediate reading beats the past action alone.

If supported, isolate how much is explained by the operational source identity, then test independent extraction of the useful part of the correction. If not, test whether the model can execute a known policy before training a writer. If inconclusive, estimate more independent tasks, not more displays. Never infer durable learning from in-context replay.

## Method

```
create pairs of possible policies for each scenario with identical old readings and distinct correct old actions
compare fixed records of the old correction only; render future standalone prompts using each record
use two changed actions per policy and a separate stability control, with entirely new readings
summarize correct decisions, fixes and regressions; resample whole scenarios, not requests
separately intervene on a current scalar before revealing the action lookup
```

[Locked methods](../../why/PROTOCOL.md). One selected previous incident per family; no historical outcome selection on the host. Controls include explicit source, reason without naming source, outcome-only rejection, irrelevant fact and false record. Current-value interventions and historical transfer are different questions. No host weight updates.

## Results

[All controls, rows and cost](../results/2026-12-11-reasons-across-actions/summary.md). Action plus source and rationale solved 189/256 changed-action requests vs 144/256 for prior action, 50 gained and five lost. On the same current case it solved both opposite policies 62/128 vs 23/128. Naming the source with the corrected action already solved 191/256. The verified past number without action got 160/256. A separate current-value activation copy rescued five decisions when correct but broke 81 when conflicting.

## Verdict

supported: combined explanation vs prior action +17.58 percentage points [12.50, 22.66], paired across 64 scenario families. This is a result for the combined record, not for rationale beyond the named source (−0.78 [−4.69, +3.13] on changes).

## Updated hypothesis

An explicit governing relationship is easier to reuse than a historical answer alone. We have not yet shown that the rationale matters when the same source remains valid. Next test independently extracting the governing criterion and applying it when a different source comes to satisfy it, with a stable-source control. Verify evidence before allowing it to override a correct action.
