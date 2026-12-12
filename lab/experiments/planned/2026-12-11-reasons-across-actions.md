# Experiment: Reasons across actions

Status: planned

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
