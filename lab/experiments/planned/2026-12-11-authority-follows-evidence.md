# Experiment: Authority follows evidence

Status: planned

Date proposed: 2026-12-11
Owner: PPPC home · next test, not scheduled

## Question

When a different source comes to satisfy the original reason for trusting a report, does a stored criterion help the actor switch correctly while preserving correct behavior when nothing relevant changed?

## Hypothesis

In the [fixed-source experiment](../successes/2026-12-11-reasons-across-actions.md), a pointer to the original source was sufficient in principle. A reusable criterion should matter when ownership of the relevant property can move. An instruction to switch is not a criterion.

## Predictions

Main prediction: a historical source plus its governing criterion solves more pairs of new decisions (one reassignment and one stability control, both correct) than the same historical source plus an unrelated matched detail, paired family interval above zero.

Other predictions: an independently extracted criterion improves joint success over the incident alone; exchanging the two criteria reduces success versus using the original criterion.

If supported, test retrieval under time, reversals and explicit supersession. If not, separate criterion extraction from present-state reading and tool use. If inconclusive, estimate the needed breadth before scaling. Do not change weights on these results alone.

## Method

```
construct fresh situations with two sources and at least two potentially relevant attributes
in matched worlds the past source, old answer and observations are identical, but the user's stated reason differs
store the same old answer and source with a criterion, unrelated detail or no rationale
independently fit a small explicit writer on development situations; freeze it, its inputs and the record before the test process
present fresh configurations: transfer the relevant attribute between sources, or move only a distractor attribute
counterbalance source display, vocabulary, values, actions and update salience; never tell the reader which kind of change occurred
require both members right; count false switches, persistence of stale authority, and distrust of conflicting unsupported reports
compare human-authored criterion, extracted criterion, old action, explicit pointer, opposite criterion and deterministic checker
resample whole scenario families, 10000 draws at seed 0
```

Example design, excluded from evaluation: a policy trusts the report that tests the actual shipping image. Moving the image between runners should switch trust; renaming the runners or changing test duration should not. Distinguish physical role, source identity, observed value and allowable action. Gold evidence must be independently checked and current. In the contrast with an irrelevant detail the criterion is additional information; do not interpret it as pure style. Separately compare a compact criterion against full feedback with the same information. Lock exact stimuli, simulation of state changes, cohort size and sensitivity, provenance, token budgets, writer failures, paired scoring, controls and rental ceiling before inference. Use public or synthetic material only.

### Method lock · 2026-12-12, before measurement

Use the [independent writer and matched-state protocol](../../authority/PROTOCOL.md). The main comparison is the reviewed criterion vs a matched irrelevant filing detail, with the same past source and incident, on 128 semantic switch/stay pairs across 64 scenario families. A second literal rendering and direct source selection are separate diagnostics. No new model outcome is implied by the CPU writer audit.
