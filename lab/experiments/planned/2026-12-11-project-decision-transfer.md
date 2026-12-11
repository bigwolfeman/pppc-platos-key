# Experiment: Project decision transfer

Status: planned

Date proposed: 2026-12-11
Owner: home learning handoff

## Question

Does retrieving a verified, project-scoped lesson improve the next action on a new work item after a context reset?

## Hypothesis

The same request can require opposite procedures in different projects. Selecting an applicable prior from past corrections should resolve ambiguity that the frozen base cannot resolve consistently.

## Predictions

Main prediction: automatic lexical lesson retrieval has more correct initial ordinary decisions than no memory, with a paired family interval above zero.

Other predictions: the forced applicable rule beats the opposite project's rule. Superseding an obsolete rule beats deliberately retaining it on changed tasks.

If supported, test which records deserve scarce slots. If not, use the forced-vs-automatic gap to separate addressing from rule use. A tied interval is inconclusive; add independent task families, not resampled paraphrases.

## Method

```
on pinned Qwen3.5-9B, seed 0, freeze one history for both projects per family
use 12 families; score every ordinary first audit item, not a screened subset
present the identical three actions with each context arm; choose argmax label
verify resulting toy state; pair on item; resample 12 entire families for 95% intervals
report exception, changed and unchanged later decisions separately
```

Use the [test register](../../decision_replay/DESIGN.md) and full arm specification in the handoff. Controls: recent record, lexical raw episode, curated instruction bank, forced correct lesson, wrong twin, stale policy. No online test feedback. The supplied lessons are structured supervision, not inferred skills. Gates: no leakage of labels or future outcomes, same option ordering, independent prefixes, one valid action, no wrong-project data except the deliberate control, and a complete paired grid. Pilot subsets and tiny models are not verdicts.
