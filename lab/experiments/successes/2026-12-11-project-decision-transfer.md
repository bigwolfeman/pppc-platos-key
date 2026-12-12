# Experiment: Project decision transfer

Status: success

Date proposed: 2026-12-11
Owner: home learning handoff
Date run: 2026-12-11 (America/Chicago)
Artifacts: [scored rows and controls](../results/2026-12-11-project-decision-transfer/summary.md)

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

## Results

Automatic rule retrieval solved 18/24 ordinary decisions vs 9/24 unaided. It repaired 10 errors and broke one correct choice. It solved both opposite versions of 7/12 workflows, vs 0/12 without memory. The scopes were opaque project names; corresponding actions, order and request text were identical across twins. A project-blind rule cannot pick both correctly. See [all paired comparisons](../results/2026-12-11-project-decision-transfer/summary.md) and [reproduction and cost](../results/2026-12-11-project-decision-transfer/reproduction.md).

| Context | Ordinary | Both ordinary twins | Exceptions | Ordinary prompt tokens |
|---|---:|---:|---:|---:|
| None | 9/24 | 0/12 | 8/24 | 2,446 |
| Recent rule | 11/24 | 1/12 | 9/24 | 2,806 |
| Retrieved incident | 18/24 | 6/12 | 6/24 | 2,812 |
| Current instruction bank | 20/24 | 8/12 | 18/24 | 8,038 |
| Automatic rule | 18/24 | 7/12 | 18/24 | 2,808 |
| Forced relevant rule | 17/24 | 7/12 | 18/24 | 2,824 |
| Wrong project rule | 3/24 | 0/12 | 17/24 | 2,824 |

Automatic routing found the applicable rule 23/24 times on ordinary decisions and 24/24 on exceptions. All six ordinary automatic mistakes occurred with the right rule present. The one abstention was correct, while forcing the rule there failed. The full bank gained four decisions over automatic and lost two. This gap is uncertain. On exceptions, the two projects share the same override, so the opposite rule is not a negative control for that subset. Rules explicitly include exceptions that the incident alone need not state. Do not infer a format advantage at equal information.

After an announced reversal, the updated ledger got 8/12 vs 1/12 stale (8 fixed, 1 broken; +58.3 percentage points [8.3, 100.0]). On unchanged families, both got the same 10/12. These measure supplied updates, not autonomous detection. All 432 rows reconstructed. None of the ordinary primary-arm logits tied for first; ties elsewhere follow first maximal label order. E1 scored 346 unique prefixes (50,140 tokens) in 8.13 seconds, 18.21 seconds for the invocation.

## Verdict

supported. Automatic vs no memory: 18/24 vs 9/24; +37.5 percentage points, paired 95% family bootstrap [+16.7, +58.3]. This concerns 12 synthetic families with supplied rules, not a trained agent or general coding performance.

## Updated hypothesis

Explicit scoped rules affect decisions after context reset; retrieving the right text is not enough to guarantee correct application. Use the full current bank as the accuracy comparator and a single retrieved rule as the cheaper comparator. The [write-selection experiment](../refuted/2026-12-11-counterfactual-write-selection.md) tests a tighter store.
