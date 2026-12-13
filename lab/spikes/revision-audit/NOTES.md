# Does a change in the distribution locate an error?

**Exploratory archive analysis only.** The new Farm trial stopped at a failed actor gate. Do not replace the failed trial or the unrun future test with these measurements. The [prior 9B reset study](../../experiments/results/2026-12-11-local-reference-transfer/summary.md) already contains unassisted and independently checked scalar scores for every one of eight queries per rule. It measures three-way single-token choices, not Farm actions or free-form introspection. No new model calls.

```
for each rule choose one of its eight cases to inspect, lowest index for exact ties
rank by JSD of the original vs checked distribution, low original gap, or entropy
compare to categorical disagreement alone (uniform within changed set), and the random expectation
score only then: did the actor initially err? did the informed reading fix or break the answer?
repeat for both plain and native chat and exchange ranker/target between them
count discrepancies on true and competing readings from the separate explicit-source experiment
```

The checked scalar is privileged information. Large movement towards an accurate second answer can trivially indicate a wrong first answer. The cross-interface test removes the shared score vector, not the shared model, correct number or questions. The last check deliberately includes unsupported evidence. No causal inference from looking at priors after a response; no promotion to memory. These tasks were inspected previously and no new verdict is assigned.

### Further exploration after inspecting JSD

JSD does not know the direction of a change. It includes cases where evidence *strengthens* the correct choice. After inspecting the above grid, also try `drop = prior_probability(original_choice) − revised_probability(original_choice)`, first changed action (fall back to first request), and disagreement with JSD as tie-breaker. Diagnose the same selector on earlier verified scope-cue and self-cue grids, and explicitly test whether a false audit value can make the probability drop larger than a true one. Use original binding and reversal together within one family, not repeated prompts as independent subjects. The alternate selector was discovered on the original archive after looking at performance; no selected performance constitutes a new confirmation.

## Results · post hoc, not the Farm verdict

The [new attempted trial](invalid/README.md) was invalid. These are computations on older, previously inspected data, not substitutes for direct introspection, span or future-memory measurements. One selection per group of eight previously scored problems. The second pass supplies the correct computed integer, not the destination, and is itself often correct. There is at least one initial error in every group. Each count is how often the method found one of those errors; **not** the fraction of all errors detected.

| Selector | Native chat /128 | Plain /128 |
|---|---:|---:|
| Lowest original top-two gap | 82 | 88 |
| Largest entropy | 79 | 86 |
| Largest JSD | 119 | 62 |
| First changed answer; first query if none | 122 | 126 |
| Largest probability drop for original choice | 128 | 126 |
| First query | 77 | 86 |
| Random expected | 81.875 | 81.125 |

The symmetric metric can rank a **confirmation** highly. For plain completion, 69/128 largest shifts did not change the answer, 67 of those increased its confidence, and only four of the 69 were initially wrong. Among chat's 128 largest drops, 126 were actually repaired. The drop rule selected **one of eight**, not all 655 wrong chat answers. It needs a checked second reading for every candidate; it is not a cheap pre-outcome detector. Its apparent advantage over the first flip is small or absent. Ranking in plain format and testing the corresponding chat errors found 106/128, and the reverse found 96/128, not perfect. No intervals are confirmatory on these reused cases.

Two more stress tests: choose a single display out of 24 within each original [scope](../../experiments/results/2026-12-11-latent-scope-transfer/summary.md) or [self-cue](../../experiments/results/2026-12-11-self-cued-rule-application/summary.md) family, converting the canonical answer to the displayed letter first. A true branch cue lets drop find 20/24 and 40/48 errors (only 20 and 41 families contained any), first flip 20 and 41. When the scope is inferred rather than given on the 48-family set, drop finds 24/48. Accepting the new choices on those 48 would fix 24 and break 17. With the separate [conflicting current field](../../experiments/results/2026-12-11-reasons-across-actions/summary.md), **false** evidence caused the larger fall in support on 122/128 cases, all initially correct. A signal of pressure on an answer cannot certify the source of the pressure.

Run `python lab/spikes/revision-audit/check.py` with the project environment. [Derived metrics](result.json) store triples `[initially wrong, fixed, broken]` plus cross-format and corruption controls. First-change fallback can select a wrong answer that remains wrong. Family order and ties are deterministic. No new model calls.
