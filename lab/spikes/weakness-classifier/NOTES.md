# Can a small readout detect a useful correction?

Exploratory analysis of previously inspected scores only. No new actor calls, held-out benchmark or efficacy verdict. Fix the comparison before computing it. Use temperature-one probabilities over the three named candidate actions, not full-vocabulary token likelihood. The public choice is the first argmax. For an original choice a and actual second-pass choice b:

```
S = -log P_before(a)
D = P_before(a) - P_after(a)
R = 1[b is correct] - 1[a is correct]
```

R is a **retrospective signed gain** for that particular alternative, not a pre-outcome feature, not the best possible regret, and not a claim that the second answer is right. R=0 includes two wrong answers. Compare on these existing Qwen 9B grids:

- [Independent functions](../../experiments/results/2026-12-11-local-reference-transfer/summary.md), all primary inputs, native chat and plain separately, before/after a verified intermediate value. Four leave-one-domain-out folds per interface. No pooling as independent replications.
- [Moving authority](../../experiments/results/2026-12-11-authority-follows-evidence/summary.md), all semantic rows, criterion with history vs the same criterion with history removed. No new facts. Two folds, software vs daily.
- [Conflicting evidence](../../experiments/results/2026-12-11-reasons-across-actions/summary.md) as a stress check only: apply a readout fitted on the verified chat grid to both a true and false supplied field, never train on the conflicts.

```
for each original family, inspect one item with the highest risk score
compare S alone, D alone, first change of winner, and ridge(S,D,changed) fitted on other domains
measure initial errors found and realized repairs and regressions on those same picks
separately estimate E[R | features, winner changed] from past labeled disagreements outside the target domain
compare a positive predicted gain gate vs accepting every alternative or only a higher top probability
report all arms including ties or zero improvements, and behavior on conflicting evidence
```

Fit small ordinary ridge readouts with centered features scaled only on training rows, unpenalized intercept and fixed penalty 1, no tuning. Report error ranking over all rows and within disagreements (where the disagreement flag is constant). Report changes as fixes and harms, paired uncertainty by resampling whole families with predictions frozen, not an interval over fitted learners. Reader predictions were archived before this code but prior aggregate results are known. A result here is only a diagnostic. The extra evidence and second pass must be paid for to compute D. The direct action classifier can be evaluated without any production update. Examples with conflicting evidence are paired counterfactual views, not extra independent tasks.

## Findings · 2026-12-12

One check per family, first maximum on ties. A hit means the original answer was wrong, *not* that the alternate repaired it. The same 1,024 queries were measured under two interfaces; they are not independent data. In the no-new-fact comparison the second pass has the same governing criterion and removes the old incident. Neither comparator is blind to the new reading except S. This reuses old scores, it does not fix the [invalid Farm attempt](../revision-audit/invalid/README.md).

| Initial errors identified | Native chat /128 | Plain /128 | Remove old incident /64 |
|---|---:|---:|---:|
| Groups with any error | 128 | 128 | 54 |
| Expected random hits | 81.875 | 81.125 | 23 |
| S: −log of original winner probability | 75 | 85 | 41 |
| D: support lost by the original winner | 128 | 126 | 51 |
| First changed answer, fallback first | 122 | 126 | 52 |
| Out-of-domain ridge on S, D and flip | 128 | 126 | 51 |

On the **same decisions selected by D**, R was positive / negative / zero for 126 / 0 / 2 (native), 114 / 2 / 12 (plain) and 48 / 6 / 10 (no new fact). Among those last 64, S selected 36 positive, 3 negative, 25 zero. First change selected 49 positive and 5 negative. The error readout did not improve the count of original errors found by D; this is not an equivalence test. The full [result](result.json) reports ties, AUROC and counts. The constrained three-way scores cannot measure full-vocabulary span likelihood. In particular, high S is just low top probability; for a greedy three-choice decision it cannot exceed log(3).

**Triage is not authorization.** Across all 256 no-new-fact decisions the compact version changed 96 answers (+78/−18). The second ridge model, trained on the other domain to predict positive signed gain, approved 91 (+74/−17). An untrained higher-confidence rule approved 49 (+44/−5). Costs of rejecting a correction and damaging a good answer need not be equal. On a separate archive the gain model fitted on verified chat outcomes approved all 86 changed decisions induced by an incorrect field; all 86 were regressions. No classifier in this test establishes source reliability. Prevent an untrusted update from becoming a permanent rule.

For a future use case, target a *verified*, context-specific change in utility rather than an unconstrained self-diagnosis. First test fixed signals, then compare a frozen-state linear probe against those signals on independent traces, without access to future evidence when making a pre-action alarm. A model-internal adapter would need an advantage over these simpler controls. No weight training or new model calls here.

Reproduce with `python lab/spikes/weakness-classifier/check.py` and `python -m pytest tests/unit/test_weakness_classifier.py -q` in the activated environment. [Code](check.py) reads the three linked archives only.
