# Within-request sensitivity to advice

Exploratory reanalysis after the independent review. All archived results and some contrasts were already examined. Not a new benchmark trial or within-run replication. Use the [self-cue grid](../../experiments/results/2026-12-11-self-cued-rule-application/summary.md) as a stress test: each underlying request has six equivalent answer orders. **Orders are not repeated stochastic attempts with identical tokens.** A pre-choice state shared across the six orders cannot distinguish their outcomes. See also the [archival direction check](../revision-audit/NOTES.md).

```
group by workflow, binding and scope; keep all six orders, including consistently right and consistently wrong cases
fix the original winning letter before inspecting its new probability under each second pass
compare S, directed probability loss, one-vs-rest log-odds loss, JS and a binary change flag
calculate pooled, within-request macro and pair-weighted AUROC for initial error; report the eligible denominator
compare first change vs one selection by each score on all groups and tally verified fixes and damage
run true, opposite, neutral rewording and actor-inferred cues separately
also compare D and log-odds at the original eight-query audit budget on the old scalar grids
```

The log-odds formula is the change of the winning logit minus logsumexp of the rest; no near-one probability clipping needed. It is not a calibrated Bayes factor. An oracle cue is privileged, the false cue deliberately contradictory, the neutral cue a rewording, not a statistically independent placebo. Gains are measured only for the archived second reading; no future-memory gain is inferred. The original score uses exact first-maximum ties. No model fitting or inference.

## Result · 2026-12-12

The 48 families give 192 requests (two scopes and two action bindings per family), six presentations per request. **91** were right on every order, **1** wrong on every order, **100** mixed. Use all 192 for one-pick gains and harms. Only 724 of the 191,900 possible error/success comparisons in the pooled AUROC are within the same request. Round ranking scores to 12 decimal places to make analytical ties robust to summation order. Chance credit is half a tied pair. Report both the pair-weighted rank and the macro average across mixed requests in [result.json](result.json).

| Cue for replay | Within-request D, weighted | Within-request log-odds drop, weighted | D: fixed / broken when taking one revision per request | Log-odds: fixed / broken | First changed: fixed / broken |
|---|---:|---:|---:|---:|---:|
| Correct branch | .999 | .999 | 99 / 0 | 99 / 0 | 101 / 0 |
| Wrong branch | .000 | .000 | 0 / 157 | 0 / 147 | 0 / 186 |
| Neutral rewording | .872 | .872 | 65 / 5 | 65 / 5 | 68 / 5 |
| Internally inferred branch | .825 | .825 | 81 / 35 | 81 / 34 | 83 / 42 |

With the correct branch, the wrong original answer lost more support than the right one on 723/724 within-request pairs. With the opposite branch, 0/724. These are dependent comparisons, not 724 trials. Comparing changed winners alone gave .986, .217, .787, .847 respectively. These scores are post-cue effects, not forecasts of a failure before the actor commits. On internally inferred cues, the direction-based rule was less likely to locate the initial mistake than the binary change flag by this discrimination metric, but caused fewer regressions at one selection per request. Unchanged winners are retained if a rule finds no change. This is an illustrative budget, not a policy learned on independent outcomes.

On the earlier 128 groups of eight different inputs, native chat D and log-odds each found 128 errors, vs 81.875 expected uniformly; they fixed 126 and 127. Plain completion: both found 126, fixed 114 and broke two. This is not a new test of either measure. In particular, none of these statistics measures whether the selected experience benefits a separate **future** task.

Run from the repository root in the project environment: `python lab/spikes/within-request/check.py`. Archive scores depend only on previously measured logits. The next scientific comparison must use identical prompts and multiple attempts per task on separate development data. Do not run multiple attempts on official ServeLearnBench test problems.
