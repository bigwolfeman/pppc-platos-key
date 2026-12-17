# How much support does an existing switch need?

Exploratory, after seeing the [activation addressing](../../experiments/planned/2026-12-17-activation-addressing.md) outcomes. Does performance come back if the **only** updated component is the address? Previously observed audit, no new outputs fit, no reward or new GPU calls. Cannot confirm benefits on new forms of natural speech. Assume polarity tags for examples; these are supervision, not autonomous understanding.

```
freeze the original branch, two fixed scoring vectors per stream, and every acted state
compare original switch, supplied correct sign and nearest-centroid routing using all 32 original match/violate paired examples
for k in 1, 2, 4, 8, 16, 32:
    keep original match, violate centroids; add only k examples each of satisfy and do not match as separate centroids
    choose polarity by nearest centroid; compare against a single mean-difference hyperplane using four equally weighted centroids
    compare with a linear least-squares gate (isotropic centered ridge lambda .01 * average squared row norm) on original and added examples
    use first k plus 31 random anchor permutations, shared for the two phrases, seeds 0..30
    report the original and unseen two styles separately, never select which reader to use by observed outcomes
```

Frozen scalar functions in `compiled.npz`, no re-fitting. For every policy include the remote negative and explicit number controls without training on those phrases. Report individual outcomes, interpretation accuracy (treat the numeric restatement as positive), pooled excess costs, both-correct on strict reversals, with minimum and maximum across calibration subsets. All subsets share outcomes and overlap; neither these ranges nor k are independent replications. Use the original first-k order as a concrete example only. Compare to the direct word-based gate since all verbs here are from fixed templates.
