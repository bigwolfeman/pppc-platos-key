# How much support does an existing switch need?

Exploratory, after seeing the [activation addressing](../../experiments/successes/2026-12-17-activation-addressing.md) outcomes. Does performance come back if the **only** updated component is the address? Previously observed audit, no new outputs fit, no reward or new GPU calls. Cannot confirm benefits on new forms of natural speech. Assume polarity tags for examples; these are supervision, not autonomous understanding.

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

## Observations, 2026-12-17 UTC

[Result](result.json). Array rows = original verbs, formerly unseen verbs, far and numeric controls; columns = polarity correct, optimal choices, mean excess, both correct on verified reversals (for the last row both expressions refer to the same inverted world; do not read it as a reversal test). Reproduce `check.py ROOT OUT` with `gpujob/farm_voice/capture` and `trial` restored at ROOT. The gate has 32 anchor examples per original verb **before** the additions. Added examples have explicit sense tags, not cost labels. Every read uses the same frozen pair of value functions.

On the 1,024 `satisfy` and `do not match` decisions, original switch 673 optimal, 10.17% excess. Ridge on the original examples alone 675, 8.79%. Add one paired workload (one example of each new phrase) and ridge gets 868–870 optimal over 32 choices of calibration subset, average 869.81, 1.62% excess. Two each: 870 optimal (200/286 reversal pairs), 1.62% excess in every draw, with 1,024/1,024 gate labels correct. Nearest centroid with two obtained only 737–855 optimal. A separate direct activation-vector fit checked all 64 one- and two-example draws against the reported bounds. Not independent confirmation: fixed templates, known signs, previously inspected cases, shared original examples and payoff reader. The distant negative control is a warning: more templates did not give monotonic far transfer. A string-based rule has the same exact routing upper control here. Test on unobserved expressions and new jobs before attaching any operational significance.
