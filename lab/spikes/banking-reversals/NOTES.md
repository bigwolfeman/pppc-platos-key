# Identical choices, different winners

Post-result CPU diagnostic. The [archived Banking adaptation](../../field_views/PROTOCOL.md) changes the case, the proposed actions *and* their rendering. It is possible to choose better on average without discriminating context. Look specifically for identical pairs of proposals with opposite verified winners under the same checkpoint. Inspect both the realized decisions and the direction of the unrounded correction. Not a new primary or statistical confirmation.

```
filter to Banking held-out rows with unequal reward; strip name and listing order from actions
partition by tier, as-of time, form and unordered action text (also report Hidden-only and Fully Specified-only)
keep cells with at least one winner in each direction
within each cell, pair the two winner groups in sorted opaque-id order without replacement
for each selector count complete pairs, singles and same-action pairs
separately require identical original label assignment and listing order within cell, to control presentation
also compare sign-only neural pushes in the parent coordinates, never infer a zero sign is correct
```

This conditions on outcomes after decisions were sealed; it cannot be a selection rule. Action numbers such as line or leg are relative to the situation. Even success on a pair need not identify a general rule. No new inference, no relabeling or model fitting. A zero or small opportunity count is itself a constraint on the benchmark. No search across pairing orders.

## Follow-up before computing the ablation

The four-view writer pushes the same action on both sides of every exact pair. This alone does **not** establish the update is useless. A shared offset can compensate for a common prior error, and different magnitudes with the same sign can still be informative. A first pair also showed a BF16 tie. Check all 19 in ideal score space, separately from the original frozen-head decisions:

```
for the same exact pairs, and separately the same presentation restricted to Hidden cases:
    read the original parent margin m and each gain-applied ideal shift d
    compare thresholding m, m+d, m+pair_mean(d), m+partner_d and d alone at zero
    count both correct, single decisions, same-action rate, changed decisions versus m+d
    compare the realized frozen-head outputs to ideal scores
```

No access to the partner in the actual learner; the pair mean and exchange are privileged post-hoc tests of local specificity, not proposed policies. No gain tuning or new inference. Correcting a systematic bias can be useful without identifying a new decision boundary. Pairs were selected by outcome and are not generalization estimates.
