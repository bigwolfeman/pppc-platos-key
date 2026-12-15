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
