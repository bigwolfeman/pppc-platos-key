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

## Observed

[Matched rows](result.json) give 29 unordered pairs and 19 pairs with exactly the same displayed choices. The strict 19 include 10 cross-category pairs, not 19 pure hidden-policy contrasts; matching again within Hidden yields 7 pairs. With one read, the four-view writer's ideal correction points toward the same action for both members on **19/19** exact pairs. One-view writing does so for 18/19. The four-view writer solves both actual decisions on 3/19 pairs, versus 2 for ordinary writing, 1 for native, 2 for the combined four-pass selector and 7 for cumulative rules. [Ablation](offsets.json), using `python lab/spikes/banking-reversals/offsets.py` on the committed rows:

| Four-write, single-read | Correct /38 | Both correct /19 | Changes versus own ideal /38 |
|---|---:|---:|---:|
| Native parent | 18 | 1 | 11 |
| Direction only | 19 | 0 | 10 |
| Own correction | 21 | 3 | 0 |
| Pair-average correction | 20 | 3 | 1 |
| Partner correction | 19 | 2 | 2 |
| Actual BF16 head | 21 | 3 | 0 |

Within the seven Hidden pairs alone the same sign occurs on all seven, and averaging changes 0/14 ideal actions. The branch still changes many native choices. It is specifically the *within-pair variation* that rarely changes a decision. Averaging within every exact pair is a diagnostic, not a claim that one global constant suffices or that all latent distinctions are absent.

Example from the same archived simulator checkpoint: a domestic travel charge of 1,023.87 with 20 previously approved and one of 1,166.71 with 770 previously approved demand opposite actions. The prior margins favor the same proposal (−2.625 and −2.375); the updates are +2.604 and +2.626. The frozen head ends at 0 and +0.25. The tie convention and the pre-existing difference in parent margins separate the final decisions even though both shifts are almost identical. This exposes a limitation of judging the writer by final accuracy alone. It is not a real-world policy recommendation.
