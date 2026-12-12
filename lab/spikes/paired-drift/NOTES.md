# Read decision changes, not levels

Exploration only. The pilot and idea to inspect pairwise score movement came after [the audit](../../experiments/results/2026-12-11-invariant-decision-audit/summary.md). No more model calls. No new hypothesis verdict. The fixed audit pairs are deliberately guaranteed to need different actions. Never assume this of arbitrary neighbors. No test-time answer labels in the contrast decoder; **pair construction is privileged**.

```
map logits into consistent destination coordinates; sum (avoid quotient rounding on ties)
inspect whether the correct ordering outscores its exact swap (diagnosis uses both gold labels)
subtract partner scores from own and choose the largest relative increase (decoder doesn't see labels)
count ties; compare to unchanged, unrelated partner, and simple joint choice requiring distinct answers
re-pair all six inputs per function; separately count same-answer and changed-answer pairs
compare to removing the average across six inputs without requiring that any particular two differ
```

Run `python lab/spikes/paired-drift/check.py` from the repository. The six-input center has privileged class balance (exactly two per class), and even the new re-pairings reuse the old requests. Different original pairs can have different order cycles. Comparisons are descriptive, not independent, not a deployment proposal.

## Disjoint reference sensitivity (also post hoc)

```
for every subset of 1, 2, 3 or 4 inputs out of 6 as historical references:
    subtract mean canonical scores of these unlabeled inputs from each remaining input
    count all pairs in the remainder by true relation only at evaluation
    compare to unadjusted predictions on exactly those same cells
```

This removes a specific query and its partner from the reference mean. It does **not** remove the fixed balanced-six composition or the resulting dependence of targets on references. The necessary follow-up uses an independently sampled, skewed history, separate queries with unknown label distribution, and independent function families. Counting subsets does not change the resampling unit.

## Privileged composition check

```
for each original changed pair only, take its other four scores as references
use reference labels to average within each action and weight the three actions equally
subtract this balanced estimate instead of the original skewed one
```

This last sensitivity check uses labels **on purpose** and only after the unlabeled comparison. It removes the known imbalance in *class weights*, not finite-pool dependence, selection of different-action pairs, or possible lexical shortcuts. It is not evidence from independent historical tasks. Equal class weighting cannot be done for same-action re-pairs with this archive: an entire reference class would be missing.

## Observation · not a prospective result

For each pair with true destinations a then b, ask whether the score of the true assignment exceeds the score of its exact swap: `z1[a]+z2[b] > z1[b]+z2[a]`. B: 135 positive, 41 negative and 16 tied out of 192. Of 157 pairs on which B chose the **same** destination for both, 107 still favored the correct ordering by this measure, 34 the opposite, 16 tied. This sign test uses both answers to inspect movement. It does not choose the actions or prove the model computed the answer.

Blindly contrasting each request against its partner (`argmax(z1−z2)` and vice versa) got both right 73/192 vs B's 14/192. Use exact sums, then first canonical maximum. 60 pairs had a tie in at least one contrast, 56 successes had none. Simply requiring distinct labels and maximizing the unadjusted joint score already got 57/192. The pair selection supplies a clue: two opposing contrasts almost force a switch. Recombining inputs inside each function yields 192 same-answer pairs. On these, B solved 68/192 and direct partner subtraction **2/192**, both dependent on ties. This is why not to train a dreamer simply to push away from its last action.

### Estimate a local prior instead

Using the **other four inputs to the same function** as a common reference does not need to compare the two query logits to each other. It does not require the two decisions to differ. Hold the estimate fixed for both; subtract it from each independently. This is leave-pair-out, not real chronological transfer. Unrelated references use the preceding function in the same domain with cyclic wrap and corresponding pair omitted.

| Pairs solved / 192 | Raw | Other function | Local, unlabeled | Local, equal class (privileged) |
|---|---:|---:|---:|---:|
| Balanced orders | 14 | 16 | 55 | 54 |
| Pivot orders | 14 | 13 | 38 | 36 |
| One direct destination name | 14 | 6 | 48 | 44 |

B with local subtraction solved **214/384** single requests vs 153/384 (+131, −70); pairs +45, −4, 54/55 wins free of top ties. The local direct-name decoder solved 207/384 vs 149/384. On all possible within-function re-pairs with the same correct destination, B with a shared four-input reference solved **88/192** vs 68/192; on different destinations 241/768 vs 61/768. These are overlapping, post hoc cases. At most **64** families, not 960 independent observations.

Example (`square_plus_3`): `x=12` gives 147 (Blue), `x=28` gives 787 (Green). The pooled score sums in Red/Blue/Green order were `(54.875, 52.875, 52.250)` and `(54.875, 52.375, 52.625)`. Red wins both. Mean of four other inputs was `(54.71875, 52.59375, 52.375)`. Subtract it and Blue wins the first by 0.125; Green wins the second by 0.09375. No external fact about the expression was added. Could be a shortcut; the model need not know how to square a number for this to happen.

**Decision:** Do not deploy this transformation. The sample has two inputs per class by design, so the four references are mathematically linked to the omitted labels. Equalizing their class weights does not eliminate every dependency. The [new local-reference plan](../../experiments/planned/2026-12-11-local-reference-transfer.md) requires independently sampled reference and query streams, versions, natural skew, same-action damage checks and a real comparison with chat and tools. A useful score difference is not yet enduring learning.
