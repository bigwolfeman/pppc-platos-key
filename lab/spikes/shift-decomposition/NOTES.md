# Does the adjustment distinguish inputs or just change the usual action?

Post hoc only. The [registered skew probe](../../local_reference/PROTOCOL.md) is separate from the primary stream. No fitting, new calls or adoption decision. A common reference can shift how often the actor chooses a destination without helping identify which request needs it. Quantify those separately. Use existing score triples; never balance classes by removing cases.

```
for each family and each stream (independent unfiltered or skewed):
    decode before and after subtracting frozen name scores
    retain the output counts, shuffle predictions among that family's inputs
    compute expected hits under all shuffles analytically from prediction and true counts
    split total gain into expected gain under shuffling and remainder
    compare with other-rule, omitted-input subtraction and always picking one range
    repeat for native chat; cluster uncertainty over whole families
    count whether the two gold actions are better assigned correctly or swapped for pairs with different truths
across the matched probe compare switches when an edit changes truth vs when it doesn't
```

The exact shuffle expectation is the dot product of predicted and true class counts divided by requests per family. It uses gold descriptively after prediction and is **not** a policy. Four skew cases per rule make the finite-sample baseline noisy. A positive residual is evidence of association with individual requests within the measured sets, not proof of mathematical execution. Shared inputs, related operations and the inspection of several possible explanations matter. Adding a fixed per-rule constant to each action cannot change which assignment of two distinct answers beats their swap: the constants cancel exactly. It can change outright winners. Compare to the earlier [paired-drift spike](../paired-drift/NOTES.md).

## Where errors survive supplied computation

```
for native chat with the verified scalar supplied, undo each rule's destination mapping
count real-vs-selected ranges and misses at one unit past either edge
compare the two empirical miss rates within rules observed on both sides
```

This check is retrospective. The inputs on opposite sides were not randomized mirror images. Their frequency, exact values, expression text, bound order, direction of comparison, and possibly sign and digit length differ. It describes a failure pattern; it does not localize the causal computation.

## Findings

Raw name choice favored the middle range 847/1,024 times; only 373 inputs belonged there. The local correction picked it 339 times. On the skew stream the low range applied on 254/512 cases. Merely always choosing the low range there would get more right than the corrected reader's 227/512; it is a descriptive comparator, not a choice made before observation. Input skew and target skew are not the same thing.

| Stream · raw → local | Observed hits | Expected hits shuffling within rule | Difference beyond shuffle |
|---|---:|---:|---:|
| Ordinary name / 1,024 | 375 → 382 | 372.375 → 347 | +32.375 |
| Ordinary chat / 1,024 | 369 → 404 | 358.625 → 353.875 | +39.75 |
| Skew name / 512 | 144 → 227 | 137 → 223 | −3 |
| Skew chat / 512 | 167 → 202 | 157.25 → 201.5 | −9.25 |

These are expectations, not fractional observed decisions. For ordinary names the +7 net breaks into **−25.375** expected from changing output proportions and **+32.375** associated with matching individual requests (+3.16 points [0.62, 5.85] for the latter, exploratory). For skewed names it is **+86** from proportions and **−3** beyond them (−0.59 [−3.03, 1.90]). The gain on skew survives shuffling the actor's choices within each rule; it does not establish better case discrimination. The two effects point in different directions. On matched one-cell edits after name correction, action changes actually occur on 49/128 necessary switches vs 50/128 unnecessary switches. Independent historical transfer remains [inconclusive](../../experiments/results/2026-12-11-local-reference-transfer/summary.md).

## A more localized error

With correct intermediate y supplied to native chat, correct by true range: 338/346 low, 373/373 middle, 214/305 high. **91 of 99 total misses were high values sent to the middle**, over 49 rules. All 287 exact endpoints were correct. The first step *outside* the interval was very different: 72/144 missed at high+1 vs 6/178 at low−1. Among 54 rules with both types represented, the upper miss rate was greater in 28, tied in 26 and lower in none (mean within-rule difference +50.93 points [37.96, 63.89], descriptive). For checked raw names, 115/144 vs 18/178. For unaided native chat both sides were poor, 109/144 vs 152/178 misses. Lack of an intermediate can mask a downstream asymmetry. None of this establishes a stable host bias across formats: the upper clause was always last and the chained condition always written ascending.

**Decision:** prioritize the [mirrored boundary audit](../../experiments/planned/2026-12-11-mirrored-boundary-audit.md) over tuning a global subtraction, forcing switches or training an adapter. Use `PYTHONPATH=. python lab/spikes/shift-decomposition/check.py` to reproduce.
