# Invariant decisions and portable bias · prospective protocol

**Classification: two paired synthetic experiments, one shared, frozen score grid.** No outcome-dependent sampling. Not a real-project or training study. The [earlier diagnostic](../spikes/cue-routing/NOTES.md) examined *both* three-order cycles retrospectively on old prompts. Here we choose one cycle before observation and reserve a separate ordering to measure failure prediction. Never reuse the held order in the primary pooling step.

## Mechanical worlds

64 fresh authored deterministic functions: 32 integer inputs, 32 short strings. Each family is a distinct expression mapping x to an integer. For each, independent Python logic checks the specified operation. Three disjoint pairs of inputs per family each change a numeric value or character and cross between route bins, one pair per unordered pair of bins. Two inputs per bin, six different inputs, no choice or routing selected by model performance. Anonymous destinations are assigned to low/middle/high by seeded permutation. Each scenario supplies the current expression, three disjoint routing clauses and an input; no historical defaults to memorize. Check code against an independent implementation across all used inputs before scoring. No executing model text. Exclude previous workflows, families and exact prompts. A distinct practice family is used for smoke. Report limits of shared prompt structure and related function types. There are 192 paired situations, 384 requests, **64** resampling units.

```
for family and counterfactual pair, seed 0 with distinct named random streams:
    choose a random initial order I of three canonical actions and a random pivot position
    balanced B = I and both cyclic shifts of I
    unbalanced U = I and both swaps of the pivot with another position
    holdout H = swap the two nonpivot positions of I
    use these orders unchanged across the two inputs
    map A/B/C logits to action coordinates before summing; first canonical maximum wins
    evaluate B vs U only on the original wording; never choose a better subset
    evaluate renamed destinations, reversed clause order, and change in narrator separately using B
```

Execute and checkpoint B and U before collecting H. Never optimize using the held order. H is the remaining sixth presentation, not an independent task. For each request, flag disagreement if B's greedy actions (not letter labels) differ. Count errors on H by flag including denominators, never classifying a request using H. Record raw label preference, pooled ties, flips fixed and broken vs U, and preserved sensitivity (choosing different actions on the two different inputs vs getting **both** right). Single-order first-max ties go to the first displayed letter; pooled ties go to the first canonical action. Report family-averaged differences and paired 95% percentile intervals by resampling 64 whole families, seed 0, 10,000 draws. A positive lower endpoint supports the primary prediction; a negative upper endpoint contradicts it; otherwise inconclusive. Secondary and exploratory comparisons cannot change a primary verdict.

## One-pass overnight correction

Read only unassisted raw label logits from the prior 1,152-row [self-cue grid](../experiments/results/2026-12-11-self-cued-rule-application/rows.jsonl). All orders were balanced there. Average the three scores across old rows after subtracting each row's mean. Freeze this three-component nuisance estimate **before seeing any new model output**. Compare argmax of the new first pass after subtraction against the same unmodified logits. Include addition as a wrong-sign diagnostic. No outcome labels, new logits, or model parameters enter the estimate. This is an external decision calibration, not learning semantics. Keep the same project/data gate and make no claim of persistence inside the checkpoint.

## Lock and gates

Single Qwen3.5-9B BF16 (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`), raw continuation ` A`, ` B`, ` C` after `Answer:`, seed 0. No sampling or judge. Gates: explicit three-way rule, one valid answer checked on every input; unique input pairs; complete grids and identities (the B/U overlap is exactly I); exact token boundaries and no truncation; disjoint practice and evaluation; finite logits and no constant base argmax across the full grid. Smoke before scoring. Report ties; do not demote or remove them after looking. Protocol and sources fixed in clean Git before either stage. One L40S, 4 CPUs, 32 GiB RAM, 60 min maximum, $3 ceiling including setup. Stop on failed gate, no second rental. All data synthetic, local output, no weight updates, no W&B. Planning sensitivity: with SD .20 of family effects, the approximate detectable change at 80% power, 5% two-sided, is 2.802 × .20 / sqrt(64) = 7.0 percentage points. SD .30 gives 10.5 points. Small effects may remain unresolved. No inflation by treating orders or variants as independent.
