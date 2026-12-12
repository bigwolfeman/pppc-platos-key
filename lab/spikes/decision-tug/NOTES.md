# Decision tug · descriptive spike, not an experiment

```
read saved logits and verify greedy actions, not sampling
pick the most confident ordinary automatic error post hoc (Slate shipment delimiter)
get actual output rows for the three continuation tokens, not the whole model
solve for the smallest Euclidean final-state correction that makes P(correct | A,B,C) = .8
while preserving the odds between the two alternatives
apply the same logit change elsewhere; count new successes and broken ones
```

Anchor: the selected error already assigns about 78% to the wrong option. The .8 target is illustrative, not a success criterion. A label-only displacement should induce the same logit shifts on every prompt; I expect at least one regression because the correct letter changes across projects. If so, require scope and semantic controls before proposing a learned update. If not, permute labels before taking any gain seriously. No claims about persistence, what earlier representations encode or what a BF16 re-forward would produce. No GPU or training. The perturbation lives immediately after the last normalization and before the linear vocabulary projection.

## Calculation

`python lab/spikes/decision-tug/inspect_tug.py` reads the archived [decision transfer choices](../../experiments/results/2026-12-11-project-decision-transfer/rows.jsonl) and fetches only the tensor header and three BF16 rows of the pinned host's `lm_head.weight` by HTTP range. The tokenizer IDs for space-prefixed A, B and C are 357, 417 and 351. No host states or weights are stored. Concatenated row bytes SHA-256: `cb8484fe16f67f474853a58abbd69bb909b1bfa93de1fd86ce775656ebe987d1`.

Let `h` be the normalized state just before the output head, not a state from layer 15. Under a linear projection, z = Wh. Let D stack `W[correct] - W[j]` for the other two choices, and let b be the desired increase in the correct option's log odds, repeated twice. The minimum-norm displacement is `D.T @ solve(D @ D.T, b)`. The two equal differences preserve the relative odds of the distractors. The calculation uses exact real-valued arithmetic up to FP64 rounding on archived logits and decoded BF16 weights. It does not feed a modified activation through the model. Three-label probabilities are conditional on those options (temperature 1), not the model's full next-token probabilities or calibrated beliefs.

## Result and decision

- The automatic reader chose the maximum logit on all 24 ordinary choices. On Slate's shipment delimiter question, A = tab, B = comma, C = pipe. Its rule reserves pipes for mainframe deliveries. It ranked C first; whether recency, exception salience, letter position or another cause drove this is unresolved. The raw incident and full rule bank each chose A on this item.
- Moving A from 17.34% to 80% by design, with relative logit change +2.94826 and hidden L2 3.50133, changed the three conditional probabilities from (17.34%, 4.97%, 77.70%) to (80%, 1.20%, 18.80%). This requires the known answer. The 23 other ordinary cases went from 18 to 7 correct (2 fixed, 13 broken); exceptions 18/24 to 15/24 (5 fixed, 8 broken), reversals 8/12 to 5/12 (2 fixed, 5 broken), retained 10/12 to 7/12 (1 fixed, 4 broken).
- A constant final-state correction is a constant logit bias. Do not deploy it. For a new prospective test, permute labels, vary which condition is present, change rule order, and test an upstream gated intervention on independent decisions, including cases where the exception must apply. Require the effect to follow the condition rather than the letter. No statistical verdict: this is a selected example and a negative control, not evidence against context-dependent interventions.
