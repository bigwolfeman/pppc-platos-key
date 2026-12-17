# Experiment: Public intent transfer

Status: planned

Date proposed: 2026-12-17 UTC
Owner: PPPC · local conventions

## Question

Does frozen pre-vocabulary state improve a small learned deadline selector over a word-plus-character classifier on independently released public requests with new, arbitrary local rules?

## Hypothesis

The [synthetic study](../refuted/2026-12-17-local-deadline-conventions.md) favored lexical over the planned layer 15, but a diagnostic suggested a large pre-head advantage. A final representation may encode operation identity more consistently. The public dataset's overlapping intents, broader vocabulary and lexical regularities make this a real test rather than another template sweep.

## Predictions

Main prediction: with 16 practice requests per intent the pre-head two-view ridge beats word-plus-character ridge on test-date acceptance, 95% interval over random assignment blocks wholly above zero.

Other predictions: pre-head beats the same two-view method at layer 15; it beats its own training-example nearest neighbor at the same feedback budget.

If supported, test how much of this gain survives a single feature pass and sparse feedback. If not, use the cheapest competitive model, inspect ambiguous pairs and require stronger evidence before any next neural representation. If inconclusive, inspect between-intent sensitivity and maintain both controls.

## Method

```
pin the public corpus and keep the upstream train/test boundary; choose nested train-only prefixes
simulate independent local deadline rules with each text balanced over candidate dates
extract two task-independent request views once from one frozen parent, no examples, tags or user IDs in prompt
learn four pointwise values from charged calendar receipts, compare alternative frozen layers and lexical controls
seal every forecast, then read test labels and verify candidate dates under each simulated policy
```

[Full protocol and attribution](../../bank_dates/PROTOCOL.md). Custom continual-acquisition probe, not an official Banking77 intent or ServeLearnBench score.
