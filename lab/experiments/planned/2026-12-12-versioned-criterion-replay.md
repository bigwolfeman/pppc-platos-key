# Experiment: Versioned criterion replay

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · follow-up, not scheduled

## Question

After a process reset, can a versioned criterion retrieved from the right project outperform replaying full equally current feedback when the governing rule and the report holding the evidence can change independently?

## Hypothesis

Showing an old decision alongside the criterion can attract an actor toward the previously chosen source. A scoped, active criterion should make it easier to adapt without accidentally following revoked rules or switching stable decisions.

## Predictions

Main prediction: with the same frozen extraction and version selection, the compact criterion solves more complete post-reset sequences than the full incident plus that criterion, paired family interval above zero.

Other predictions: active version selection beats a stale record after explicit replacement; selecting the source and executing its table in code beats asking for the final action in one pass with the same compact criterion.

If supported, test the compact reader on a separately qualified chronological coding cohort with natural feedback. If not, identify whether retrieval, extraction, present-state interpretation or execution dominates before changing any weights. If inconclusive, estimate the required independent breadth rather than adding phrasings to scored families.

## Method

```
freeze writer, evidence schema, scoring, budget and independent future generator
construct fresh pairs of projects with similar names and incompatible criteria; exclude old scenarios
append dated authentic synthetic corrections, endorsements, reversals, retirement and explicit supersession
store immutable incident text plus derived scoped, versioned, revocable criterion; reset process
at each decision retrieve only as-of records; do not expose future event order to the reader
cross changes of report properties, criterion changes and irrelevant edits; include lexical traps and conflicting claims
require the right decision before the change, after it, after an unrelated update and on the unaffected project
compare compact vs full under identical bindings, then direct source + code vs direct action, freezing fallbacks
resample whole families; report missed switches, false switches, cross-project contamination, abstentions and token cost
```

Use the [authority result](../successes/2026-12-11-authority-follows-evidence.md) and [exploratory composition](../../spikes/compiled-authority/NOTES.md) only to motivate the new test. The actor must not see a gold criterion in the end-to-end comparison. Keep separate oracle writer and oracle retrieval diagnostics. Match available evidence, not necessarily prompt length; add length and order controls to distinguish distraction from stale-action bias. Counterbalance negation and word overlap so naive keyword matching can be confidently wrong. Do not treat the host as its own verifier. Before any run, commit the exact family count, dates, policy provenance, no-op and abstention handling, independent checker, prompts, seed and stopping cost. No automatic spending or deployment.
