# Experiment: Local reference transfer

Status: refuted

Date proposed: 2026-12-11
Owner: PPPC home · independent history pilot

## Question

Does a frozen record of the actor's typical scores on earlier inputs to the same rule make it more accurate on independent future inputs after reset?

## Hypothesis

A context-specific action preference can overwhelm smaller but useful responses to an input. Subtracting that preference will improve choices without access to future partner scores. Skewed prior experience can also erase a genuine prior; compare to unrelated references and track damage on unchanged cases.

## Predictions

Main prediction: subtracting the prior same-rule mean from single-pass destination-name logits yields more correct future requests than using the identical unadjusted logits, paired family interval above zero.

Other predictions: local subtraction beats the same procedure using another rule's history; the frozen historical A/B/C correction from the [earlier protocol](../../invariance/PROTOCOL.md) beats the raw letter choice on an independent new-domain replication.

If supported, test whether a learned predictor can estimate the useful component from context and fewer references under drift. If not, separate weak task computation from biased action readout before training. If inconclusive, estimate independent family count for a narrower replication. Never deploy without separate same-action, drift and retention evidence.

## Method

```
lock 128 fresh checkable rule families across new domains, canonical one-token names, model revision and seed
sample four historical inputs per rule without filtering by output or balancing labels
save only three mean name scores keyed by rule version, model and rendering; close the process
sample future inputs from an independent stream; don't condition on historical bin counts
predict one request at a time, never sharing future scores, pair ID or gold with the decoder
compare raw name logits, subtraction, cyclic other-rule subtraction, opposite sign and no-input baseline
score single A/B/C versions separately for the global replication; include a native-chat reference
bootstrap within-family differences over families, 10000 draws seed 0
```

Freeze history before drawing future outcomes. No finite balanced pool from which future class counts follow by elimination. Prefer a separate test sequence of naturally skewed inputs and controls for stale conventions. Report historic class skew only after collection. Include independently generated same-action and changed-action probe pairs with matched edit distances as diagnostics separate from the primary unfiltered stream. Measure correct stability, joint success, rescue and harm, ties and amortized prompt costs. Use two independent checkers, not the actor's own answer. Include an executable tool ceiling and raw vs checked intermediate to separate competence from action readout. Lock generators, fingerprints, number of queries, tie policy, sensitivity analysis, smoke and budget before funding. No reuse of the pilot's stimuli; no training or user data.

### Method lock · 2026-12-11, before measurement

[Detailed prospective protocol](../../local_reference/PROTOCOL.md). 128 synthetic rules, four histories each, eight independently drawn future inputs each after process reset. The only primary is 1,024 single-pass name decisions, aggregated by rule. Native chat, verified intermediate, skew, stale-binding and matched same/different-action probes are controls. One capped L40S, no training.

## Results

[Full comparisons, smoke, prior, raw rows and replay](../results/2026-12-11-local-reference-transfer/summary.md). Corrected one-pass names 382/1,024 vs unmodified 375/1,024, with 231 gains and 224 losses. Subtraction with unrelated references scored 373/1,024. Old letter correction 364 vs 373/1,024. The local name correction switched actions on 49/128 probes that required a switch and 50/128 that required stability. Native chat improved from 369 to 925/1,024 when given a checked intermediate, a privileged diagnostic.

## Verdict

can't tell: local minus raw +0.68 percentage points [−3.81, +5.18] by paired bootstrap of 128 functions. There is no dependable overall advantage here. The skew probe is not a substitute for the primary outcome.

## Updated hypothesis

Subtracting a shared reference changes which action tends to win, but need not help identify when it should win. Disentangle computation from conditional application and keep the default unchanged. The [larger replication](../planned/2026-12-11-reference-precision-replication.md) needs about 600 independent families for three-point sensitivity and is deferred. Do not train on a synthetic gain from always pushing the actor to switch.
