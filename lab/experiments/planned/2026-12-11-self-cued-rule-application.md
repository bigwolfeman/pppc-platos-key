# Experiment: Self cued rule application

Status: planned

Date proposed: 2026-12-11
Owner: PPPC home, not run

## Question

Does rendering a model's own inferred scope as a brief textual cue help it follow reversed rules better than leaving the same information implicit?

## Hypothesis

The [scope pilot](../refuted/2026-12-11-latent-scope-transfer.md) suggests that the reader can use an explicit cue more easily than a one-coordinate activation change. A self-generated cue may help when the scope estimate is accurate enough, but a confidently incorrect cue can induce mistakes.

## Predictions

Main prediction: after reversal the self-cued reader improves ordinary-and-exception accuracy over the unassisted reader (paired interval above zero across fresh families).

Other prediction: the same inferred bit helps more when written as text than by historical projection.

If supported, test scope verification and abstention against a direct textual classifier on independent tasks. If not, measure errors from following a wrong cue separately from failure to act on a correct one. Do not infer equivalence from a wide interval.

## Method

```
freeze a new rule bank, excluding all pilot families, plus matched original/reversed policies
use the pinned 9B, layer 15, same suffix, two earlier requests per branch, no audit labels in routing
infer one branch from the free state without choices; freeze before any downstream intervention
compare base, text with inferred branch, its opposite, automatic projection, oracle text and same-length neutral prompt
score every request with all six letter permutations and the same first-max tie rule
report both branches, gains and harms by scope-estimation correctness and robust all-orders results
bootstrap 10,000 paired whole-family draws, seed zero
```

Before spending, lock the independent cases, sample-size analysis, budget and no-leakage checks. Any extension reusing the old 24 families is exploratory only. Compare to a model reading the scope directly in text; a separate feature readout needs to earn its latency. No automated deployment.

### Method lock · 2026-12-11, before observation

Use [48 fresh families and the frozen self-cue protocol](../../self_cue/PROTOCOL.md). The direct text classifier, inconsistency gating, pooled base logits and intervention locations are diagnostics, not additions to the primary prediction. Score the two conditional text continuations for every case; hold scope estimates fixed before reading their scores. No deployment, no update to model weights.
