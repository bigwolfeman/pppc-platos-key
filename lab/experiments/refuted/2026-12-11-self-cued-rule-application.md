# Experiment: Self cued rule application

Status: refuted

Date proposed: 2026-12-11
Owner: PPPC home
Date run: 2026-12-11 (America/Chicago)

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

## Results

[Counts, controls, selective policies, costs, and limitations](../results/2026-12-11-self-cued-rule-application/summary.md). The inferred-bit text cue scored 496/576 reversed presentations vs 469/576 for base (85 gained, 58 lost); on the original binding, 506/576 vs 481/576. It was correct across all six orders for 70/96 reversed requests vs 39/96 for base. Under reversal, the bit was right on 74/96 requests and all 58 regressions happened where it was wrong. An equal-length neutral rewording alone got 513/576. The independent unit is the workflow family, not the presentation.

## Verdict

can't tell. Reversed self-text minus base +4.69 percentage points [−0.35, +9.90] over 48 families. The secondary self-text minus historical projection contrast also included zero (+4.86 [−0.17, +10.07]). Both outcomes are compatible with a useful benefit or no improvement. The planned diagnostics do not replace the primary test.

## Updated hypothesis

Use consistency as an intervention signal, not proof of correctness. In the reversed set, intervening only on order disagreement preserved all 85 gains and avoided 37 of 58 regressions. Even simpler, pooling six sets of baseline scores solved 92/96 requests, with six reads instead of one. Test [invariant decision audit](../refuted/2026-12-11-invariant-decision-audit.md) on new cases before any persistent adapter.
