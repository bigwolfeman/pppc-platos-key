# Experiment: Evidence revision localization

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · one controlled mechanism study

## Question

When only one decision can be investigated, does the largest change in the actor's action distribution after verified evidence identify a profitable correction more often than low initial confidence?

## Hypothesis

Evidence can reverse a confidently held but incorrect estimate. A small original margin may indicate ambiguity even when the actor chose correctly. Matched replay after observing actual maturity should help distinguish these cases.

## Predictions

Main prediction: selecting by action-distribution Jensen–Shannon divergence after replacing the estimate with verified maturity identifies more profitable single-action flips per episode than selecting the smallest original log-probability gap, with paired interval above zero.

Other predictions: evidence-conditioned divergence beats the same scoring rule under an irrelevant numeric edit; it beats asking the same actor to nominate one decision after reading the full record.

If supported, evaluate the signal on naturally observed feedback and a domain without an explicit numeric replacement. If contradicted, prefer the cheaper gate and isolate interface effects. If inconclusive, size a new study from the paired variance, not additional interpretations of these worlds. No inference about long-term benefit without transfer evidence.

## Method

```
freeze simulator tasks; obtain original decisions with only a noisy estimate
fit a pre-action activation contrast on separate past episodes and freeze it
replay each current decision with a verified, irrelevant or misleading numeric replacement
compare distribution change with whole-record review, span surprise, margin and state signals
nominate exactly one offer before looking at any audit counterfactual gain
independently flip each action in the original simulator and count strictly positive improvements
resample whole generated farms in paired comparisons
```

[Locked protocol](../../revision/PROTOCOL.md). This is an adapted experiment using the Farm simulator, not a claim to the SelfImprove-Bench leaderboard. Score all 128 audit episodes; a case without any profitable single edit is a miss for all selectors. Report conditional counts too.

### Method status · 2026-12-12

[Invalid attempt](../../spikes/revision-audit/invalid/README.md): constant audit actor. No verdict. Do not reuse the exposed instrument as confirmation. Require a fresh inventory, disjoint actor-input checks and matched dominance controls on a separate interface pilot before any new attempt. No further rental authorized.
