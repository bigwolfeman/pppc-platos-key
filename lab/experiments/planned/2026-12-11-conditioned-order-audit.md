# Experiment: Conditioned order audit

Status: planned

Date proposed: 2026-12-11
Owner: PPPC home · follow-up, not scheduled

## Question

Does balanced ordering improve joint accuracy over the same pivot control when a checked intermediate result is available?

## Hypothesis

A usable intermediate prediction can expose action-selection noise otherwise obscured by failure to execute the underlying operation. Once that bottleneck is controlled, averaging an equal number of appearances at each position ought to help.

## Predictions

Main prediction: with a checked intermediate value present, balanced pooling solves more changed-action pairs than pivot pooling, with paired family interval above zero.

Other prediction: supplying the verified value improves balanced joint accuracy over the same raw problems without it.

If supported, isolate post-computation selection on independent tasks. If not, stop treating three-way order balance as the main remedy. If inconclusive, use estimated between-family variation to design a larger replication, not more displays of old questions.

## Method

```
freeze new domains, operations, one independent checker and a second implementation per operation
for each family make changed-action and same-action pairs, never display pair membership
cross raw problem with same prompt plus verified intermediate (not final action)
compare the frozen cycle and pivot rule separately within each condition
report both correct on changed pairs, regressions on stable pairs and exact ties
bootstrap whole families, 10000 draws seed 0
```

Use the [audit](../../invariance/PROTOCOL.md) ordering and tie protocol, never its stimuli. Repeat the original raw comparison as a secondary estimate on this larger set. Include direct names and native chat controls; a checked intermediate is a privileged diagnostic, not a learned solver. Plan 128 new independent families, one frozen 9B seed, two operational domains. Before funding, lock stimulus generator, prompts, sensitivity estimate, equal-cost checks, smoke, budget and exclusions; stop if genuinely independent coverage cannot be qualified.
