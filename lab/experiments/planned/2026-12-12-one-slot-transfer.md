# Experiment: One slot transfer

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · independent future decisions

## Question

If one checked number can be stored for later, does writing the one that most changed a prior decision distribution improve future profit over writing the least confident one?

## Hypothesis

A large change may identify an important stable misestimate, but the next decision may no longer be near the same boundary. I expect a transferable advantage for the evidence-based selector.

## Predictions

Main prediction: higher mean next-season cash profit after storing one number by verified Jensen–Shannon divergence than by smallest original margin, paired interval above zero across audit farms.

Other prediction: the divergence-selected memory improves next-season profit over storing nothing.

If supported, test learned allocation under stale measurements. If contradicted, do not equate correction of a past mistake with selection of future memory. If inconclusive, bound the detectable difference and plan a larger test before claiming carryover.

## Method

```
seal all rankings before giving the actor the next planting dates and restart the process
for every policy retain exactly the selected measured maturity for its crop and farm
change each offer's planting date; do not show last season's actions, profit or explanations
recompute fresh decisions with the original estimate or the selected true maturity
score the resulting plan in the Farm simulator; compare policies on identical new inputs
```

[Shared protocol](../../revision/PROTOCOL.md). Same farms as localization, not an independent replication. This is one-slot external memory with privileged correct addressing, no weight change.

### Method status · 2026-12-12

[Invalid attempt](../../spikes/revision-audit/invalid/README.md): constant audit actor. No verdict. Do not reuse the exposed instrument as confirmation. Require a fresh inventory, disjoint actor-input checks and matched dominance controls on a separate interface pilot before any new attempt. No further rental authorized.
