# Experiment: Directed support loss

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · fresh reader required, not scheduled

## Question

With reliable independent evidence and only one check per group, does ranking by loss of support for the actor's initial choice locate more initial errors than simply inspecting the first answer that changes?

## Hypothesis

A decisive withdrawal of support may identify a costly wrong prior better than any change of winner. Unlike symmetric divergence, it cannot rank a stronger confirmation highly merely because confidence grew.

## Predictions

Main prediction: directed drop identifies more originally wrong actions than the first-change baseline, with paired group interval above zero.

Other predictions: directed drop beats symmetric divergence; its advantage over first change falls under misleading evidence.

If supported, compare future verified correction benefit under a fixed investigation budget. If not, use the simpler alarm as the reference and prioritize evidence quality. If inconclusive, size independent new groups from the observed discordant counts. Never use evidence-induced change as an independent verifier of that evidence.

## Method

```
qualify the actor on separate, semantically matched dominance pairs where changing one fact must reverse the optimal action
lock fresh groups with independent verifiers including groups with no initial mistakes and sparse-error tasks
commit the actor’s initial action and distribution before new evidence; separate the label checker from the evidence source
replay with measured, irrelevant and plausible incorrect evidence; counterbalance order
rank by old probability of the initial winner minus its new probability
compare with first changed winner in fixed random order, falling back to that order's first item
also compare gap, divergence, whole-episode self-review and predecision states; report costs and false alarms
check original errors, whether the new answer fixed them, and fresh decisions after reset separately
```

The [archive diagnostic](../../spikes/revision-audit/NOTES.md) is discovery only. Do not reuse those groups or the failed Farm prompts. Require a readout that distinguishes easy controls in both presentation orders and with the old answer labels swapped. Match independent evidence exposure across replay arms. A verified value that effectively discloses the correct choice is not the same as learning from a scalar final reward. Freeze data, endpoints, group count, missing-evidence handling, precision assumptions and costs before any run.
