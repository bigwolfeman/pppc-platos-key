# Agent Note: Seal the decision replay pilot

Status: implemented

## Problem

A cheaper operator needs to run a small experiment without silently combining a changed model, stale scores, a broken prompt or a partial output. Reusing the original mapping queue would place a second model on a second GPU and test a different capability.

## Decision

The [test register](../../../../lab/decision_replay/DESIGN.md) defines lab-only work under the [home learning proposal](../../proposed/architecture/2026-12-11-home-decision-replay.md). Separate Hydra stages require an intact predecessor under the same configuration. Store logits by exact prompt, deduplicate identical contexts across arms and reconstruct every scored decision and bank offline. A local source digest and full Git ID label the run. The [diagnostic amendment](../../../../lab/experiments/refuted/2026-12-11-counterfactual-write-selection.md#method) reuses existing forced and unassisted decisions to isolate selection from routing without running additional prompts. The checks detect accidental mixing, not deliberate tampering. Keep the original experiment entry point intact. The [operator guide](../../../../lab/decision_replay/RUN.md) distinguishes a fixture smoke from an actual experiment.

## Alternatives considered

A free-form generation task would mix parsing and coding skill with selection. A continuously updated agent would give each arm a different history. Both are appropriate later, not for this attribution test. A second seed on the same templates would not create more independent rule families.

## Consequences

This probe measures a three-way decision under supplied rules, not autonomous acquisition or patch quality. Exact repeats are cached; no stochastic sampling or paid judge is needed. Changing the protocol or model requires a fresh sealed directory. Run the CPU suite before allocating compute. Do not publish HTTP logs or private histories.
