# Agent Note: Cross-platform acquisition test

Status: implemented

## Problem

[The portable reader](2026-12-17-portable-route-kit.md) demonstrates inference and interventions, not changing behavior from new receipts. Archived model states are not generally available outside this workspace.

## Decision

Port one deterministic stream of the [return gate](2026-12-17-return-gate.md) into a [NumPy-only demonstration](../../../../lab/portable_learn/README.md) and remeasure both physical alternatives. Separate the read process from practice. Check integrity of the archived inputs, labels, margins and the reproduction against the recorded run; handle SQLite version differences explicitly.

## Alternatives considered

Choosing a flattering stream would disguise uncertainty. Requiring an entire model just to verify the update adds a large barrier. Reading labels in the same process as forecasting makes accidental shortcuts harder to detect.

## Consequences

The small extract tests real feature and weight arithmetic, not the extraction itself. A fixed set of controlled examples does not show live deployment.
