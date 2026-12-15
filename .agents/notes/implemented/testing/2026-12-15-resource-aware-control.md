# Agent Note: Challenge the search prior

Status: implemented

## Problem

[Proposal correction](2026-12-15-farm-proposal-search.md) beat a simple fixed priority pool. The parent code already supplies numeric features; the gain may be available without fitting.

## Decision

[Resource-aware control](../../../../lab/farm_challenge/PROTOCOL.md) fixes earlier learned parameters while permitting an independent public-rule expert to exploit the same features without a magnitude bound. Lock new catalogs and audit in separate processes.

## Alternatives considered

Altering practice or stacking the expert with the learner would lose the frozen-transfer comparison. Using an unbounded optimizer would change the budget.

## Consequences

The expert is one design, not an optimality bound. Its failure or success does not replace the first experiment, and neither is an unrestricted agent benchmark.
