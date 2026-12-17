# Agent Note: Mask unexecuted plans

Status: implemented

## Problem

[Gate supervision](2026-12-17-return-gate.md) normally requires a verified extra action. On many tasks the alternative cannot be executed, but predeclared exploration is possible within a sandbox.

## Decision

[Log one plan](../../../../lab/one_return/PROTOCOL.md) with a known uniform probability using a separate process. Center its measured work by a public action-independent estimate. Do not pass hidden outcomes to the fit.

## Alternatives considered

A deterministic chosen action cannot stand in for randomized feedback. Providing the exact average cost of both alternatives would reveal unobserved information.

## Consequences

Randomization can incur losses. Report the physical cost and compare to verified pairs. Application only to this offline controlled sandbox.
