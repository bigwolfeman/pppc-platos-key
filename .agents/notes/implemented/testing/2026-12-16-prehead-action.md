# Agent Note: Separate contextual gain from generic bias

Status: implemented

## Problem

A learned cost difference can rank alternatives without demonstrating an intervention on model state. A forced token margin can also improve for the wrong reason by adding a generic bias to one action.

## Decision

[Replay the recorded head](../../../../lab/query_patch/PROTOCOL.md) and explicitly compare a single constant with a state-conditioned update of identical rank. Use only one prompt per example. Keep the conditional paired regression prediction separate. Use simultaneous decision seals on the same workload.

## Alternatives considered

Replacing the answer with the sign of a cost regression cannot by itself say whether the underlying model margin added anything. Live activation updates require replaying the parent and are reserved for a useful candidate.

## Consequences

Numerical parity is testable without a second rental. No inference about arbitrary text decoding, broad portability or end-user benefit follows from two rows of a fixed head.
