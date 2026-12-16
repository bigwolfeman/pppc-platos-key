# Agent Note: Match tool feedback budgets

Status: implemented

## Problem

The [size-bin comparator](2026-12-16-verifiable-tool-choice.md) uses calibration only; the learned reader sees more source files. Choosing the simpler reader after observing its scores needs a separate transfer corpus.

## Decision

Apply the same one-rival differences to a table, ordinal control and numerical writer in a [separate Go test](../../../../lab/codec_transfer/PROTOCOL.md). Freeze scores before any new grading. Keep both percentage and byte outcomes.

## Alternatives considered

Adding a more flexible reader on the same two evaluated projects risks rewarding post-hoc tuning. Giving the table every unobserved grade makes the comparison unequal in the other direction.

## Consequences

The third source release measures transfer, not performance on private files. It does not alter the previously locked questions. No user data is required.
