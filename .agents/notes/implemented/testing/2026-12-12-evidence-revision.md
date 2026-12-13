# Agent Note: Separate a missed decision from useful future memory

Status: implemented

## Problem

The [small Farm diagnostic](../../../../lab/spikes/weak-spans/NOTES.md) had a collapsed actor. An unlikely span is not a verified error. A correction can also be useful for the last decision but irrelevant when conditions change.

## Decision

Use [aligned numeric replay](../../../../lab/revision/PROTOCOL.md). Score the same two complete action spans with identical token positions under an estimate, checked measurement, irrelevant change and opposite-direction update. Compare the resulting distribution shifts with direct whole-episode review, initial uncertainty and a historical activation contrast. Freeze a single measurement per policy and farm off-machine before transferring the next season's inputs to a restarted process. Score actual flips and resulting next-season profit separately against the pinned Farm simulator on CPU.

## Alternatives considered

A post-hoc explanation cannot validate its own diagnosis. Appending extra facts changes positions and prompt length. Choosing the most helpful slot after seeing future scores would measure an oracle. Resampling individual offers overstates independent evidence. The official Farm task does not reveal the full feedback used in this control.

## Consequences

The result is limited to an adapted simulator with verified crop measurements, not the official RSI or CL benchmark. The intervals refer to generated farm instances. The host sees no counterfactual tables. Local calibration labels are privileged. Do not deploy memory updates or treat a changed state as grounded knowledge without the downstream checks.
