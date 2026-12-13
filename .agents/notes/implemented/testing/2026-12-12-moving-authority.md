# Agent Note: Separate historical identity from current authority

Status: implemented

## Problem

In the [fixed-source test](../../../../lab/experiments/successes/2026-12-11-reasons-across-actions.md), selecting the same report indefinitely was correct. That design could not tell whether the model understood the reason for trusting a source. Memorizing a report and following the actual governing criterion made the same predictions.

## Decision

[Move exactly one of two report properties](../../../../lab/authority/PROTOCOL.md) and cross it with a matched policy twin. The same incident is compatible with either policy. One edit should change trust and the other should not. Require both decisions to be correct. Fit a simple cue reader on separate reviews, freeze its record before generating the new situations, and count abstentions. Use an independent parser to check the emitted evidence and lookup. Test action selection separately from direct source choice.

## Alternatives considered

A fixed pair of source labels cannot represent a change of authority. Supplying the explicit current source measures execution rather than retrieval or transfer. Selecting a response by knowing whether the trial is a switch would leak the answer. Asking the writer to infer the policy from the incident alone is underdetermined.

## Consequences

The cue writer classifies a restricted grammar, not arbitrary feedback. Its calibration phrases repeat across scenarios. The paired host experiment still needs a separate 9B measurement. Twin and blind controls bound what a system can infer without the reason. Role assignment, stale decisions and the shorter source-only probe help localize a failure without claiming access to the actor's beliefs.
