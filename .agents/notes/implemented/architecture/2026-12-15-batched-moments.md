# Agent Note: Batch memory writes without merging decisions

Status: implemented

## Problem

The [streaming readout](2026-12-15-streaming-preferences.md) is small but copying its square matrix on every individual observation is slow. A naive concatenation of unrelated rows creates incorrect cross-world preference labels.

## Decision

Use a bounded scratch block of strict differences with per-event labels to [batch writes](../../../../lab/spikes/batched-preferences/NOTES.md). Reuse the same memory and staged publication contract. Reject the entire batch on malformed feedback. Keep single events available separately for immediate updates.

## Alternatives considered

Replaying the complete training set at every checkpoint defeats the design. Averaging each world's returns loses the within-world contrast. A lower-rank approximation changes the scientific question.

## Consequences

Floating point order may change small margins, so compare scores and choices. The API requires one independently verified batch; it does not deduplicate evidence or create unobserved counterfactuals. No automatic model replacement.
