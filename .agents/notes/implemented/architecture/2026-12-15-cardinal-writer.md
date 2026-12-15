# Agent Note: Keep value differences separate from signs

Status: implemented

## Problem

[One extra verified outcome](../testing/2026-12-15-sparse-fork-outcomes.md) supports both ordinal labels and numerical returns. A gap-trained reader cannot resume training from ordinal statistics, and ties should count as zero-valued constraints only under the numerical objective.

## Decision

Expose a distinct `GapMemory` and `GapStore` alongside [batched preferences](2026-12-15-batched-moments.md). Require two actual comparable numerical outcomes, store targets in thousands of return units, and distinguish objective kind in writer checkpoints and store manifests. Reject mixing. No change to default sign behavior or already graded results.

## Alternatives considered

Converting scores to signs discards the extent of a mistake. Comparing uncalibrated numbers across tasks as absolute values conflates difficulty with payoff. A single logged outcome is not a paired event.

## Consequences

Use an independently authorized, stable reward scale. A tie constrains the predicted gap toward zero. Numerical offsets cancel within a pair, but rescaling different tasks independently changes their relative influence. The served vector is detached; it can rank but cannot reconstruct evidence. Validate against the frozen dual solution without treating playback as a new experimental trial.
