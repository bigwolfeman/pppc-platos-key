# Agent Note: Verify changed-world query costs

Status: implemented

## Problem

Even a [good translation](2026-12-16-grounded-readout.md) did not establish that a reader infers conditional action value rather than a recurring action preference.

## Decision

Use [actual in-memory queries](../../../../lab/query_voice/PROTOCOL.md) to compare both the acquisition policy and the training objective. Fix the verbs, vary the matching fraction, charge the index build, and require the same answer. No traces or costs exposed until the corresponding gate. Count execution steps, not throughput.

## Alternatives considered

Observed wall time depends on scheduling and noisy repeats. A proxy alone assumes its own break-even formula. Different actions between paired tasks confound recognition and adaptation.

## Consequences

The host is measured as a constrained actor, not a deployed database assistant. The instruction counter depends on SQLite version. Tests live on generated tables only.
