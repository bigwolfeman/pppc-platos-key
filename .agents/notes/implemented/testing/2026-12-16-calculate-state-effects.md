# Agent Note: Control for known public mechanics

Status: implemented

## Problem

[Grounded translation](2026-12-16-grounded-readout.md) compresses candidate facts, resources and their interactions in one map. It could lose arithmetic relations even if a global variable is well estimated.

## Decision

Run an additional [common state comparison](../../../../lab/state_math/PROTOCOL.md) before the same test grades open. Hold action metadata fixed. Include individual estimates and legal bounds without Qwen to separate the benefit of the rules and action availability.

## Alternatives considered

A learned readout alone can reward state estimates that spuriously vary across the menu. Giving the experimental learner the exact resources would replace translation rather than testing it.

## Consequences

The legal set itself reveals information about the world. Report whether it explains the gain. This does not supersede the original direct translation comparison.
