# Agent Note: Isolate committee overhead

Status: implemented

## Problem

In [active practice](2026-12-16-active-practice.md), uniform selection and voting used the same diagnostics. That matches research overhead but does not establish whether paying for multiple readers is worthwhile.

## Decision

Share a single slate of nominated pairs, use [arm-specific selectors](../../../../lab/close_call/PROTOCOL.md) and time observation plus updates separately. Run a new independent schedule without changing the serving rule. Keep the same verification budget.

## Alternatives considered

Voting over all rivals needs more candidate scoring and introduces menu-size effects. Picking by value spread is not the same as voting about the winner. Powers of a single score do not estimate model disagreement.

## Consequences

Timing includes Python implementation overhead and numerical choices; results do not extrapolate to a 9B language model. No change to the first trial.
