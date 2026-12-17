# Agent Note: A small conditional promotion head

Status: implemented

## Problem

[An input-based scope](2026-12-17-crossed-addressing.md) does not answer whether a particular intervention is worth making.

## Decision

[Estimate the cost of acting](../../../../lab/meta_gate/PROTOCOL.md) over independent past training jobs left out of the candidate fit. Give the same budget to a simpler direct update control. Share only normalized score features and measure both policies under identical fresh actions.

## Alternatives considered

Choosing the better intervention on the upcoming test example would be an oracle. Estimating improvement on the candidate's fit sample is optimistically biased.

## Consequences

This is a conditional support and reliability check. The extra practice jobs need to be accounted for and real one-plan logs cannot substitute directly for verified comparisons.
