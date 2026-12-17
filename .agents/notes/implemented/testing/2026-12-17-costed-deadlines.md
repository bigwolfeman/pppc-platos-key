# Agent Note: Pay for chosen dates

Status: implemented

## Problem

[Full calendar supervision](2026-12-17-local-deadlines.md) is stronger than a typical single response to an action. Need an honest comparator for fewer outcomes.

## Decision

[Mask receipts](../../../../lab/deadline_sparse/PROTOCOL.md) with a fixed randomized logging policy. Compare breadth against exhaustive and early-stopping strategies, without accessing hidden answers during learning.

## Alternatives considered

One directly correct label at the cost of one binary decision would misrepresent the feedback contract. Avoid constant zero targets that erase useful rejections.

## Consequences

Equal budgets do not guarantee equal information. Explicitly count redundancy and incomplete evidence.
