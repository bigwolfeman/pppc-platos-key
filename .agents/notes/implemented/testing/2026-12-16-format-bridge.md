# Agent Note: Correct a new format without costs

Status: implemented

## Problem

[Query decisions](2026-12-16-query-cost-reversals.md) failed catastrophically when the same information appeared in a new order. An exploratory paired replay recovered some decisions; repeated cases do not prove generalization.

## Decision

[Hold out both situations and seven wordings](../../../../lab/format_bridge/PROTOCOL.md). Compare a joint affine correction vs a translation in a frozen predictor of four operational variables. Fit using only separate unlabeled pairs. Keep earlier failed style for replication, outside the primary.

## Alternatives considered

Raw high-dimensional alignment is underdetermined at 32 pairs; another layer sweep or calibration on the audit set would not answer the prospective question.

## Consequences

The intervention depends on identifying the format. Per-style executable choices are repeated measurements, not independent evidence across workloads.
