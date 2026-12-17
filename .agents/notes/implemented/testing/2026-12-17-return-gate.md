# Agent Note: Gate updates from verified alternatives

Status: implemented

## Problem

[The paired gate](2026-12-17-paired-address.md) required knowing the correct branch in practice. That signal may not exist in normal operations.

## Decision

[Measure the choice of branch](../../../../lab/return_gate/PROTOCOL.md) on jobs with both plan outcomes. Derive the label only from candidate predictions and measured costs. Separate sampling from objective and gate update from value update.

## Alternatives considered

Tagging equivalent phrasings would repeat the old study. An unlabeled single reward cannot establish the alternative action's outcome. A forced oracle of plan choice overstates what an address alone can change.

## Consequences

Verification can be expensive. Conditional means and fraction of total work spent on alternatives are both needed. This design deliberately does not handle unseen actions or ambiguous reward sources yet.
