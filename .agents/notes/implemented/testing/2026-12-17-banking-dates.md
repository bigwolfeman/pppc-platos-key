# Agent Note: Use an independent release for layer confirmation

Status: implemented

## Problem

[Local deadlines](2026-12-17-local-deadlines.md) gave a promising post hoc result on a small prompt set. Selected layers must be tested on independent language before becoming defaults.

## Decision

[Fix layer, solver, alternate row labels and comparison](../../../../lab/bank_dates/PROTOCOL.md) in advance and use an attributed public dataset with a stable train-test partition. Avoid raw-text redistribution. Separately account for two-view cost and mapping uncertainty.

## Alternatives considered

Reusing uniquely hand-authored synthetic text cannot adjudicate topic bias. A classifier that sees intent identities would bypass the point of measuring the host's representation.

## Consequences

The pretraining corpus may contain public utterances. Newly randomized deadlines are balanced despite this possibility. Generalization is to workspace-specific assignments, not to novel financial facts.
