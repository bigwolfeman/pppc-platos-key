# Agent Note: Restrict counterfactual feedback by construction

Status: implemented

## Problem

The [activation study](2026-12-15-activation-forks.md) verified every candidate on practice data. Normal work rarely gives that coverage, and a cost mask applied to prior full labels is not an independent test.

## Decision

Use fresh tasks and [one selected alternative](../../../../lab/one_dream/PROTOCOL.md). Lock assignments in advance. Submit only the union of the needed practice continuations and separate the label streams. Include one logged outcome with known propensity as a distinct estimator.

## Alternatives considered

Treating untried actions as wrong invents evidence. Reusing the old multi-fork schedule risks selecting masks on held-out returns. Full exhaustive practice changes the information budget.

## Consequences

One verified alternative still needs a trustworthy replay mechanism. Sparse action coverage can be poor. This does not supersede the denser intervention test or establish learning from arbitrary language episodes.
