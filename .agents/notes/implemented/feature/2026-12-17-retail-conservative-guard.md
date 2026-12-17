# Agent Note: Retail conservative guard harness

Status: implemented

## Problem

The L1 study showed that an optimistic local reader recovers Hidden tasks but makes wrong changes where the documents are right. The interface forbids phase-dependent context, so optimism cannot be turned off at test time. The owner wants to know whether a phase-blind, more conservative rule keeps Hidden gain and reduces wrong changes, on the fresh Retail L2 setting, with matched controls and honest handling of shared windows and partial coverage.

## Decision

`lab/retail_guard/` imports the L1 actor, gates, parser and bridge unchanged and adds: an L2 plan wrapper (single-operation shapes only, one L2 documented rule from the public policy), a reader with a signed evidence term (kappa), a method bridge with four arms, an analysis with task and window-cluster intervals and a change ledger, and a Hydra entry (`configs/retail_guard.yaml`). The official `Runner` is used unmodified for `retail_l2`. Experiment, predictions and gates: [experiment](../../../../lab/experiments/refuted/2026-12-17-retail-conservative-guard.md). Method and boundary: `lab/retail_guard/PROTOCOL.md`.

## Alternatives considered

- Extending the actor to every L2 shape (multi-item subsets, ordered alternatives, numeric answers, place order). Rejected for proportion: a second actor several times the size, with many new unverified decision rules. Coverage is reported instead.
- Phase-dependent abstention at test time. Rejected: forbidden by the interface.
- Tuning kappa or adding a margin dial. Rejected: no tuning against real scores; the single sign flip is the principled change.
- Editing the L1 code in place. Rejected: old records must stay reproducible.

## Consequences

- Results cover only the supported share of Retail L2 for one schedule, a scripted actor, CPU. Not leaderboard numbers.
- Tests: `tests/unit/test_retail_guard*.py`. Upstream checks skip when the pinned copy is absent.
