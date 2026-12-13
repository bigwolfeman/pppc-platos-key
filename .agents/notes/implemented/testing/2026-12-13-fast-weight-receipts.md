# Agent Note: Separate fast writes from admission

Status: implemented

## Problem

A successful correction in a prompt can vanish on reset. A saved sidecar can also disguise a retrieval table or use a privileged task identifier. Moving an activation is not enough: an unverified correction can break a correct answer.

## Decision

The [fast-weight spike](../../../../lab/spikes/fast_voice/NOTES.md) uses one fixed-size branch shared by every input, with a frozen parent. A greedy decision creates an offline receipt before feedback. A trusted external correction can produce a new candidate but cannot mutate the active branch. Rebuild the forward pass after feedback instead of holding an autograd graph during work. Use a revision-bound, receipt-free serving checkpoint and a two-process test. The local loss gate is a mechanical check, never an authorization to deploy.

## Alternatives considered

The [existing scoped adapter](../../../../lab/decision_replay/adaptation.py) checks a caller-supplied project key; that would bypass the question of whether task context alone addresses this memory. Reading a note or replaying a donor state at inference also bypasses persistence. Direct parent edits sacrifice rollback and are outside the frozen-host charter; for one linear branch they need not even change expressivity. Nonlinear memory and a learned bridge need independent transfer evidence before adding complexity.

## Consequences

Only the tiny CPU mechanism has been verified. Correction provenance is the trusted harness's responsibility. Exact shielding of prior features can consume all write capacity, and a static branch can cross-talk. Do not silently remove protected directions after saturation. A missing observable distinction between two tasks cannot be learned away. See the [prospective post-reset test](../../../../lab/experiments/planned/2026-12-13-persistent-activation-corrections.md).
