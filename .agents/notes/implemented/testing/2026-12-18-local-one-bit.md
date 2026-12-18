# Agent Note: Persist one pending observation

Status: implemented

## Problem

[The new replay](2026-12-18-portable-rehearsal.md) uses a simulated oracle in one process. A practical interface must wait for feedback safely across restarts and not publish rehearsal data as inference weights.

## Decision

[One-outstanding-event workspace](../../../../lab/portable_rehearsal/WORKSPACE.md) with a locked, checksummed numeric checkpoint, explicit skip, explicit flush and a minimal separate export. Default manual choices are greedy. Exploration is opt-in. Require matching event identity for each answer; never infer a rejection from silence.

## Alternatives considered

A log of complete transcripts would be easy to inspect but unnecessary and sensitive. A live service or editor integration would change the user's system without authorization. An append-only log is not sufficient alone to prevent double observation on restart.

## Consequences

The interface is synchronous, supports four fixed choices, does not judge incoming answers and cannot protect against a hostile writer on the same account. No change to the measured algorithm or the schedule in the ongoing measurement checkout.
