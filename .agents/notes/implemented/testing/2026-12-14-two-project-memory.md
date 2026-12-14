# Agent Note: Separate project identity from routing

Status: implemented

## Problem

Identical prompts with opposed hidden goals are impossible for a deterministic reader. A special branch per project instead hands the model the answer to the addressing question. Different answer frequencies could also make a label bias look useful.

## Decision

Use paired project names in the [two-project transfer test](../../../../lab/voice_transfer/). Both projects share one memory and observe matched reports with opposite governing priorities. Pair a required switch and an irrelevant change; a constant answer cannot solve a pair. Keep scope and correctness labels separate from the tasks passed to the model. Verify matching prompt structure, visible names, disjoint inputs, and parent-only and text controls. Bootstrap across streams, not individual prompts. The [fast writer](2026-12-13-fast-weight-receipts.md) remains a mechanical reference, not deployment logic.

## Alternatives considered

The old authority twins require extra context to disambiguate the goal. Passing a project-to-module map bypasses learning. Scoring only practice items cannot distinguish generalization from a repeated output token. Scoring only after B cannot distinguish forgetting from failure to learn A.

## Consequences

A win here is narrow: two projects per independent branch, known decision vocabulary and supplied feedback. Compare a protected and an unprotected reader after the same A checkpoint. Not a comparison of long-term service memory or a test of autonomous correction discovery.
