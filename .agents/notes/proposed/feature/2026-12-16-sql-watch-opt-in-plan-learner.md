# Agent Note: SQL watch opt-in plan learner

Status: proposed

## Problem

The older [SQLite study](../../../../lab/experiments/results/2026-12-16-sqlite-conditional-reader/summary.md) found that the closed form 3Q(1−p) > 9 already solves its task, so a neural reader had nothing to learn. That says nothing about query families the formula was not built for, or about how a small local system should acquire a correction from real executed outcomes without trusting unverifiable feedback.

## Proposal

Keep a standalone opt-in lab tool, [lab/sql_watch](../../../../lab/sql_watch/README.md), that starts as exactly the frozen heuristic, spends a limited amount of rival-plan verification on the jobs it is least sure about, accepts only replay-verified signed receipts, and publishes a 48-weight snapshot only through a gate on never-fitted receipts. Receipts stay apart from weights; serving reads one weight file. The tool lives in `lab/`; nothing is promoted to `src/`.

## Alternatives considered

A neural reader over prompts (rejected by the older study for this task). A learner that fits on all verified receipts with no gate (kept as the `watch_nogate` arm). Trusting a caller flag `verified=True` as the stream store does (replaced here by HMAC plus exact replay of both plans). A wall-clock cost (not replayable; CPU is recorded as advisory only).

## Acceptance criteria

The [experiment](../../../../lab/experiments/successes/2026-12-16-sql-watch-verified-plan-learning.md) is filed with its verdict; unit tests in `tests/unit/test_sql_watch*.py` pass without network or ignored checkouts; forged, replayed, tampered and shuffled receipts are rejected; a clean store rebuilt from receipts reproduces the identical snapshot.

## Risks

Ticks count VM instructions, not C-level btree work, and disagree with CPU on many jobs; verification spends whole rival plans; the expert baseline was written by the tool's author; one SQLite build and simulated jobs only. Do not read a result here as evidence about personal assistants or real databases.
