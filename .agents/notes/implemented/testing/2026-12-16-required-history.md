# Agent Note: Require an identifiable temporal intervention

Status: implemented

## Problem

The [history-sidecar test](2026-12-16-recurrent-history-sidecar-harness.md) cannot by itself tell whether the recurrent circuit can use a cue absent from the current features.

## Decision

Use an intentionally paired [delayed-rule control](../../../../lab/experiments/successes/2026-12-16-delayed-rule-control.md) with one changed cue, including explicit-rule and swapped-history checks. Keep the original learning settings.

## Alternatives considered

Simply clearing the history of a trained policy creates a test-time distribution change. A model trained from scratch without history is a stronger control. A task with future labels in the present state would not isolate recurrence.

## Consequences

This identifies reliance on an earlier instruction within a single task, not learning across sessions or transfer to genuine work. No change to the earlier verdict.
