# Agent Note: Hold the loop fixed and replace the encoder

Status: implemented

## Problem

[The migration learner](2026-12-18-portable-rehearsal.md) cannot handle new language without the original host. A strong cheap comparator is needed before recommending GPU-backed deployment.

## Decision

Use [fixed hashed n-grams](../../../../lab/spikes/lexical-rehearsal/NOTES.md) for an offline, low-cost text path. Test matched schedules with the same single-bit policy. Mark as an exploratory control and isolate representations at the workspace boundary.

## Alternatives considered

A vocabulary fitted on the full stream leaks future inputs. A supervised embedding model adds another download and weakens portability. Replacing features in old trained weights without a reset uses the wrong coordinate system.

## Consequences

A text-only demo can run immediately without a model. Language features are not anonymous, and hash collisions can affect quality. Compare against the same task with the original features, not against a different calendar or richer feedback.
