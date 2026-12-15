# Agent Note: Separate construction and selection

Status: implemented

## Problem

The [field study](2026-12-14-field-choices.md) saturated two-way selection without reliably reaching the simulator reference. More holdouts with the same two schedules cannot test improvement beyond the proposal pool.

## Decision

Test [bounded search](../../../../lab/farm_search/PROTOCOL.md). Intervene on a single legal decision in a known practice state, finish the counterfactual trajectory and score the complete action before learning. At test retain only small weights and public rules, and match the constructor, deadline, number of trajectories and grader calls. Compare a crop-only learner and fixed arithmetic.

## Alternatives considered

Unlimited search hides the value of experience. Grading intermediate guesses on held-out tasks changes the feedback contract. A hidden reference plan is not a teacher available to the deployed policy.

## Consequences

The new split and offline supervision are explicit adaptations, not a replacement for the official benchmark. No inference about the parent LM or long-run forgetting follows. The field selector remains the control for its own earlier question.
