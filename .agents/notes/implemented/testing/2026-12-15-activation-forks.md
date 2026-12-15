# Agent Note: Separate action identity from case evidence

Status: implemented

## Problem

The [earlier choice test](2026-12-14-field-choices.md) had very few changes of winner among two fixed policies, and [direct numerical planning](2026-12-15-farm-proposal-search.md) supplied privileged feature engineering. It is unclear what a language-model representation supports.

## Decision

Score a legal fork using [frozen candidate representations](../../../../lab/farm_voice/PROTOCOL.md), one causal view before and one after situation text. Evaluate every action in the same real continuation only after sealing all test choices. Keep task-specific learned weights outside the parent and delete the VM after feature export.

## Alternatives considered

A full neural rollout requires returning to the GPU after every modified action. Choosing between two whole planners risks rediscovering the reliable planner. Both answer different questions.

## Consequences

A read-only activation bank is an experimental cache, not the deployed policy. This tests decision scoring, not generative steering. Earlier full-plan tests remain independent.
