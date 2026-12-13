# Agent Note: Isolate score-only policy learning

Status: implemented

## Problem

The [prior criterion transfer study](../../../../lab/experiments/successes/2026-12-11-authority-follows-evidence.md) had an explicit statement of the required criterion. A score from the environment is weaker: a failed choice does not say what would have been correct. A language agent that fails to make a valid call can confound that question with execution.

## Decision

In [the controlled simulator study](../../../../lab/score_memory/PROTOCOL.md), use a deterministic program to collect observations and execute the documented workflow. Freeze a serialized memory inside each serving block. Use score-compatible rules, recent-weighted replay, failures only and nearest episodic retrieval as alternatives. Count repairs and regressions separately on the untouched tasks. Keep the actor and learner independent of hidden labels. The upstream method interface exposes privileged fields to implementations, so guard the narrower public boundary and check snapshot continuity from logs.

## Alternatives considered

Updating from a hidden answer solves a different problem. Guessing every component of a failed composite decision was bad would invent training labels. A full language agent is important later but costly and unnecessarily confounds the mechanism here. A fixed-size decision list does not bound the offline history used to create it.

## Consequences

This is a simulator-specific scaffold with hand-written tool skills and a domain prior, not a new LLM benchmark result. The learner never sees the test partition. Carrying concepts to new domains, interpreting instructions, and replacing the program with a frozen model are separate tests. Keep the rule memory local to the simulation.
