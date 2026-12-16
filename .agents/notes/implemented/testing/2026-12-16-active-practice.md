# Agent Note: Separate situation and rival selection

Status: implemented

## Problem

An agent can afford far fewer verified alternatives than it encounters. [Sparse practice](2026-12-15-sparse-fork-outcomes.md) tested which rival to try but not which situation to revisit. Reusing the prior outcome tables for another strategy would not give a blind test.

## Decision

Use [online committee selection](../../../../lab/committee/PROTOCOL.md) with separate interventions on situation and rival, strictly earlier labels, identical per-window verification cost and separate clean serving. Resample entire independently trained streams. Exclude the prior catalogs and do not tune on the new test.

## Alternatives considered

Replaying disagreements on labels accumulated by a different policy misses the effect of the learner's own decisions. An ensemble at inference changes capacity. Every learner instead publishes just one readout.

## Consequences

The original numerical policy and task generator are specific to this game. Disagreement can select negligible differences, and maximizing over more options may favor larger menus. No claim of general uncertainty calibration, language-model capability or retention.
