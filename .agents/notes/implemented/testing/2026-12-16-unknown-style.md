# Agent Note: Avoid privileged style routing

Status: implemented

## Problem

[Per-format affine calibration](2026-12-16-format-bridge.md) assumes a known format at test time. A system that needs a manually assigned adapter for each input does not solve open-world learning.

## Decision

Compare [pooled translation and centroid selection](../../../../lab/blind_bridge/PROTOCOL.md) with and without the test style among the calibration examples, holding all preceding reward supervision fixed.

## Alternatives considered

A hand-crafted regular expression would succeed for known templates but reveal nothing about activation-only access. Calibrating from the audit batch would give the method extra information.

## Consequences

Template familiarity and task familiarity are not the same. Even when the appearance is new, the underlying job and variables are unchanged.
