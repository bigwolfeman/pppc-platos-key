# Agent Note: Test sign-independent features explicitly

Status: implemented

## Problem

The [required-history control](2026-12-16-required-history.md) motivated a second-order response. A larger trainable network changes optimization alongside the representation, and example-based dual prediction could be mistaken for a standalone branch.

## Decision

Keep the [crossed study](2026-12-16-crossed-acquisition.md) observations unchanged. Fit a centered, scale-matched kernel comparison and compile the second-order readout to eigenvectors and signed coefficients. Do not swap the test cue at deployment. No retrieval of previous practice rows.

## Alternatives considered

Per-pair centering makes two candidate vectors exact opposites, making the pure quadratic comparison degenerate. A per-stream practice-only mean preserves relative distances without accessing held-out cases. Kernel ridge still changes the inductive bias and is not an experiment on recurrence.

## Consequences

Reader storage grows with rank; account for it, including the center. Retaining an implicit span does not imply privacy or novel transfer. This does not supersede the linear study.
