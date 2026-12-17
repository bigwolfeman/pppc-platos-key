# Agent Note: Separate local choice from request meaning

Status: implemented

## Problem

The [normalization control failure](../../../../lab/spikes/normalize-invalid/NOTES.md) showed that a weak baseline and only one valid outside candidate can confound an apparent novel action gain.

## Decision

[Counterbalance deadlines per utterance](../../../../lab/deadline/PROTOCOL.md) over arbitrary workspace mappings. Freeze embeddings shared across the swaps and measure new readouts after charged, locally rendered comparisons. Keep input-only oracle ceilings and both lexical and stored-example controls. Strip all record identifiers and policy labels from the encoder bank.

## Alternatives considered

A random unbalanced split could allow a static preference for faster responses to win. Directly encoding an intent code would give away the semantic mapping. Calling the same repeated text an independent sample would exaggerate precision.

## Consequences

The study asks whether the frozen features let the sidecar fit local rules cheaply on these sentences. It cannot say that the rules arose from arbitrary unsupervised experience. Humanlike wording is not the same as real human work.
