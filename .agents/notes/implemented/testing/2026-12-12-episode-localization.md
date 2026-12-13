# Agent Note: Locate a learning opportunity within a trajectory

Status: implemented

## Problem

A [verified failure](../../../../lab/spikes/mistake-detector/NOTES.md) does not indicate which assumption or action to revisit. A convincing critique, an improbable phrase and a costly error are different observations.

## Decision

[Use benchmark-specific boundaries](../../../../lab/introspection/PROTOCOL.md) to expose visible episodes to a whole-record self-review and prefix-only probes. Retrieve observed evidence rather than treating a proposed explanation as an established policy. In a separate Farm development harness, measure the consequence of changing each action with the same simulator and all other decisions fixed.

## Alternatives considered

Treating terminal scores as gold error labels on each action corrupts credit assignment. Replaying an API record locally cannot recover the provider's original probabilities. Selecting the highest-entropy token can prioritize punctuation instead of an actionable choice. A second model's state is not a reusable map without a separate alignment test.

## Consequences

The full review costs an extra call and may abstain. Activation evidence is specific to a local checkpoint, layer and renderer. The scanner must not see test rewards or privileged simulator internals. Score-driven transfer and improvement of the learning method itself require separate evidence; no official result follows from the offline checks.
