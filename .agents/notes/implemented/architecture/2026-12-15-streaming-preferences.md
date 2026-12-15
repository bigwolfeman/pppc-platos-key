# Agent Note: Separate reader and writer footprints

Status: implemented

## Problem

A compact readout that requires replaying all public practice logs for each update is not yet a bounded home learner. The [fork study](../testing/2026-12-15-activation-forks.md) admits exact sufficient statistics for linear ranking.

## Decision

For a fixed encoder and renderer, accumulate verified preference moments in the [streaming writer](../../../../lab/stream_voice/PROTOCOL.md). Keep a small immutable serving vector separately, hold the moments only on the writer, and test a real restart. Fingerprint the encoder and reject mismatches. No internal example database; caller supplies verified returns, update ordering and deduplication.

## Alternatives considered

A recency buffer can forget old situations. Exact incremental moment updates preserve the batch optimum but require quadratic training memory and a stationary feature space. Protecting old predictions by hard constraints could block genuine revisions.

## Consequences

This complements the earlier frozen encoder, not a replacement for regular evidence or deployment safeguards. Do not assume the moments hide sensitive training inputs, preserve all acquired skills or support model replacement. The opt-in marking of feedback as verified is not a verifier by itself.
