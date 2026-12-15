# Agent Note: Distinguish serving replay from live inference

Status: implemented

## Problem

The [staged reader](../architecture/2026-12-15-shadow-publication.md) takes activation vectors. A testable end-to-end boundary must also render a public question and return a complete submitted action without using reward data.

## Decision

Use the same Farm event and candidate ordering, inject an encoder callback, and separate [an offline-only pinned local loader](../../../../lab/stream_voice/STORE.md) from cached activation replay. Require public schema and compare output strings exactly in replay.

## Alternatives considered

An index of selected outcomes would not test the readout. Automatically downloading the model on an evaluation host could spend resources unexpectedly.

## Consequences

No automatic access to private work or real tools. Matching the archived plans does not establish that another hardware and tokenizer stack will produce the exact same activations. No supersession of the scientific protocol.
