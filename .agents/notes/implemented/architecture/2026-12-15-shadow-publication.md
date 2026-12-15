# Agent Note: Keep practice separate from serving

Status: implemented

## Problem

The [streaming writer](2026-12-15-streaming-preferences.md) accumulates external feedback, but running it must not automatically replace the active decision rule. Replays after interruptions can double-count a batch, and a failed update must not leave half a checkpoint active.

## Decision

Provide an opt-in local [store](../../../../lab/stream_voice/STORE.md). Under a single local file lock, verify an expected monotonically increasing sequence number, accumulate a trusted batch, then atomically replace a manifest pointing to a checksummed writer. Do not store raw events. Publish a detached reader candidate only on request; promote by exact candidate hash and keep the previous serving version for rollback. The active reader can run without access to any writer state.

## Alternatives considered

Writing directly to the serving path couples observation to admission. Keeping a per-event example replay store violates the interface under study. A rolling writer checkpoint does not support deleting arbitrary past observations; immutable recovery evidence belongs to the caller outside the reader.

## Consequences

This is a single-machine prototype, not a watcher installed on a workstation. Local trusted verifier and sequencing are required. It is not a sandbox, privacy guarantee, truth detector or protection against a malicious local process. A rollback changes serving only. The statistics still include all accepted batches.
