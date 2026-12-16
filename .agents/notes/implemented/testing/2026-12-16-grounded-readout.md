# Agent Note: Isolate state supervision from reward supervision

Status: implemented

## Problem

[Crossed acquisition](2026-12-16-crossed-acquisition.md) changed the serving representation with identical labels and found a substantive difference. Predicting the right task-level facts does not necessarily distinguish alternatives.

## Decision

Teach a [coordinate map](../../../../lab/state_map/PROTOCOL.md) only from already observable facts on a separate practice archive. Match prediction width, score raw readouts and a no-LM parser, and separate within-case errors from overall reconstruction. Test swapping only estimated conditional coordinates after sealing the legal actions.

## Alternatives considered

A directly trained payoff model absorbs the old policy's preference. Reusing the old audit for training loses its evidential value. Selecting a layer from earlier favorable numbers would turn an exploratory signal into an unearned claim.

## Consequences

The map is an engineered inductive bias with additional training cost. Parser agreement gates allow a direct control. The intervention is diagnostic only. This is not a test of long-term retention.
