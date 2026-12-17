# Agent Note: Account for global movement

Status: implemented

## Problem

The [single-response pilot](../../../../lab/spikes/one-pass-public/NOTES.md) used different learning rates across acquisition policies. A shared intercept can make one request dominate the next without any semantic similarity.

## Decision

[Freeze rates and separate action selection from updates](../../../../lab/bias_stream/PROTOCOL.md). Cross bias presence with policy and step size and include same-log shadows. Fresh held-out requests come from unused public training rows. Skewed action base rates test where the supposedly harmful term may help.

## Alternatives considered

A retrospective learning-rate sweep could not establish an independent prediction. Deriving an unbiased all-action label from a single failure is not possible without further assumptions.

## Consequences

Changing actions changes training data. Compare the causal effect on chosen trajectories separately from estimation on identical observations. Condition uncertainty on the fixed language sample and chosen stream policy.
