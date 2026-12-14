# Agent Note: Train the interface, reset the fast weights

Status: implemented

## Problem

The [first fast branch](2026-12-13-fast-weight-receipts.md) affected both projects in nearly the same direction. Merely reducing the loss of the last correction did not teach a project-dependent response. Warm-up and a different learning objective can be confounded by seeing different examples, retaining warm answers, or changing the inference interface.

## Decision

The [paired studies](../../../../lab/binding/PROTOCOL.md) change the objective in a matched linear comparison, and change the initialization in a separate structured bridge comparison. Train the shared projections by differentiating through the same small learning process used for new conventions. Keep the frozen parent feature extractor, answer projection, fast-state dimensions, task evidence and learning schedules fixed between cold and warm readers. Start every new two-project stream with zero fast weights. Keep explicit-criterion performance and agreement, unrelated, repeated and swapped controls separate.

## Alternatives considered

Changing the parent itself defeats the frozen-host control. Keeping one hot-swappable adapter per project would bypass addressing. Replacing the first branch with an interaction model and attributing the entire difference to warming would conflate the architecture and training. Blindly incorporating a scalar failure as a new label creates false supervision; all practice choices have independently checked targets here.

## Consequences

The interface is explicitly told where the project name and each option body appear; its output direction is specific to the two answer tokens. The bridge can succeed as a small classifier without improving any general skill of the host. The cross-architecture comparison is only descriptive. It does not supersede the [chronological two-project test](2026-12-14-two-project-memory.md), which asks a different question about forgetting.
