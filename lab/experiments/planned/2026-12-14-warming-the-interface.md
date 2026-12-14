# Experiment: Warming the interface

Status: planned

Date proposed: 2026-12-14
Owner: PPPC home · frozen-host alignment

## Question

Can a sidecar learn *how to learn* from its frozen parent on disjoint tasks, carry just that interface forward, then bind new project conventions more successfully than the same sidecar initialized at random?

## Hypothesis

A frozen parent may have relevant features that a random branch cannot compose. Training shared projections for the success of subsequent fast updates, rather than retaining prior task-specific fast matrices, may align the interface. The strongest competing explanation is that a structured multiplicative read alone is sufficient.

## Predictions

Main prediction: with the same contrastive adaptation budget, a warmed bridge beats its cold initialization on complete four-answer conflict groups, paired family interval above zero.

Other predictions: swapping the project association during fast learning reduces warmed transfer; warming also helps under paired cross entropy.

If supported, challenge the learned interface under changed output vocabulary and natural, unmarked project context. If not, prefer the simpler cold bridge if effective, or separate task evidence encoding from output steering if both fail. If inconclusive, report the paired uncertainty and plan fresh data rather than extending training on audit streams.

## Method

```
measure project and evidence activations from ordinary prompts of disjoint warm-up streams
from zero fast weights adapt to each stream's verified practice outcomes under two objectives
optimize shared projections for transfer to other examples of those same warm-up streams
discard all warm-up fast matrices; freeze the shared projections
start fresh projects; adapt identical fast matrices from zero using only their practice feedback
freeze and restart; compare warmed vs cold on the same new tasks, with no historical inputs
also test unrelated and same-answer controls and swapped project associations
```

[Method lock](../../binding/PROTOCOL.md). The parent remains frozen. This tests one way of training an interface alongside Qwen, not simultaneous updates to the foundation model. The bridge is a structured two-label neural readout, not general open-ended learning. Only the within-architecture warm vs cold difference identifies the effect of warming.
