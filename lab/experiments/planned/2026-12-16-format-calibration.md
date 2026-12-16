# Experiment: Unrewarded format calibration

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC overnight · semantic coordinates

## Question

Can 32 unlabeled paired descriptions restore an existing reader on new renderings of a workload better than just correcting the mean offset?

## Hypothesis

The [exploratory calibration](../../spikes/format-drift/NOTES.md) suggests some operational differences remain after a dramatic format failure. Inferred variables may mix across coordinates as their verbal roles move. A small affine map in the inferred coordinates can correct offsets, scales and rotations without observing any plan costs. Separate calibration per known format is a substantial assumption.

## Predictions

Main prediction: joint affine correction beats offset correction on mean excess query cost over seven fresh styles, 95% paired interval entirely positive for savings.

Other predictions: affine restores more both-correct reversals than the unchanged translated reader on the old failure style; paired affine beats fitting the same map with shuffled anchor pairing on the seven new styles.

If supported, test automatic routing without format labels and extension to actual verbal observations. If not, test fresh language inputs where structured coordinates are unavailable. If inconclusive, inspect per-style and per-family effects before increasing compute.

## Method

```
freeze previously trained translator and cost readers; no training on new rewards
collect unlabeled paired descriptions of independent public anchor workloads in standard and target style
fit offset, affine and shuffled affine maps in four predicted dimensions; compare a simple direct quantity calibration
compile and reload the per-style reader; seal all decisions before any evaluation plan is executed
run two actual SQLite plans, check exact answers, compare all costs and both sides of reversals
```

[Detailed protocol](../../format_bridge/PROTOCOL.md). Locked after prior results, before new capture. No claims about free form decoding.
