# Experiment: Unrewarded format calibration

Status: success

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

## Results

[Tables and receipts](../results/2026-12-16-format-calibration/summary.md). On seven new styles the affine correction solved both sides of 349/665 reversal presentations vs 93 offset and 3 uncorrected. These are 95 unique reversals in repeated styles. On the earlier failed rendering, now with fresh workloads, 60/95 vs 0 uncorrected, +63.16 pp [+51.76,+73.96]. Shuffled anchors lost by +14.84 pp [12.54,17.35] excess cost. The deterministic cost heuristic got all 512 workloads right, so prefer that for this environment.

## Verdict

supported — affine saved 2.76 pp [2.07,3.47] mean fractional excess instructions vs offset alone across 32 whole streams. Decisions improved on 730/3,584 presentations and worsened on 294, leaving 2,560 ties. This is a conditional result with paired calibration and known format. A compact record format was worse in mean cost than the offset.

## Updated hypothesis

A change in rendering can mix operational coordinates without destroying all their information. Learning the correspondence to an already useful reader can help without new rewards, but only after obtaining examples of that format. Test coverage before activating a specific calibration.
