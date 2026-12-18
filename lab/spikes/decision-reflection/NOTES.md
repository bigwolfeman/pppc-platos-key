# Can an apparently good alignment reverse every decision?

Post hoc geometric diagnostic motivated by [iKey](https://yjzheng.com/ikey/), not a reproduction, fit or forecast. Use all held inputs from the closed second-bank transfer study, only the final spaced policy for each balanced clean workspace. No new model, no learning, no selection by outcomes.

```
check model, held inputs and choices against the published hashes
for each frozen 4096 x 4 weight matrix W, obtain Q spanning columns W[:,1:]-W[:,0]
reflect centered unit requests x in the orthogonal complement of Q: x' = x - 2 QQ^T x
check score differences negate, pairwise products unchanged, and predictions match argmin
report angular change, decisions changed and success under both coordinate systems
```

This is a different worst-case map for each policy, chosen with its weights (not its labels). It is **not** a shared host alignment or evidence an estimated map will make this error. A reflection preserves all within-cloud distances, not the distribution at specific original coordinates. This cannot contradict a theorem requiring distributional matching and a unique symmetry-free solution. It diagnoses the inadequacy of convenient validation metrics. With a perfectly co-transformed reader, predictions must be preserved. Report the actual fraction of vector energy touched; do not assume isotropy.

## Result

The synthetic matrix sanity check passed. On the published 32 blocks × 4 rotations × 3,080 rows, every original action reproduced. Median corresponding cosine **0.98494** (5th–95th percentiles 0.95093–0.99776); mean energy in the affected 3-dimensional subspace **0.949%**. Yet **394,240/394,240** choices changed: 225,491 correct became 37,433. Untouched geometry within each cloud follows algebraically from orthogonality; the script checks a 25-row Gram subset in each workspace. Co-reflection of head and inputs restored scores to numerical tolerance. See [raw summary](result.json).

For any competing actions i,j, the new score gap is the negative of the original because w_i − w_j belongs to span(Q). More generally, if mapping error is e on the centered unit representation and the current winner is i, all its decisions are safe when |eᵀ(w_i−w_j)| is smaller than the winning gap against every j. Check these projections and decisions on held-out paired probes, even if fitting is unpaired. A center mismatch can also shift every margin.

Run after [the full training reproduction](../../rehearsal_transfer/README.md): `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python lab/spikes/decision-reflection/check.py "$ROOT"`. Checks exact original checkpoint digests and predictions; other numerical builds may trip the parity gate. No claim of actual 9B-to-another-model transfer. This is a construction, not a sample from likely alignment errors.
