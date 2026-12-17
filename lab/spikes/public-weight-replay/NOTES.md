# Can the public-task result be served without the original examples?

Engineering verification of the [public request study](../../experiments/successes/2026-12-17-public-intent-transfer.md), not a new performance study. The reported computation used the dual for efficient fitting across 128 local policies. This can retain training features at evaluation time. Verify an actual weight-only read in a new isolated process. Do not ship raw customer queries or any individual hidden states. A tiny set of aggregate *learned weights* is different from a model checkpoint or a transcript, and may still encode information about the synthetic task. No claim of privacy guarantees.

```
fix two source representations: final pre-head raw view and two-view mean, 16 practice items per intent
center and unit-normalize using the practice-only mean
compile the old ridge dual for each workspace to one 4096 × 4 matrix and 4-vector bias; verify all decisions at FP64
compare FP32 independently at the same decision threshold and count changed top choices across all 128 settings
export only the first workspace's readouts (fixed before export), including centering and normalization constants
isolate the reader in a new process with only weights and fresh input vectors; never give it the source library, supports, or text
audit against committed study predictions, include degenerate/invalid input tests and a portable synthetic-vector check
```

The setting-specific action map is synthetic and not a real service-level agreement. Attach the source revision, layer, exact prompt semantics, ordinal candidate meanings and original Banking77 attribution. Predeclare one workspace export at both precisions only if needed: if all choices at FP32 match, use FP32; otherwise ship FP64 to preserve source precision and include the FP32 discrepancy. Keep raw activation arrays out of Git. No paid work.
