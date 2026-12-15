# Batch the writer

Engineering spike after the [single-event measurement](../../experiments/results/2026-12-15-incremental-activation-memory/summary.md). The 4,096-dimension reader is small, but each practice decision in the naive writer updates a 128 MiB matrix. Can a batch implementation produce exactly the same actions without one matrix pass per event? No extra rental or simulated feedback. This is not a new generalization claim.

```
validate each verified event before committing the batch
stream strict signed differences in private scratch blocks, never form cross-event pairs
add D-transpose D and D-transpose y once per full scratch block, or once at end of batch
commit only after all validation, persist and stage a reader through Store
first test fabricated streams against per-event training including ties and errors
replay same public activation study as four publications of 16 worlds, resume between each
check scores and choices against exact single-event checkpoints on the same recorded tasks
measure elapsed writer, disk and solve time separately, without grading or changing the learner
```

Use a default scratch block of 256 FP64 rows (8 MiB at 4,096 dimensions). Thread limits as in the original run. Include disk checks and reload, no performance threshold or choice of size on audit outcomes. Never call this constant transient memory in the activation width: multiple full matrices can coexist. The original commits and timings remain unchanged.
