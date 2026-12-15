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

## Observed

[Results](result.json): `Store.observe` with 256-difference blocks took 10.10 s total for four batches of 16 farms each (171 practice decisions in all), including writer load and disk replacement, versus 88.61 s for the earlier one-event moment updates alone. Four `Store.stage` publications added another 8.46 s. This engineering comparison used one CPU thread on the same host but different wall-clock runs and overhead; not a controlled throughput guarantee or a measurement on a Spark. Batching trades publication latency for fewer matrix passes.

Loading each staged candidate from disk reproduced **768/768** original selections (192 repeated tasks × 4 checkpoints, not independent cases). Max absolute score discrepancy 7.82e−14. Activating the 64-world reader and rolling back restored the 48-world reader while retaining the updated writer. The reference solutions are the single-event 16/32/48/64 readers, not the crop-only control. No new exposure to held-out rewards or simulation. To repeat against the original local operator workspace, set `PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and run `python lab/spikes/batched-preferences/check.py /path/to/workspace` in a disposable checkout.

## Numerical difference extension, after scoring

```
take only the 128 verified random action pairs from the separate one-extra-outcome trial
append 64 at a time, including ties as zero-valued constraints; reload writer between halves
keep A from the pair differences but use y = (return_j - return_i) / 1000 in b
stage a separate gap reader; require the same scores within 1e-5 and choices as the locked dual solver
```

No tuning or new reward calls. Use disjoint store kinds and test corruption or wrong-kind loads with manufactured inputs first.

The [gap replay](gap.json) used two 64-event batches with a disk reload between them; all 192 choices matched the locked numerical-gap arm and worst score error was 7.16e−13 or less. The candidate was never activated. This was an engineering replay within one Python process with a new `GapStore` object and state reload; it was not the earlier multi-process chronological test.
