# Experiment: SQL watch verified plan learning

Status: planned

Date proposed: 2026-12-16 UTC
Algorithm: none, standard method (online ridge on verified outcomes); code and pseudocode in [lab/sql_watch](../../sql_watch/README.md)
Owner: PPPC overnight study · standalone opt-in CPU watcher (agent session)

## Question

The older [SQLite plan study](../../experiments/results/2026-12-16-sqlite-conditional-reader/summary.md) showed that the closed form 3Q(1−p) > 9 picks the cheaper plan for 1,533 of 1,536 `SUM ... WHERE k=1` tasks, so a neural reader had nothing to add there. Does a tiny portable online system, that starts as exactly that frozen heuristic, find where the heuristic is wrong on query families it was not built for, spend a limited amount of extra verification on the rival plan, and change decisions on fresh jobs to cheaper plans, while rejecting feedback it cannot verify?

## Hypothesis

The frozen heuristic carries over badly to existence checks with early exit, range counts, two-column covering sums and filtered ordered limits, because its only inputs are Q and one fraction. A 48-weight log-linear ridge, centred on the heuristic and fitted only on locally re-executed, signed, replay-verified rival outcomes of fresh practice jobs, learns per-family corrections that lower executed SQLite work on independent held-out jobs. A strong human cost model for these families, calibrated on the same receipts, is the competitor that could make the learner unnecessary; whether it does is measured, not assumed.

## Predictions

Behaviours against the frozen heuristic and the named controls. No thresholds.

Main prediction (only this one answers the Question):

- On fresh independent streams, the `watch` arm (uncertainty-targeted verification, gated snapshot) executes fewer total SQLite work ticks on its held-out test jobs than the frozen original heuristic, paired by stream, with the 95% bootstrap interval over whole streams entirely on the side of fewer ticks.

Other predictions (at most two):

- Net of verification, the watcher does **not** pay for itself at this test length: the mean over streams of (test ticks saved − rival-verification ticks spent) is below zero, because verification executes complete rival plans.
- On the reference family `sum_eq`, where the heuristic was built, the `watch` arm is not distinguishable from the frozen heuristic (the interval of its per-stream tick change contains 0).

If supported, we do: keep the watcher as an opt-in local tool, report break-even test length, and test longer streams and a second SQLite build.

If not supported, we do: report which family fails and whether the strong calibrated expert alone explains the gain; do not promote.

Gates (the run is broken if one fails; gates are not predictions):

- Every executed answer equals an independent pure-Python answer; ticks repeat exactly over three executions.
- Job keys are unique across the development pool, smoke and trial; the smoke seed shares nothing with the trial.
- The frozen heuristic picks the cheaper plan on at least 90% of `sum_eq` jobs (so it was not weakened).
- The prior reader equals the frozen heuristic on every job; a clean store rebuilt from the receipts reproduces the identical snapshot.
- Every shuffled-label receipt is rejected by the verifier (0 accepted) and no genuine receipt is rejected.

## Method

```
job = (family, n, q, p, r, layout, seed), public description only
families: sum_eq (reference), exists_limit, count_range, cover2_sum, order_limit; q in 3..6 for the new families
cost of a plan = SQLite VM instructions / 10 (progress handler), index build + q repeats; cpu_ns (min of 3) is advisory
per stream: 100 practice jobs (20 per family), 60 test jobs (12 per family), all fresh and unique
learner: y = ln(ticks_scan/ticks_index); x = shared 8 features + family block; w = ridge toward w0 (w0 == frozen heuristic)
practice, batches of 10:
    serve with the active snapshot (frozen when none)
    verify: every gate job (hash of job id mod 8 == 0) and the 3 fit jobs with highest P(sign wrong); run the rival plan
    signed receipts -> observe (replay both plans, exact ticks and answers) -> writer -> stage candidate
    promote iff on gate receipts (never fitted) n >= 6, ticks saved > 0 and improved > regressed
test: every arm decides from public descriptions; executed costs are looked up afterwards, never fed back
arms: frozen, always_scan, always_index, oracle (ceiling), expert_prior (dev-trace constants), expert_cal and table
      (same fit receipts as watch), watch, watch_random (same verification count at random), watch_all (verify every fit job),
      watch_nogate, watch_shuffled (labels on wrong jobs, verifier bypassed), watch_cpu (learns cpu_ns)
inference: per-stream tick reduction 1 - T_arm/T_frozen; bootstrap 10,000 resamples of whole streams, default_rng(0)
```

Hydra configs: [smoke](../../../configs/2026-12-16-sql-watch-smoke.yaml) (seed 20261218, 3 streams, run first, independent and disjoint) and [trial](../../../configs/2026-12-16-sql-watch-trial.yaml) (seed 20261216, 48 streams, run once). `python -m lab.sql_watch.run --config-name 2026-12-16-sql-watch-trial`, then `python -m lab.sql_watch.report <dir>`. CPU, one thread, no network, no GPU, no spend. W&B is waived for this local study.

Pilot disclosure: before this file was committed I executed development jobs (seed 20261215, never reused) to choose the families, the q range of the new families and the expert's rounded constants, and a three-stream dry run of the pipeline under the smoke code path with a superseded seed (20261217, discarded, not used). Those dry-run numbers showed the verification spend exceeding the test saving at 60 test jobs, which is why the second prediction is stated.

Secondary readouts (descriptions, not predictions): CPU reductions, expert and table contrasts, per-family tables, the promotion gate against what candidates did on test jobs.

## Related

[Prior SQLite study](../../experiments/results/2026-12-16-sqlite-conditional-reader/summary.md), [stream design](../../stream_voice/README.md), [watcher README](../../sql_watch/README.md).

### Amendment 2026-12-16 (after the first trial attempt; predictions unchanged)

Two events. (1) A first launch of the trial crashed on stream 5 before writing any result: SQLite `sum()` of no rows is NULL and the independent Python check returned 0 (commit `243ea59` fixed the checker, before any result existed; the smoke run was unaffected because no smoke job matched zero rows). (2) The next run (attempt 1) completed and its results were read, but its last gate failed: the verifier's advisory bound on replayed CPU time (within 8x of the claimed CPU) rejected 2 genuine receipts out of roughly 2,000 genuine receipts per learning arm, through timing noise (stream 3 `watch`, stream 5 `watch_random`). A failed gate is a broken run, so the CPU bound is removed (CPU cannot be replayed exactly and was never a verification claim) and the trial is rerun once (attempt 2) with the same seeds and configs. Attempt 1's headline numbers were seen before the rerun, so the rerun is not blind; ticks are deterministic, so only the dropped receipts and CPU timings can differ. The failed attempt's per-stream results, analysis and tables are kept in `results/2026-12-16-sql-watch/trial-attempt-1-gate-failed/`; the verdict uses the rerun, and states both.
