# Experiment: SQL watch verified plan learning

Status: success

Date proposed: 2026-12-16 UTC
Date run: 2026-12-16 UTC
Algorithm: none, standard method (online ridge on verified outcomes); code and pseudocode in [lab/sql_watch](../../sql_watch/README.md)
Owner: PPPC overnight study · standalone opt-in CPU watcher (agent session)
Artifacts: [results/2026-12-16-sql-watch](../results/2026-12-16-sql-watch/) (`trial/` is the verdict run, `smoke/` the disjoint smoke, `trial-attempt-1-gate-failed/` the discarded attempt; tables in `trial/paired.md`)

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

## Results

48 independent streams, each with 100 fresh practice jobs and 60 fresh held-out test jobs (2,880 test jobs, 12 per family per stream), tick costs executed on in-memory SQLite 3.45.1, single thread. Smoke (3 streams, seed 20261218, disjoint) ran the whole pipeline first. Full tables: [paired.md](../results/2026-12-16-sql-watch/trial/paired.md). Intervals are 95% bootstrap over whole streams.

Gates: all answers matched Python; ticks repeated exactly; keys unique; the frozen heuristic picked the cheaper plan on 1,534 of 1,536 `sum_eq` jobs (so it was not weakened); a clean store rebuilt from receipts gave the identical snapshot in 48 of 48 streams; all 2,043 shuffled-label receipts were rejected by replay and none accepted; 0 genuine receipts were rejected. The attempt before this one failed that last gate (2 genuine receipts lost to an advisory CPU bound) and is kept in `trial-attempt-1-gate-failed/`; its tick results are identical.

Test ticks versus the frozen heuristic (per-stream reduction, mean [interval]; streams better; test jobs improved / regressed out of 2,880):

| Arm | Ticks | Streams better | Jobs better / worse | CPU | Net of verification ticks (mean per stream) |
|---|---:|---:|---:|---:|---:|
| `watch` | +10.7% [+8.8, +12.7] | 39 / 48 | 521 / 93 | +4.5% [+3.4, +5.7] | −121,255 (0 / 48 positive) |
| `watch_random` (same verification count at random) | +13.8% [+11.8, +15.6] | 41 / 48 | 716 / 215 | +3.7% | −124,267 |
| `watch_nogate` | +15.5% [+13.9, +16.9] | 47 / 48 | 770 / 164 | +6.2% | −119,482 |
| `watch_all` (verify every fit job) | +15.8% [+13.9, +17.6] | 43 / 48 | 794 / 147 | +4.9% | −326,555 |
| `expert_cal` (strong human model, same receipts) | +16.9% [+15.8, +17.9] | 48 / 48 | 739 / 159 | +10.7% | +33,048 |
| `expert_prior` (no practice) | +16.2% [+15.2, +17.3] | 48 / 48 | 685 / 150 | +11.7% | +31,844 |
| `table` (cheap cell means, same receipts) | +1.4% [+0.9, +1.8] | 40 / 48 | 126 / 79 | −0.1% | +2,649 |
| `always_index` | +6.8% [+5.6, +7.9] | 46 / 48 | 794 / 1,074 | −11.3% | +13,730 |
| `watch_shuffled` (verifier bypassed) | −2.7% [−4.4, −1.1] | 8 / 48 | 193 / 491 | −1.6% | −138,462 |
| `watch_cpu` (learns CPU) | +2.4% [+1.1, +3.8] | 34 / 48 | 245 / 505 | +9.5% [+8.1, +10.9] | −138,006 |
| `oracle` ceiling | +18.6% [+17.5, +19.6] | 48 / 48 | 918 / 0 | +7.0% | +36,351 |

Paired contrasts against `watch` (fraction of the frozen stream total, positive favours `watch`): `watch_random` −3.0% [−5.1, −1.0] (14 / 30 streams); `expert_cal` −6.1% [−8.1, −4.3] (10 / 38); `watch_nogate` −4.7% [−6.9, −2.7]; `watch_all` −5.1% [−6.9, −3.4]; `table` +9.4% [+7.5, +11.3]; `watch_shuffled` +13.5% [+10.9, +16.1].

Per family (tick reduction of `watch`, streams better / worse): `exists_limit` +34.4% [+25.8, +43.4] (35 / 4); `order_limit` +24.9% [+20.4, +29.3] (39 / 0); `cover2_sum` +7.7% [+5.6, +9.9] (34 / 1); `count_range` +0.5% [−0.1, +1.0] (24 / 4); reference `sum_eq` −0.4% [−0.7, −0.2] (0 better / 22 worse).

Verification spend: `watch` verified 42.6 of 100 practice jobs on average (gate jobs plus 3 targeted per batch) and spent 142,324 rival ticks per stream against a mean test saving of about 20,800 ticks, so the spend is repaid only after roughly seven test-stream lengths (about 400 jobs; a linear extrapolation, not measured). The weight snapshot is 48 numbers plus five sigmas (about 1 KB of JSON).

Promotion gate on candidates at each checkpoint, judged on held-out test jobs against the snapshot being served: `watch` promoted 67 candidates that were better and 2 that were worse; it refused 342 that were better and 49 that were worse (20 ties). With shuffled labels (verifier bypassed) it promoted 13 better and 25 worse candidates.

Ticks and CPU pick the same winner on 1,444 / 1,536 `exists_limit`, 1,148 `order_limit`, 1,015 `count_range`, 860 `sum_eq` and only 336 `cover2_sum` jobs.

## Verdict

**Supported.** On 48 independent streams the `watch` arm executed 10.7% fewer test ticks than the frozen heuristic (interval +8.8% to +12.7%, 39 of 48 streams better; 521 jobs improved, 93 regressed of 2,880).

Of the other predictions, the net-of-verification prediction held (0 of 48 streams repaid their verification spend at this test length), and the reference-family prediction did **not** hold: `watch` was 0.4% worse than frozen on `sum_eq` (interval excludes zero; 22 of 48 streams worse, none better). Predictions are not counted.

Things the main result does not say. A strong human cost model, written by the same author, beat the learner by 6.1% (`expert_cal`) and did so with no practice at all (`expert_prior`); the learner's value is acquiring a correction without a hand-built model, not out-doing one. Uncertainty-targeted verification did **not** beat the same number of random verifications (−3.0%); the gate cost 4.7% by refusing many better candidates; verifying every job helped more but cost 2.5× the ticks. The gate also does not defend against well-signed wrong labels (25 bad promotions in the shuffled control); replay verification did that job (2,043 of 2,043 rejected). Learning ticks gave a smaller CPU gain (+4.5%) than learning CPU (+9.5%), and the two disagree on most `cover2_sum` winners, so "cheaper" here means fewer SQLite VM ticks.

## Updated hypothesis

A tiny prior-centred ridge on replay-verified rival outcomes can correct a fixed heuristic on new query families, mostly where the heuristic was structurally blind (early-exit existence checks, filtered ordered limits), at a verification cost that dominates a 60-job test stream. What is not shown: that uncertainty selection helps (random was better), that the gate is net useful at this data size (no-gate was better), or any advantage over a calibrated expert. Next planned test: the same arms with a longer test stream (about 400 jobs per stream) so the spend can be repaid, and a gate that uses all verified receipts with cross-fitting instead of 12% held out; and a second SQLite build as an independent executor.

## Related

[Prior SQLite study](../../experiments/results/2026-12-16-sqlite-conditional-reader/summary.md), [stream design](../../stream_voice/README.md), [watcher README](../../sql_watch/README.md).

### Amendment 2026-12-16 (after the first trial attempt; predictions unchanged)

Two events. (1) A first launch of the trial crashed on stream 5 before writing any result: SQLite `sum()` of no rows is NULL and the independent Python check returned 0 (commit `243ea59` fixed the checker, before any result existed; the smoke run was unaffected because no smoke job matched zero rows). (2) The next run (attempt 1) completed and its results were read, but its last gate failed: the verifier's advisory bound on replayed CPU time (within 8x of the claimed CPU) rejected 2 genuine receipts out of roughly 2,000 genuine receipts per learning arm, through timing noise (stream 3 `watch`, stream 5 `watch_random`). A failed gate is a broken run, so the CPU bound is removed (CPU cannot be replayed exactly and was never a verification claim) and the trial is rerun once (attempt 2) with the same seeds and configs. Attempt 1's headline numbers were seen before the rerun, so the rerun is not blind; ticks are deterministic, so only the dropped receipts and CPU timings can differ. The failed attempt's per-stream results, analysis and tables are kept in `results/2026-12-16-sql-watch/trial-attempt-1-gate-failed/`; the verdict uses the rerun, and states both.
