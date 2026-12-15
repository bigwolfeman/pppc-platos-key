# Fallback-aware strong repair protocol

Locked before any measurement. Experiment: [Correcting a strong planner](../experiments/planned/2026-12-15-correcting-a-strong-planner.md).
Same pinned upstream Farm `569438708d3de1989ba9cbcd0667bf79d2cc5d30`, unmodified `FarmBenchmark.play` scorer, whole plan JSON in operation order.
CPU only, one thread, seed 0, no network, no model, no field prompt. Not an official RSI schedule.

## Fixed choices (do not change after seeing results)

- Strong planner: [farm_challenge/expert.py](../farm_challenge/expert.py), four heads 0..3, unmodified. Submission = best predicted cash of four trajectories (first head on ties).
- Repaired slot: **head 0** only (first slot, fixed a priori; chosen before any outcome, not selected by results). Heads 1,2,3 remain the unmodified expert proposals as fallback.
- Repaired slot rule: `score = expert.adjust(0, x) + 1.5*tanh(residual(x))`, same 17 engine features, 17->32 tanh->1, last layer zero-init, AdamW lr 0.01 wd 0.01, full batch 160 steps, torch seed 0, standardize by practice fork rows (clip ±5).
- Practice: 64 new tasks (32 d3 seeds from 822000, 32 d5 from 823000). For each task run the four expert heads (verified), `F = max profit of heads 1..3`. On head 0's path, forks at first, middle (len//2) and last decisions with >=2 crops (deduplicated by position). Force each crop once, finish with the unmodified expert head 0, verify the profit with the Farm scorer. Value of choosing crop c: `kept_c = max(F, P_c)` (what the submitted schedule can retain).
- Pair loss: crop pairs with unequal `kept` get BCE on (expert score gap + residual gap). Pairs with equal `kept` get no direction: only `0.1 * mean(residual gap^2)`. Plus `0.01 * mean(residual^2)` on all pair rows (unchanged-action regularization).
- Arms (all submit 4 trajectories per task, shared practice simulations, identical budget):
  - `expert4`: the four unmodified expert heads (floor).
  - `repair`: slot 0 = expert + targeted residual trained on `kept` (the method).
  - `crop_only`: same, residual sees only the 7 action features (context zeroed), trained on `kept`.
  - `no_fallback`: same net with raw continuation profit labels `P_c` (ignores fallback).
  - `inverted`: sham, `kept` labels flipped.
  - `weak_swap`: slot 0 replaced by the earlier weak head 0 prior + the frozen earlier learned correction (`farm-proposal-construction/weights/learned.npz`, hash checked); heads 1..3 expert.
- Holdouts: new 64 d3 (seeds 824000+) and 128 d5 (seeds 825000+). Smoke uses disjoint 820000/821000 practice and 826000/827000 test, 2 per block.
- Catalogs: only seeds 820000-829999; first block-wise catalog not in farm_search split, farm_challenge split (smoke and trial), official manifest Farm, or legacy ranges (41000, 51000, 900000, 950000); no outcome filtering ([split.json](split.json)).
- Processes: train, prepare, read, grade separate, receipts hash chained, proposals sealed before grading; read sees public fields only; clean git tree; trial needs passing smoke at the same commit.
- Arm order rotated per task. CPU cap 1 s per four trajectories.
- Statistics: per difficulty, paired percentile 95% intervals over 10,000 whole-task resamples, sorted task IDs, `default_rng(0)`. Reported: official relative score, profit, success vs reference, wins/losses/ties, slot wins, changed-profit fraction, regressions where head 0 was the unique best, practice simulator calls, timings.

## Decision rule

Main: d5 mean (`repair` − `expert4`) relative score, interval >0 supports, <0 not supported, containing 0 can't tell. Other predictions (`repair` vs `crop_only`, vs `weak_swap`) use the same interval rule on d5. Controls `no_fallback` and `inverted` are descriptive; direction expected before running: `inverted` <= `expert4`; `no_fallback` between `inverted` and `repair` (guess, not a prediction). Smoke gates (invalid plan, hash chain, accounting, budget) fail the run, never count as a result.
