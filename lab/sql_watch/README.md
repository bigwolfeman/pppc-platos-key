# SQL watch · opt-in local plan watcher

A small standalone system that learns, from **locally executed and replay-verified outcomes**, where a fixed SQLite plan heuristic is wrong. It is not a database tool: it never opens a user database, runs user SQL, installs a daemon or touches the network. It simulates public jobs, runs five fixed query templates on in-memory SQLite, and counts SQLite VM work ticks (plus advisory CPU nanoseconds). Stdlib plus NumPy only. Experiment, predictions and verdict: [successes/2026-12-16-sql-watch-verified-plan-learning.md](../experiments/successes/2026-12-16-sql-watch-verified-plan-learning.md). Design lineage: [stream_voice](../stream_voice/README.md), [older SQLite study](../experiments/results/2026-12-16-sqlite-conditional-reader/summary.md).

## Demo (one command, scratch temp directory, about ten seconds)

```bash
.venv/bin/python -m lab.sql_watch.cli demo --opt-in
```

Single steps (default root is `$TMPDIR/sql-watch-scratch`; roots outside the system temp directory or `ignored/` are refused):

```bash
python -m lab.sql_watch.cli status                                   # read-only
python -m lab.sql_watch.cli generate --opt-in --count 100 --seed 7  # simulated public jobs
python -m lab.sql_watch.cli compare  --opt-in --window 100 --targets 30   # run BOTH plans for gate jobs + 30 most uncertain jobs, sign receipts
python -m lab.sql_watch.cli observe  --opt-in                        # replay-verify receipts, update the weight writer
python -m lab.sql_watch.cli promote  --opt-in --min-gate 3           # stage snapshot, gate on never-fitted receipts
python -m lab.sql_watch.cli serve    --opt-in --count 10 --seed 8    # decide fresh jobs from the weight file alone
python -m lab.sql_watch.cli rollback --opt-in                        # previous snapshot, or the frozen heuristic
```

Every command that executes or writes needs `--opt-in`. There is no argument for a database, script or SQL; any `.db/.sqlite/.sql/.py/.sh` argument is refused.

## What it does

```
job = (family, n, q, p, r, layout, seed)           public description, no cost
families: sum_eq (the older study's), exists_limit, count_range, cover2_sum, order_limit
plan 0 scan / plan 1 CREATE INDEX + INDEXED BY ix; cost = VM instructions/10 with the index build charged
frozen heuristic: index iff 3*q*(1-p) > 9          # also the exact prior of the learner (zero data = frozen)
learner: y = ln(ticks_scan/ticks_index) ~ x(job).w, 48 weights, ridge toward the heuristic, no raw history
verify: gate jobs (hash of job id mod 8) and the k jobs with the highest P(sign wrong) get their rival plan executed
receipt: HMAC-signed {job, both costs, answer digests}; observe replays BOTH plans and needs identical ticks and answers
gate: promote only if on gate receipts (never fitted) n >= min_gate, ticks saved > 0 and improved > regressed
serve: x(job).w from the active weight JSON; receipts, jobs and writer are not opened
```

Files in the store: `state.json`, `key` (random local HMAC key, 0600), `jobs.jsonl`, `receipts.jsonl` and `gate.jsonl` (verifier context, kept apart from weights), `writer.json` (fixed-size sufficient statistics), `readers/<sha256>.json` (the snapshot: 48 weights and 5 sigmas, content-addressed). Deleting the receipts does not change serving; rebuilding from `receipts.jsonl` reproduces the identical snapshot digest (tested). This is a **weight update for one narrow decision**, not personalization of a user: the jobs are simulated and nothing about a person is stored.

## Code map

[`worlds.py`](worlds.py) jobs, templates, execution · [`features.py`](features.py) frozen heuristic, features, human expert · [`learn.py`](learn.py) writer/reader · [`receipt.py`](receipt.py) signing and verification · [`policy.py`](policy.py) verification targets and gate · [`store.py`](store.py) scratch store · [`cli.py`](cli.py) · [`arms.py`](arms.py) comparison arms · [`run.py`](run.py) Hydra paired runner · [`report.py`](report.py) paired statistics. Configs: [`configs/2026-12-16-sql-watch-*.yaml`](../../configs/2026-12-16-sql-watch-trial.yaml). Tests: `tests/unit/test_sql_watch*.py` (no network, no ignored checkout).

```bash
.venv/bin/python -m pytest tests/unit/test_sql_watch.py tests/unit/test_sql_watch_adversarial.py tests/unit/test_sql_watch_smoke.py -q
.venv/bin/python -m lab.sql_watch.run --config-name 2026-12-16-sql-watch-smoke   # writes a new results dir; refuses to overwrite
.venv/bin/python -m lab.sql_watch.report lab/experiments/results/2026-12-16-sql-watch/trial
```

## Limits (current)

Work ticks count SQLite VM instructions, not C-level btree or sorter work; the winner by ticks and by CPU disagree on a large share of jobs (worst on `cover2_sum`), and CPU cannot be replayed exactly so only ticks are verifiable. One SQLite build, in-memory tables up to 3,200 rows, simulated jobs. The HMAC key sits next to the receipts: it detects edits and forged costs (which replay catches anyway), it is not a remote identity. Rival verification runs a whole second plan. The expert baseline was written by the same author who built the families.

## Payback follow-up

The [fresh 38,400-job follow-up](../experiments/results/2026-12-16-watch-payback/summary.md) charges the rival **and** replaying both choices, unlike the original rival-only report. Realized gross improvement does not establish net value. This study uses new seeds; the first study's reported rerun used the same seeds after a verification gate change. Commands for fresh output locations: `python -m lab.sql_watch.run --config-name watch_payback_smoke out=ignored/new-smoke` then `python -m lab.sql_watch.payback ignored/new-smoke`. The benchmark runner is separate from the scratch CLI.
