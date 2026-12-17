# Reproduce one-pass public deadline learning

Inputs (read only, never copied, never committed): the Banking77 deadline archive `banking/` with `trial/{practice,audit,gather}.json` and `gpujob/farm_voice/capture/{practice,audit}.pt` (BF16 `[rows,4,4096]`, view 0 and channel 3 used). The host is the frozen Qwen3.5-9B at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`; it is never run here. Upstream attribution as in [lab/bank_dates/PROTOCOL.md](../../bank_dates/PROTOCOL.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m lab.online_date.dev                              # fabricated-data freeze -> lab/online_date/constants.json (already committed)
python -m lab.online_date.run --config-name online_date_smoke   # fabricated rehearsal, all machinery
python -m lab.online_date.run mode=gates                   # hash, calendar and feature gates only
python -m lab.online_date.run mode=main                    # 128 workspaces, ~5 min, ~1.1 GB, one thread
python -m lab.online_date.export ignored/online_date/main lab/spikes/one-pass-public/results
pytest tests/unit/test_online_date_*.py
```

`mode=main` refuses to run with tracked changes or untracked run code. W&B is disabled by the owner's waiver for this spike only; the resolved Hydra config, package versions, host pin, archive hashes and git commit are written to `result.json`.

## Commit order and provenance

1. `db7c164` plan and expectations, before any archive file was opened (listings only).
2. `d880a6c` code and constants frozen on fabricated data; `dc318b4` one-line fix to the gate that compares the archive manifest with the tracked seal (found by the first gates run, before any learner ran).
3. Main run at `dc318b4` (recorded in `results/result.json`).
4. Records, fixtures, unit tests, this file. The unit tests were written and passed locally before the main run started but were committed after it, as the plan states.

The export script and the lint style of `lab/online_date/` were finalized after the measurement; they do not touch learner code. `ruff` reports style notes on the measured code that were left unchanged so that the committed code equals the code that ran.

## Not committed

Per-workspace artifacts (`ignored/online_date/main/serving-state.npz`, 0.56 MB, and the raw run folder) stay under `ignored/`. The committed folder holds only aggregate numbers (about 0.6 MB). Nothing derived from upstream text, captured tensors or item records is in git.
