# Normalize registered trial (seed 20261217, 32 streams per regime, run once)

Hydra config `configs/normalize_trial.yaml` (resolved copy: `resolved_config.yaml`), code provenance in `provenance.json` (clean tree at start, commit recorded). `per_stream.jsonl` holds counts per stream, arm and budget; `diag.jsonl` holds practice-log composition; `summary.md` and `summary.json` come from `python -m lab.normalize.report`. Interpretation lives in the three experiment files `2026-12-17-normalize-*`. Reproduce: `python -m lab.normalize.run --config-name normalize_trial out=<new dir>` (about 3 minutes, one thread).

**Invalid run.** The predeclared null gate failed. Draft verdicts superseded in [the audit archive](../../../spikes/normalize-invalid/NOTES.md). Do not count this trial as evidence.
