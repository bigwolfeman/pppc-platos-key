# normalize

**Historical run invalidated:** [gate 5 withdrawal](../spikes/normalize-invalid/NOTES.md). Original verdicts do not count. Use the records only for diagnostics. Filtered trial data are not an independent experiment. For the new isolated design use [normalize_check](../normalize_check/PROTOCOL.md).

Synthetic record-normalization study (dates and weeks, amounts, counts versus complements). Protocol and amendments: [PROTOCOL.md](PROTOCOL.md). Decision record: `.agents/notes/implemented/feature/2026-12-17-normalize-record-study.md`.

`world.py` records, hidden conventions, parser, actions, experts, receipts · `learn.py` receipt logs, gate, detector, residual, value model, tables · `arms.py` one stream, all arms and budgets · `stats.py`, `report.py` paired stream-level statistics · `run.py` Hydra runner with provenance · `bank.py` public prompt bank (`bank/`, key in `bank_key/`) · `posthoc_majority.py` unregistered check.

```bash
.venv/bin/python -m pytest tests/unit/test_normalize_world.py tests/unit/test_normalize_learn.py -q
.venv/bin/python -m lab.normalize.run --config-name normalize_smoke out=ignored/normalize-smoke   # seconds, one thread
.venv/bin/python -m lab.normalize.run --config-name normalize_trial out=ignored/normalize-trial   # about 3 minutes
```

Runs refuse to overwrite an output directory and write `resolved_config.yaml` and `provenance.json`. No network, no model weights, NumPy only.
