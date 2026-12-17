# Retail signal reader: compact results

Run of [the experiment](../../refuted/2026-12-17-retail-signal-reader.md) on the pinned public ServeLearnBench Retail L1 stream (CPU, scripted agent, no model provider, charges zero). Code pin: `manifest.json` (`git` is the pre-registration commit; every cell checked it and the source digest).

| File | Content |
|---|---|
| `manifest.json` | commit, source digest, upstream pin, seeds, interpreter and package versions |
| `cells.json` | per cell (arm, seed): counts, seconds, raw episode file hash, final reader state hash, test-row hash |
| `rows.jsonl` | one line per held-out test task per cell (6,144 lines): arm, seed, hashed task id, window, official category, reward, supported flag, deviation flag, operation, documented decision, chosen action |
| `result.json` | all reported numbers: per-arm scores, paired contrasts with task-bootstrap intervals, seeds counted as k of n, coverage, per-window Hidden differences, prequential serving signal, verdict rule output |

Rebuild: `ignored/bench/env/bin/python -m lab.retail_signal.run mode=verify root=<this dir>` recomputes `result.json` from `rows.jsonl` (see `PROTOCOL.md` commands; the tree must be at the manifest source digest).

Not committed (ignored): raw per-cell episode files with full traces (about 425 MB under `ignored/retail-signal/run/`) and the public-view archive (`serving_views.jsonl` per cell: public pre-action view, candidates, documented decision, chosen action, predicted probability, then the paid serving reward; `test_views.jsonl`: view and action only). No upstream task text is committed. Task ids are hashed.

Note: `lab/retail_signal/PROTOCOL.md` is part of the frozen source digest, so it was not edited after the run. Its link to the experiment still names the `planned/` path; the filing moved to `refuted/` (can't tell).
