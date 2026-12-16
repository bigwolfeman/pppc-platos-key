# Matched-world reversal learning: result files

Written by `lab/neural_worlds/run.py` (`execute.sh trial`) then `python -m lab.neural_worlds.report`. Experiment: [writeup](../../successes/2026-12-16-neural-worlds-matched-reversals.md). Raw checkpoints and per-init weights stay in ignored `ignored/neural_worlds/`.

- `summary.md`: tables (arms, paired contrasts, per-constraint breakdown, curve).
- `result.json`: every number, all budgets, both test sets, structural fit, gates.
- `rows.json.gz`: portable per-case rows (class, oracle differences, constraint kind, per-arm both-correct / accuracy / regret averaged over initializations) for the primary budget; enough to recompute every interval with `lab/neural_worlds/stats.py` (replayed in `tests/unit/test_neural_worlds_results.py`).
- `gates.json`: dev qualification and smoke gate records.
- `weights/`: initialization-0 reader of each neural arm (about 3,000 parameters each).
