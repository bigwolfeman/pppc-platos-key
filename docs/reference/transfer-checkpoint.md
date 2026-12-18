# Current migration · 2026-12-18

Start at [HANDOFF.md](../../HANDOFF.md). Both [the public pilot](../../lab/portable_rehearsal/) and [larger transfer study](../../lab/rehearsal_transfer/) now have tracked input states and CPU reproduction paths. The complete pilot matched in a fresh NumPy-only environment. Older limitations below apply to the earlier snapshot.

# Migration checkpoint · 2026-12-17

## Shortest independent check

```bash
git clone --branch pppc/home-decision-replay --single-branch https://github.com/bigwolfeman/pppc-platos-key.git
cd pppc-platos-key
python3 -m venv .portable
. .portable/bin/activate
python -m pip install numpy
python -m lab.portable_learn.demo
python -m lab.portable_route.demo
```

Python 3.12 on Linux is the tested platform. These commands are local once NumPy and the repository are available. `portable_learn` refits only a gate using 16 archived public practice vectors and local alternative executions. On SQLite 3.45.1 the fixed 32-decision illustration reproduced 20→26 optimal, 12 improved and six regressed. On an incompatible SQLite build run `python -m lab.portable_learn.demo --recorded` for a separate numerical check. `portable_route` replays the full table of archived decisions and a subset of actual activation interventions. Neither extracts new language-model states. Do not confuse the fixed examples with fresh experiments.

Verified on a new **GitHub clone** at `fde58f0`, not the development checkout, without `ignored/` archives. Both demos and template checker passed. With the existing full development Python environment in offline mode the non-GPU suite gave 2,517 passed, 27 skipped and 18 subtests passed. That suite requires the project's full dependencies, not just NumPy; this was not a fresh installation of those dependencies. Optional upstream checkouts and GPU tests are distinct. The original local directories, raw data and archived model states will not be in a new Git clone.

## What to carry forward

- [Decision history](../../RESEARCH_LOG.md) and [full technical reference](continual-learning-handoff.md). The older archived prompt in `HANDOFF.md` is not current. Work on the research branch and protect the frozen model. No live service or deployment is part of this checkpoint.
- [Fresh one-bit trial](../../lab/experiments/results/2026-12-17-one-bit-intercept/summary.md). The operational question is whether one real response improves subsequent choices without retry, privileged intent labels, future observations or a lookup. This study used 616 distinct practice requests, not a request repeated for four rewards. The local policy remains synthetic. Do not reset to full-feedback scores when judging progress.
- [Unconditional vs conditional writes](../../lab/spikes/slow-prior/NOTES.md) and [exception limits](../../lab/spikes/exception-coverage/NOTES.md). The strongest one-bit result depends on prevalence. Separate real improvement on rare cases from predicting the most common action. Verification price, missed alternatives, and interventions that spoil correct work are part of the objective.
- [Retail L2](../../lab/experiments/refuted/2026-12-17-retail-conservative-guard.md). A learned preference cannot rescue jobs the actor cannot represent. Don't optimize a policy against a small action menu without measuring that ceiling.

The next host needs its own cache and authorization. Do not copy credentials, verifier keys, logs containing personal data or a whole `ignored/` tree. For public benchmark regeneration use pinned source releases and their terms. For existing compact artifacts use the instructions next to each study. No guarantee of parity on a different base model, layer, tokenizer or numerical stack.

## 2026-12-18 verification addendum

The clean GitHub checkout at `46c6a1e` passed `python -m pytest tests -m 'not gpu' -q` with the existing full project environment: 2,542 passed, 28 skipped, 18 subtests passed. Separate NumPy-only replay matched all original pilot schedules and conditions. Newer reporting scripts and geometric diagnostics have their own execution checks; the full GPU path and a full 9B capture on Spark remain untested here. The [nine-source brief](pppc-nine-sources.md) supersedes older recommendations about the next study.
