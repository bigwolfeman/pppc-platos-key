# Experiment: Retail conservative guard

Status: planned

Date proposed: 2026-12-17
Algorithm: none; method, pseudocode and information boundary are in [`lab/retail_guard/PROTOCOL.md`](../../retail_guard/PROTOCOL.md)
Owner: agent session e650df34 (Retail L2 guard subagent), for the parent session e78a556d

## Question

In the [Retail L1 study](../refuted/2026-12-17-retail-signal-reader.md) the optimistic local reader recovered most Hidden test tasks but wrongly changed the documented action on about 28% of Fully Specified tasks, and the run could not separate the cost of trying from the cost of mislearning. Can a phase-blind, more conservative action rule (one sign flip of the evidence term, so an override needs evidence instead of getting a bonus) keep useful Hidden-task reward while making fewer wrong changes, on a fresh setting, Retail L2 (revisions across seven windows)? Does the answer depend on decision-local features or does a cheap typed control do as well?

This is one schedule of one setting (Retail L2), a scripted actor on CPU, with partial coverage of the L2 request shapes. It is not an official ServeLearnBench score, not an LLM result and not a claim about other settings or schedules.

## Hypothesis

The optimistic bonus pays for rarely tried alternatives in contexts where the documented action is already right, so it makes wrong changes on tasks the documents already get right. Replacing the bonus with the matching penalty (lower confidence bound) leaves the change that failure evidence demands, because a documented action that keeps failing in a context loses its prior, and removes most changes that no failure supports. The expected net effect on all held-out decisions is positive. The tradeoff is slower recovery of Hidden tasks.

## Predictions

Written before any measured outcome. Arms: `docs` (fixed documented decision), `local_optimistic` (L1 reader, kappa +0.8), `local_conservative` (kappa -0.8), `typed_conservative` (matched cheap typed control, kappa -0.8).

Main prediction (only this one answers the Question):

- `local_conservative` scores above `local_optimistic` on all 765 held-out test tasks, matched by task and averaged over seeds, and the lower end of both the task-bootstrap and the window-cluster 95% interval is above zero. I am not confident: if Hidden tasks dominate the supported share, losing Hidden gain could outweigh fewer wrong changes.

Other predictions:

- On supported Fully Specified test episodes, the wrong-change rate (docs right, arm wrong) of `local_conservative` is below that of `local_optimistic`, with the upper end of both intervals below zero.
- `local_conservative` keeps a Hidden gain over `docs`: its Hidden test score minus `docs` has the lower end of both intervals above zero. The share of the optimistic Hidden gain it retains is reported without a threshold.

Reported, not predicted: `local_conservative` against `typed_conservative` (locality), both against `docs` on both categories, change counts, the room guard, per-window differences, per-operation changes.

If supported, we do: put the conservative rule in the activation-reader study and test it on Retail L3 (reversals) and with the unsupported L2 shapes added. If not supported (conservative no better or worse on all-task utility), we do: report where the tradeoff goes (help against wrong counts) and do not retune kappa on this stream; the next step is a counterfactual-free correction that can shrink evidence per context, written as a new pre-registered experiment. If can't tell, we do: report the intervals and the number of windows and name the no-room conditions.

Gates (a failed gate marks the run invalid, not negative; fix and rerun the identical frozen config; a failed gate is reported):

- G1 Upstream is at pin 57aa919 and clean, imported from `ignored/bench/serve`; the manifest commit and code digest match in every cell; the tracked tree is clean at launch.
- G2 Each learner cell finishes 810 serving and 765 held-out test episodes, `docs` 765 test episodes; every episode has exactly one `finish` and no invalid step.
- G3 For every supported episode the action rebuilt from the public record equals the decision the actor made; `docs` follows the documented decision in every supported episode.
- G4 The supported share and the supported test-task set are identical across arms and seeds (it depends only on public text and observations).
- G5 In every supported episode where an arm's action equals the documented decision, its reward equals the `docs` reward on the same task (the environment is deterministic for a fixed action). Every violation is reported with its count.
- G6 Parity unit test: the new `kappa=+0.8` reader gives scores bit-equal to the L1 `Reader` on a synthetic battery.
- G7 Synthetic fixture gate (before the run): on a planted-rule world `local_conservative` leaves the documented action in a window where the plant makes it wrong and `docs` cannot, and a window-by-window run shows `local_optimistic` makes more changes than `local_conservative` in a window where the plant leaves the documentation right. If this fails, the real run is not started and the failure is reported without changing kappa.
- G8 Information-boundary unit test: no actor or learner code reads task, rules, category, window or evaluator fields; the committed report holds no upstream text and is under 3 MB.
- G9 The compact report recomputes bit for bit from its rows (`mode=verify`).
- G10 Fresh clone: `scripts/verify_template.py` and the targeted CPU tests pass; only the optional upstream fixtures skip.

Room guard (makes the comparison "no room", not negative): no learner arm changes any supported test action; or `local_conservative` and `local_optimistic` pick identical actions on every test episode; or there are no supported Hidden or no supported Fully Specified test tasks. A `docs` Hidden score of exactly 0 is expected by construction and is not a guard failure.

## Method

Full text: [`lab/retail_guard/PROTOCOL.md`](../../retail_guard/PROTOCOL.md). Summary:

- Environment: untouched pinned ServeLearnBench 57aa919b5ae71d60c38a7ed559262447406f1e8b, scenario `retail_l2` (7 windows, 810 serving tasks in blocks of 12, 765 held-out test tasks, no update from tests). Official `Runner`, schedule, tools, documents, prompt and scorer. Scripted actor through `Runner(model=...)`; reader state as text in `context()`. Hydra `configs/retail_guard.yaml`; W&B waived; one CPU thread; no network.
- Reader and the one change:

```
score(c) = w.phi(view,c) + 1.5*[c == d0] + kappa * mean_f 1/sqrt(1+n_f) + 0.25*u(seed,request,c)*[c != d0]
update(view,c,r): p = sigmoid(w.phi + 1.5*[c==d0]); for f in phi: w_f += 0.4*(r-p); n_f += 1; then w *= 0.997
local_optimistic: kappa=+0.8 | local_conservative: kappa=-0.8 | typed_conservative: kappa=-0.8, typed features only
```

- Dials frozen: eta 0.4, decay 0.003, prior 1.5, jitter 0.25, block 12; kappa magnitude and sign fixed here and not chosen from any score. 16 cells: `docs` once; three learner arms times seeds 0 to 4.
- Coverage is partial: single-operation requests only; other L2 shapes refuse with `not_found` for all arms and are reported (see PROTOCOL adaptation 3).
- Stop rule: each cell runs once. A crash or failed gate found before outcomes are read is fixed and rerun with the identical config; a changed config after the first measurement means a new experiment file. A gate failure found after reading outcomes keeps the run, marks it invalid and does not give a verdict. No dial, candidate set, parse rule or analysis choice changes after the run starts.
- Statistics: paired by task, seeds averaged per task; task bootstrap and window-cluster bootstrap (4000 draws, fixed rng) as in the protocol; k of n for windows, seeds and episodes. Verdict words for each prediction: **supported** = both lower (upper for the wrong-change rate) bounds on the predicted side; **not supported** = the task-bootstrap interval lies entirely on the opposite side of zero; **can't tell** = anything else.
- Schedule honesty: seven windows form one stream; seeds only move jitter. Results are for this schedule.
- Cost: CPU only, no API or compute charge. Expected wall time roughly 1.5 to 2.5 hours for 16 sequential cells (about 1,575 episodes each, 8 to 10 tool calls per supported episode), measured by the rehearsal before launch.
- Archive (ignored, never committed): per cell the public pre-action view, candidates, documented decision, chosen action, predicted probability and paid serving reward; test views carry no reward.
- Commands:

```
export PYTHONPATH=.:ignored/bench/serve OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ignored/bench/env/bin/python -m lab.retail_guard.run mode=check
ignored/bench/env/bin/python -m lab.retail_guard.run mode=measure root=ignored/retail-guard/run > ignored/retail-guard/measure.log 2>&1
```

### Amendments (dated 2026-12-17, written after the plan commit 8af80f8 and before any real measurement; no Prediction changes)

- Gate G7, second clause, as written was a property of the arms rather than a check of the code. The synthetic fixture (planted rules of my own, no benchmark data) showed zero changes for both learners in the window where the plant leaves the documents right (window 0), so "optimistic makes more changes than conservative" cannot be required. G7 as run: (a) the conservative arm leaves the documented action and improves on `docs` over the planted windows, and (b) in the fixture window where the documents are right the conservative arm makes no more changes than the optimistic arm. The first fixture run (seed 0, 5 windows of 120 serving and 64 test tasks) gave conservative window scores 0.95 / 0.92 / 0.91 against optimistic 0.98 / 1.00 / 1.00 and `docs` 0.86 / 0.95 / 0.92 in the planted windows 1 to 3. That is a fixture-only observation that the conservative arm recovers more slowly; it did not set any dial.
- Pre-run rehearsal on the real stream (no outcomes read, counts only): L1 parser coverage of the 810 serving instructions is 312 single-operation requests (169 exchange or modify, 98 return, 45 cancel) and 498 outside the actor; 48-task serving prefix for all four arms, 868 tool steps, 0 invalid steps, 0 tool-error observations, every untrained arm followed the documented decision; a one-window serving rehearsal of the conservative arm trained on 47 of 99 serving episodes in 35 s (about 0.35 s per episode, snapshot 132 KB after window 0). The cell wall time estimate is therefore about 10 to 20 minutes, 3 to 5 hours for 16 sequential cells (the snapshot grows with the stream). Charges stay zero.
- Code refactor before launch: the per-episode reading of a frozen cell is the function `process` in `lab/retail_guard/run.py`, covered by a unit test on a fixture trace.

## Related

- Prior L1 study: [`2026-12-17-retail-signal-reader.md`](../refuted/2026-12-17-retail-signal-reader.md); protocol [`lab/retail_signal/PROTOCOL.md`](../../retail_signal/PROTOCOL.md).
- Agent Note: [`2026-12-17-retail-conservative-guard.md`](../../../.agents/notes/implemented/feature/2026-12-17-retail-conservative-guard.md).
