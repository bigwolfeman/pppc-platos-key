# Experiment: Retail conservative guard

Status: refuted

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

## Results

Command (clean tracked tree at commit 3a4e092, upstream 57aa919 clean, Python 3.12.3, one CPU thread, no network): `ignored/bench/env/bin/python -m lab.retail_guard.run mode=measure root=ignored/retail-guard/run`. 16 cells, 24,390 episodes, 79,215 tool steps, 0 invalid steps, 0 tool-error observations, 8,018 s of CPU in total (about 8.5 minutes per learner cell, 4.3 minutes for `docs`). Charges zero. Compact numbers: [results folder](../results/2026-12-17-retail-conservative-guard/README.md) (`result.json`, `rows.json`, `cells.json`, `manifest.json`; recomputed bit for bit by `mode=verify`).

Gates: G1 to G5 passed (every cell finished 810 serving and 765 test episodes; the supported task set is identical in all arms; in 1,006 of 1,006 supported unchanged episodes the reward equals the `docs` reward, 0 violations; the rebuilt action matched the actor's decision in every supported episode). G6 (bit-equal to the L1 reader), G8 (information boundary), the amended G7 and G9 (verify) passed. The original second clause of G7 could not hold on the fixture and was amended before the real run (see Amendments). No gate failed in the real run.

Coverage. The actor supports single-operation requests: 262 of 765 test tasks (34.2%; 183 Hidden, 79 Fully Specified) and 312 of 810 serving tasks. The other 503 test tasks end in `refuse not_found` for every arm and score 0 in every arm. The all-task numbers are therefore small and mostly decided by 262 tasks. Hidden tasks are 70% of the supported ones.

Official-style rates on all 765 test tasks (percent, then k of n; learners are 5 seeds times 765 tasks, so n is episodes, not independent tasks):

| Arm | Hidden | Fully Specified | All |
|---|---|---|---|
| `docs` | 0.0 (0 / 526) | 33.1 (79 / 239) | 10.3 (79 / 765) |
| `local_optimistic` | 11.6 (305 / 2630) | 15.3 (183 / 1195) | 12.8 (488 / 3825) |
| `local_conservative` | 12.0 (316 / 2630) | 15.9 (190 / 1195) | 13.2 (506 / 3825) |
| `typed_conservative` | 15.2 (400 / 2630) | 23.3 (279 / 1195) | 17.8 (679 / 3825) |

Primary (conservative minus optimistic, all 765 tasks, paired by task): +0.47 points, task-bootstrap 95% interval [-0.08, +1.07], window-cluster interval [-0.19, +1.14], 4 of 7 windows positive and 2 negative, 4 of 5 seeds positive. On the 262 supported tasks +1.37 [-0.31, +3.13]. Per window (points, tasks): 0.0 (81), -1.0 (104), +0.5 (115), +1.1 (128), 0.0 (130), +0.4 (111), +2.3 (96).

Changes against `docs` on supported episodes (1,310 per learner arm; a change is an action different from the documented decision):

| Arm | Changed | Helps (docs 0, arm 1) | Wrong (docs 1, arm 0) | Neutral | Fully Specified changed (all wrong) |
|---|---|---|---|---|---|
| `local_optimistic` | 1,101 | 305 | 212 | 584 | 212 / 395 (53.7%) |
| `local_conservative` | 1,078 | 316 | 205 | 557 | 205 / 395 (51.9%) |
| `typed_conservative` | 745 | 400 | 116 | 229 | 116 / 395 (29.4%) |

(Help and wrong rows add to Hidden and Fully Specified separately: every change on a Hidden task has `docs` reward 0, every change on a Fully Specified task has `docs` reward 1 and arm reward 0.) The sign flip removed 23 of 1,101 changes. In every supported exchange (505 of 505) and modification (340 of 340) episode the conservative and optimistic arms both left the documented action.

Secondary. (a) Fully Specified wrong-change rate, conservative minus optimistic, 79 supported tasks: -1.77 points; task interval [-4.30, -0.00], window interval [-4.11, -0.22], 0 of 7 windows positive and 3 negative (4 windows exactly 0). (b) Hidden minus `docs`: `local_conservative` +12.0 [+9.9, +14.3] tasks, [+8.0, +18.0] windows, 7 of 7 windows positive; `local_optimistic` +11.6 [+9.5, +13.8], 7 of 7. The conservative arm kept 104% of the optimistic Hidden gain (12.0 against 11.6, inside noise). Fully Specified minus `docs`: conservative -17.2 [-22.1, -12.6], optimistic -17.7 [-22.7, -13.1], 0 of 7 windows positive for both.

Reported, not predicted. `local_conservative` minus `typed_conservative`: all -4.5 [-6.3, -2.8], windows [-7.3, -2.3]; Hidden -3.2 [-5.5, -1.0]; Fully Specified -7.5 [-10.5, -4.7]; 1 of 7 windows positive, 0 of 5 seeds positive. `typed_conservative` minus `docs`: Hidden +15.2 [+12.5, +18.0], Fully Specified -9.7 [-13.1, -6.4]. Serving (descriptive; feedback differs by arm, so not comparable): reward on supported serving episodes 549, 564 and 779 of 1,560 (5 seeds times 312) for optimistic, conservative and typed conservative; changed serving actions 1,138, 1,135 and 689. Room guard: not triggered (changes exist; the two local arms differ on some episodes; 183 supported Hidden and 79 supported Fully Specified test tasks).

## Verdict

**Can't tell** on the main prediction: `local_conservative` minus `local_optimistic` is +0.47 points on all 765 tasks with both 95% intervals including zero (task [-0.08, +1.07], windows [-0.19, +1.14]); 4 of 5 seeds are positive. The rule needed both lower bounds above zero. The effect, if any, is below one point and the stream has one schedule, seven windows and 262 supported tasks.

What the numbers do support, without being the main prediction:

- Both learners gain a lot of Hidden reward against `docs` and both lose about 17 points on Fully Specified. The conservative rule did almost nothing to that tradeoff (1,078 against 1,101 changes). In this stream the documented action fails in 183 of 183 supported Hidden tasks, so evidence against it arrives fast and shared typed features carry it to Fully Specified tasks of the same operation. A sign flip on a rarely-tried-candidate term cannot undo that. This is my reading; I did not test the mechanism.
- Second prediction as the frozen code prints it: "supported". I do not rely on it. The task-bootstrap upper bound is -7e-17, which is zero up to floating-point rounding (the 97.5th percentile of bootstrap differences is exactly 0), the effect is 7 fewer wrong changes of 395 (205 against 212), and the window interval is [-4.11, -0.22] on three negative windows out of seven. I record this as borderline and not as clear support. This is a flaw in the frozen rule (no tolerance at an edge of exactly zero), not a change of it.
- Third prediction: supported (Hidden gain over `docs` +12.0 with both intervals above zero, 7 of 7 windows). `docs` Hidden is 0 by construction, so this says "learns something", not "learns the right thing".
- The cheaper typed control with the same conservative rule beats the local reader on every category (all +4.5 points, Fully Specified 29.4% against 51.9% changed). This arm comparison was reported, not predicted, and there is no `typed_optimistic` arm, so it does not say whether conservatism or fewer features did the work. Guess, untested: more features per update make a larger shared logit shift.

Limits: one schedule of Retail L2 with seven windows; 262 of 765 test tasks supported and 503 identical zeros; seeds move only a small jitter; tasks within a window are not independent so the task interval understates uncertainty across streams; arm feedback differs by policy; scripted actor, not an LLM; not an official score.

## Updated hypothesis

The optimistic bonus is not the main cause of wrong changes here. Failure evidence on the documented action is shared across contexts that the reader cannot tell apart, and a rule that only penalises rarely tried candidates leaves that sharing intact. Next planned experiments, each its own pre-registration and no retuning on this stream: (1) add `typed_optimistic` to split features from the evidence sign; (2) a per-context evidence rule that requires the failure in the same gate context, not in shared typed features, before the documented action may be overridden; (3) add the multi-item and ordered-alternative request shapes to the actor to raise coverage above 34%, since 503 of 765 tasks are an identical zero for every arm.

## Related

- Prior L1 study: [`2026-12-17-retail-signal-reader.md`](../refuted/2026-12-17-retail-signal-reader.md); protocol [`lab/retail_signal/PROTOCOL.md`](../../retail_signal/PROTOCOL.md).
- Agent Note: [`2026-12-17-retail-conservative-guard.md`](../../../.agents/notes/implemented/feature/2026-12-17-retail-conservative-guard.md).
