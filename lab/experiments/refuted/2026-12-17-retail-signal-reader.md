# Experiment: Retail signal reader

Status: refuted

Date proposed: 2026-12-17
Algorithm: none; method and pseudocode are in [`lab/retail_signal/PROTOCOL.md`](../../retail_signal/PROTOCOL.md)
Owner: agent session 529cdd78 (Retail signal subagent), for the parent session e78a556d

## Question

A scripted agent follows the store's public documents and is useful but cannot know when actual practice differs. Can a small detachable reader, trained online from only the paid serving score of the one action each case took, improve that fixed agent on held-out Retail L1 tasks? If it does, does the gain come from decision-local structure (which public gate values go with which action) and not only from extra capacity or exploration?

This is one setting of ServeLearnBench (Retail L1) on CPU with a scripted agent in place of a language model. It is not an official score, not an LLM result and not a claim about the other eight settings.

## Hypothesis

Public gate values from tool replies (destination type, category, clearance, days since delivery, tier, order total against the limit, price difference, payment type) are enough for a linear pointwise reader to learn, from binary scores alone, which documented decision to override. The override transfers to new held-out instances in the same hidden state.

## Predictions

Written before any measured outcome. Arms: `docs` (fixed documented decision, no learning), `typed` (cheap public typed control, no gate values), `local` (the reader), `shuffled` (key ablation: same reader, gate values redrawn at random from their public vocabulary).

Main prediction (only this one answers the Question):

- On the Hidden held-out test tasks, `local` scores above `docs`, above `typed` and above `shuffled`, matched by task and averaged over seeds, and the lower end of each paired 95% task-bootstrap interval is above zero.

Other predictions:

- On Fully Specified test tasks, `local` is not below `docs`: the paired interval of the difference includes zero or lies above it.
- On serving cases, before each update, the reader's probability separates paid reward 1 from 0 better for `local` than for `typed` and for `shuffled` (higher AUC, pooled over seeds). This is the steering signal for a later activation reader.

If supported, we do: write the archive of public pre-action views, actions and serving rewards into the activation study as training data for a language-model reader, and test the same gates on Retail L2 and L3.

If not supported, we do: report the coverage numbers that show whether there was room to learn (deviation rate, fixed-to-correct and broke-correct counts) and decide from them; we do not retune on this stream.

Gates (a failed gate makes the run invalid, not negative; fix and rerun the identical frozen config):

- Upstream is at the pinned commit and clean; every cell finishes 720 serving (learners) and 384 test episodes; the manifest commit and source digest match in every cell.
- No invalid step in any episode (one tool call per turn, exactly one `finish`).
- For every episode, the action rebuilt from the public record equals the action the agent issued; `docs` follows the documented decision in all supported episodes.
- Fixture gate (unit test, before the run): on a synthetic world with planted rules the reader recovers a planted rule where `docs`, `typed` and `shuffled` do not.
- Headroom guard: if `docs` Hidden test score is exactly 0 or exactly 100, or no learner arm deviates from `docs` on any test task, the result is inconclusive (floor or ceiling), not negative.
- Report all of: supported share (tasks the agent could parse and act on), deviation share, tool-error observations.

## Method

Full text of design, information boundary and adaptations: [`lab/retail_signal/PROTOCOL.md`](../../retail_signal/PROTOCOL.md). Summary:

- Environment: untouched pinned ServeLearnBench 57aa919b5ae71d60c38a7ed559262447406f1e8b, scenario `retail_l1` (6 windows, 720 serving tasks in blocks of 12, 384 held-out test tasks, no update from tests). Official `Runner`, schedule, tools, documents, prompt and scorer. The scripted agent enters through `Runner(model=...)`; the reader's state reaches it as text in `context()`. Hydra `configs/retail_signal.yaml`; W&B waived; offline; CPU only; one worker; threads fixed to 1.
- Reader pseudocode:

```
score(c) = w.phi(view,c) + 1.5*[c == documented] + 0.8*mean_f 1/sqrt(1+n_f) + 0.25*u(seed,request,c)*[c != documented]
choose   = argmax over candidates, ties to documented
update(view, c, r):  p = sigmoid(w.phi + prior*[c==documented]); for f in phi: w_f += 0.4*(r-p); n_f += 1; then w *= 0.997
```

- Exact dials (frozen): eta 0.4, decay 0.003, prior 1.5, kappa 0.8, jitter 0.25, block 12, seeds 0 to 4 for `typed`, `local`, `shuffled`; `docs` runs once (deterministic). 16 cells. These values were set on one dry run of a synthetic fixture world and are not changed after exposure.
- Documented decision order per operation is fixed in `gates.py`; it is not tuned.
- Stop rule: each cell runs once. A crash or failed gate before reading outcomes is fixed and rerun with the identical config. No dial, gate, candidate set or parse rule changes after the run starts. The verdict is filed from the one main prediction.
- Statistics: units are matched test tasks; per task, each arm is averaged over its seeds. Task bootstrap, 4000 draws, fixed rng, within category. Seeds counted as k of n. Hidden and Fully Specified reported separately; window-level Hidden differences reported; all numbers are for this single stream, so the bootstrap does not cover a new stream and windows are not independent.
- Archive (ignored, never committed): per cell the public pre-action view, candidates, documented decision, chosen action, predicted probability and paid serving reward; test views carry no reward.
- Commands:

```
export PYTHONPATH=.:ignored/bench/serve OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ignored/bench/env/bin/python -m lab.retail_signal.run mode=check
ignored/bench/env/bin/python -m lab.retail_signal.run mode=measure root=ignored/retail-signal/run
```

## Related

- Earlier controlled score-only study on Banking: [`lab/score_memory/PROTOCOL.md`](../../score_memory/PROTOCOL.md).
- Agent Note: [`2026-12-17-retail-signal-reader.md`](../../../.agents/notes/implemented/feature/2026-12-17-retail-signal-reader.md).

### Amendments (written after the run, no change to Predictions or dials)

- 2026-12-17: the fixture dry run mentioned above ran at two sizes on seed 0 (5 windows of 60 serving tasks, then 5 windows of 120 serving and 64 test tasks), not once. No dial changed between them or after. The 120-task run is what the unit test repeats.
- 2026-12-17: the headroom guard said a `docs` Hidden score of exactly 0 makes the run inconclusive. That is how the run turned out (see Results). Hidden tasks are the ones where the documented action is wrong, so a floor for `docs` is expected by construction; I wrote the guard too broadly. I apply it as written. It does not change the verdict word, which is already "can't tell" from the main prediction.

## Results

Command: `ignored/bench/env/bin/python -m lab.retail_signal.run mode=measure root=ignored/retail-signal/run` at commit 95a235a (clean tracked tree; ServeLearnBench 57aa919 clean; Python 3.12.3; one CPU; about 55 minutes). Compact numbers: [results folder](../results/2026-12-17-retail-signal-reader/README.md) (`result.json`, `rows.jsonl`, `cells.json`). Charges zero.

Gates: all 16 cells finished (720 serving, 384 held-out test for learners; 384 test for `docs`). In 16,944 episodes: 0 invalid steps, 0 bad finishes, 105,248 tool calls, 23 tool-error observations (all the reader choosing `act` on an exchange whose gift card could not cover the difference; the agent then refused). `docs` followed the documented decision in all supported episodes. Supported share: 378 of 384 test tasks (the other 6 were outside the supported request shapes and were refused with `not_found` in every arm; all 6 scored 0). Unit and fixture gates passed before the run. One guard fired: `docs` Hidden is 0 of 240 (see the amendment).

Held-out test, 384 tasks (240 Hidden, 144 Fully Specified), reward as mean over 5 seeds for learners:

| Arm | Hidden | Fully Specified | Hidden by seed 0 to 4 |
|---|---|---|---|
| `docs` (one run) | 0 of 240 (0.0%) | 143 of 144 (99.3%) | n/a |
| `typed` | 68.2% | 72.4% | 62.9, 71.2, 67.1, 68.3, 71.2 |
| `local` (the reader) | 73.0% | 71.0% | 76.7, 74.6, 77.1, 77.1, 59.6 |
| `shuffled` | 60.9% | 62.1% | 63.3, 60.0, 56.2, 57.1, 67.9 |

Paired differences, matched by task, task-bootstrap 95% interval (percentage points):

| Contrast | Hidden | Fully Specified |
|---|---|---|
| `local` minus `docs` | +73.0 [68.3, 77.7]; 5 of 5 seeds above | -28.3 [-35.8, -21.4]; 0 of 5 seeds above |
| `local` minus `typed` | +4.8 [-0.8, 10.7]; 4 of 5 seeds above (same seed) | -1.4 [-4.0, +1.1] |
| `local` minus `shuffled` | +12.1 [6.8, 17.8]; 4 of 5 seeds above (same seed) | +8.9 [4.6, 13.8] |

Overall (all 384 tasks) `local` minus `docs` is +35.0 [28.7, 41.2]. Seed 4 of `local` is low on Hidden (59.6%); by window, `local` minus `typed` on Hidden is about -0.05, -0.45, +0.11, +0.03, +0.07 and +0.38 for windows 0 to 5 (20, 40, 40, 40, 40, 60 tasks).

Conditional coverage (all test episodes of all seeds; deviation means the action differs from the documented decision):

| Arm | Deviates on Hidden tasks | Deviates on Fully Specified | Reward on deviating Hidden | Reward on deviating Fully Specified |
|---|---|---|---|---|
| `typed` | 94.7% | 27.1% | 73.5% | 0.0% |
| `local` | 98.0% | 28.5% | 76.0% | 0.0% |
| `shuffled` | 92.0% | 37.5% | 67.6% | 0.0% |

Across the 1,356 deviating `local` episodes (1,920 per arm in total, 5 seeds by 384): 876 went from wrong to right and 204 from right to wrong, against `docs` on the same tasks. The reader deviated mostly from `act` to `refuse:service_not_offered` (327), `refuse:invalid_status` (192) and `refuse:destination_not_allowed` (176), and from `refuse:final_sale` (190) and `refuse:window_expired` (100) to `act`, on Hidden tasks.

Prequential serving signal (reader probability for the action taken, before each block's update; 720 cases per seed; mean over 5 seeds):

| Arm | AUC | log-loss | log-loss of a constant at the base rate |
|---|---|---|---|
| `typed` | 0.867 | 0.404 | 0.582 |
| `local` | 0.851 | 0.615 | 0.595 |
| `shuffled` | 0.851 | 0.576 | 0.670 |

## Verdict

**Can't tell** on the main prediction: `local` is above `docs` (+73.0 points on Hidden, interval above zero) and above `shuffled` (+12.1, interval above zero), but not clearly above `typed` (+4.8, interval [-0.8, 10.7] includes zero; 4 of 5 seeds above). The pre-registered rule needs all three intervals above zero. The headroom guard also fired as written (`docs` Hidden is 0 of 240), so the run is inconclusive on that count too. It is not a refutation of the idea and not a success.

The two other predictions were not met. On Fully Specified, `local` is 28.3 points below `docs`, outside the interval of zero. On the prequential serving signal `local` is not above `typed` or `shuffled` in AUC (0.851, 0.867, 0.851), and its log-loss is worse than a constant at the base rate; `typed` is the best calibrated.

What the numbers support, without reaching the main prediction:

- A reader trained only on the paid serving score of its own tool actions recovers most Hidden tasks (about 175 of 240 for `local`, from 0 of 240) in this one stream. The same learners give up about 28 points of Fully Specified. Because `docs` is wrong on every Hidden test task and right on almost every Fully Specified one, any policy that leaves the documented action looks good on Hidden; the cost shows on Fully Specified.
- Random gate values hurt (`shuffled` is below `local` by 12 Hidden and 9 Fully Specified points), so the public gate values carry some information. Gate values do not clearly beat the typed control that uses only the operation and the documented decision. Guess, not tested: the hidden states in this stream are mostly separable by (operation, documented decision, action).
- Every learner deviates on about 27 to 37% of Fully Specified tasks, and every such deviation was wrong (0.0% reward). That cost comes from phase-blind optimism and from sharing features between contexts. This run cannot split exploration cost from mislearning.

Limits: one stream, one scripted agent, one setting (Retail L1), not an official score. Tasks within a window are not independent, so the task bootstrap understates uncertainty across streams. Seeds only move a small jitter. The 6 unsupported test tasks count against every arm equally.

## Updated hypothesis

Gate-local structure may help only when the hidden change splits requests that share the same (operation, documented decision). This stream gives little room for that, and the reader's cost on Fully Specified tasks (phase-blind optimism, shared features) hides any small gain. Next planned experiment (not run): a dial change with its own pre-registration, which tests a reader that abstains unless evidence supports an override (no optimism bonus at held-out tests; the interface forbids phase-aware contexts, so this means a bonus that falls to zero below a evidence count), scored on Retail L1 first and then L2 with its revisions. Not run here; no tuning on this stream.
