# Conservative guard on pinned public ServeLearnBench Retail L2 (CPU, scripted actor)

Frozen 2026-12-17 before any measured outcome. Question, predictions and gates: [experiment](../experiments/planned/2026-12-17-retail-conservative-guard.md). Decision record: [Agent Note](../../.agents/notes/implemented/feature/2026-12-17-retail-conservative-guard.md). Prior study this follows: [Retail L1 signal reader](../retail_signal/PROTOCOL.md) (its code is imported unchanged; no old file is edited).

This is a controlled CPU study of one setting (Retail L2) with one fixed schedule and a scripted actor. It is **not** an official ServeLearnBench score, not an LLM result and not a leaderboard entry. Charges: zero. No API, server, GPU, W&B, network or private data.

## What is pinned

- Upstream: [ServeLearnBench 57aa919](https://github.com/Infini-AI-Lab/ServeLearnBench/tree/57aa919b5ae71d60c38a7ed559262447406f1e8b), the untouched public copy in `ignored/bench/serve`. The official `Runner(scenario="retail_l2", ...)` with default windows, block size 12, one worker and the shipped tools, documents, prompt, scoring and category rule. The documented schedule is 7 windows, 810 serving tasks, 765 held-out test tasks (`docs/benchmark.md`).
- Interpreter `ignored/bench/env` (Python 3.12.3). Code pin: the git commit and a digest of `lab/retail_guard/`, `configs/retail_guard.yaml`, the imported `lab/retail_signal/*.py` and `lab/introspection/serve.py`, written to a manifest and checked by every cell.
- Hydra config `configs/retail_guard.yaml`. W&B waived. One CPU thread (`OMP_NUM_THREADS=1`).

## Declared adaptations (all of them)

1. The language model is replaced by the scripted actor of the L1 study, entering through the public `Runner(model=...)` argument. Same tool protocol, one call per turn, one `finish`.
2. The method hands its state to the actor as text appended to the system prompt in `context()` (documented hook). `context()` ignores task, phase and window.
3. **Coverage is partial by design.** The actor supports single-operation requests: cancel, return of one item, exchange or modification of one item for one other item. Everything else in L2 (several items in one request, ordered alternatives, questions with a numeric answer, placing orders) is outside the actor. Those episodes end with `finish(refuse, not_found)` for **every** arm, are never trained on and are reported as unsupported coverage. Reason: handling them needs per-item subset decisions, ordered-alternative logic and numeric answers, a second actor several times larger than the L1 one. Consequence: all numbers are for the supported share of the stream and the all-task score is diluted by a large identical unsupported share. Official-style category rates are still reported.
4. Exchange and modification shapes are accepted only when the request names exactly one item of the order and exactly one item outside it. Otherwise the request is unsupported (the L1 code would have refused it with `not_found` as a documented decision).
5. **One documented decision added for L2.** The L2 public policy says that gift cards cannot fund exchange upcharges and such requests are refused with `service_not_offered`. The L1 gate code lets an exchange through when the gift card balance covers the upcharge. A thin wrapper changes the documented decision to `refuse:service_not_offered` for an exchange paid by gift card with a price increase when no earlier documented check already fails. Nothing else in the documented decision changes. This is the only L2-specific documented rule, taken from the public policy text. It was fixed before any run and is not tuned.
6. Exploration stays phase blind (the interface forbids phase-dependent context). Held-out tests use the same rule as serving. Tests are never learned from.
7. The stream position in the timestamp line is visible to the actor as in the benchmark. Nothing here reads it.

## Information boundary

The actor and the learner use only: the customer message, tool replies, the public documents, the system prompt's date, the actions the actor itself issued, and the serving score line (through `EpisodeResult.instruction/.reward/.record`). Never read by any actor or learner: `task.z`, `task.actions`, `task.answer`, `rules`, window ids, categories, evaluator fields, test outcomes. Test instructions are seen by the actor as the benchmark presents them and by the post-run coverage parse; the author never prints or reads them. `Hidden-Dependent` and `Fully Specified` labels are read only after a cell's run is frozen, only to score.

Design-time exposure, declared: the L2 system prompt, public policy and workflow documents (all sections); counts and sampled text of **serving** instructions (about 16 shown plus regex counts of operation shape and phrase markers, on the stream a method sees); parse coverage of the 810 serving instructions with the L1 parser (169 exchange or modify, 98 return, 45 cancel, 498 unparsed). No test instruction text, no test or serving outcome, no category and no window id was seen before the plan was frozen.

## Arms (the actor is fixed across arms)

The reader is the L1 pointwise logistic scorer with the L1 dials unchanged (eta 0.4, decay 0.003, prior 1.5, jitter 0.25, block 12). Its only new dial is the sign of the evidence term kappa:

```
score(c) = w.phi(view,c) + 1.5*[c == d0] + kappa * mean_f 1/sqrt(1+n_f) + 0.25*u(seed,request,c)*[c != d0]
choose   = argmax over candidates, ties to d0
update   : p = sigmoid(w.phi + prior*[c==d0]); w_f += 0.4*(r-p); n_f += 1 for f in phi; w *= 0.997
optimistic   : kappa = +0.8   (unchanged from L1: rarely tried candidates get a bonus)
conservative : kappa = -0.8   (lower confidence bound: rarely tried candidates are penalised, an override needs evidence)
```

| Arm | Meaning |
|---|---|
| `docs` | fixed documented decision, no feedback; the no-learning policy. One run, deterministic. |
| `local_optimistic` | L1 `local` reader with kappa +0.8: typed plus public gate-value features. The method under repair. |
| `local_conservative` | same features and dials, kappa -0.8. The single tested change. |
| `typed_conservative` | matched cheap typed control: kappa -0.8, features keyed on (operation, documented decision, candidate) only. |

`local_optimistic` is the L1 `local` reader reproduced inside the new package (the old class hard-codes kappa); a unit test checks its scores equal the old class bit for bit. Seeds 0 to 4 move only the small jitter. 16 cells: `docs` once plus 3 arms times 5 seeds. All arms see the same stream and the same test tasks, so tasks are matched units.

Both learner policies change the serving actions, and so the feedback each receives: an arm only learns about the actions it takes. The serving reward differs between arms for that reason and is reported only descriptively.

## Analysis (frozen)

Units: held-out test tasks (765). Per task, each learner arm's reward is averaged over seeds 0 to 4; `docs` is one run. A **change** is a supported episode whose action differs from the documented decision. Relative to `docs` on the same task: a change **helps** (docs reward 0, arm reward 1), is **wrong** (docs 1, arm 0), or is **neutral**. Counts are k of n episodes (tasks times seeds).

- **Primary.** `local_conservative` minus `local_optimistic`, mean paired reward over all 765 test tasks (percentage points). Also reported on the supported subset.
- **Secondary.** (a) Fully Specified wrong-change rate, wrong changes over supported Fully Specified episodes, conservative minus optimistic, paired by task. (b) Hidden score minus `docs` for each learner arm, the share of the optimistic Hidden gain the conservative arm retains (descriptive, no threshold), and conservative minus matched typed control (reported, not predicted).
- Both official category rates (Hidden and Fully Specified, in percent) and the all-task score for every arm; per operation changes; supported share overall and by category; prequential serving reward by arm (descriptive).
- **Uncertainty.** Tasks inside a window share a hidden state, so two intervals are reported: a task bootstrap (4000 draws, fixed rng, within category), which understates uncertainty across streams, and a window-cluster bootstrap (resample the 7 windows with replacement, 4000 draws, ratio of pooled tasks), which is the coarser, stricter interval. Per-window differences are listed (k of 7 windows positive) and seeds as k of 5 (seed s of one arm against seed s of the other; only the jitter is shared). A claim needs both intervals on the same side of zero. All intervals are for this one stream and this one schedule; no result is called general.
- Room guard (not a failure of any arm): the comparison is "no room" if no learner arm changes a supported test action anywhere, or `local_conservative` and `local_optimistic` choose identical actions on every test episode, or there are no supported Hidden or no supported Fully Specified test tasks. A `docs` Hidden score of 0 is expected by construction (Hidden tasks are those where documents mislead) and is not itself a floor problem.

## Outputs and archive

Committed: one compact report (per-test-task rows under hashed ids with window index, category, reward, supported, change and documented and chosen action codes; aggregates; coverage), under 3 MB, no upstream text. Ignored archive `ignored/retail-guard/`: raw episode files and per-cell `serving_views.jsonl`/`test_views.jsonl`; never committed.

## Commands

```
export PYTHONPATH=.:ignored/bench/serve OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ignored/bench/env/bin/python -m lab.retail_guard.run mode=check
ignored/bench/env/bin/python -m lab.retail_guard.run mode=measure root=ignored/retail-guard/run > ignored/retail-guard/measure.log 2>&1
ignored/bench/env/bin/python -m lab.retail_guard.run mode=verify root=ignored/retail-guard/run/report
```
