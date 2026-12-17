# Experiment: Retail signal reader

Status: planned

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
