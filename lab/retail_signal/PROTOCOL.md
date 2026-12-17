# Retail signal reader on pinned public ServeLearnBench (Retail L1, CPU)

Frozen 2026-12-17 before any measured outcome. Question, predictions and stop rule: [experiment](../experiments/planned/2026-12-17-retail-signal-reader.md). Decision record: [Agent Note](../../.agents/notes/implemented/feature/2026-12-17-retail-signal-reader.md).

This is a controlled CPU study of one setting (Retail L1). It is **not** an official ServeLearnBench score, not an LLM result and not a leaderboard entry. Charges: zero. No API, server, GPU, W&B, network or private data.

## What is pinned

- Upstream: [ServeLearnBench 57aa919](https://github.com/Infini-AI-Lab/ServeLearnBench/tree/57aa919b5ae71d60c38a7ed559262447406f1e8b), the untouched public copy in `ignored/bench/serve`. `Runner`, schedule (serving blocks of 12 against a frozen method state, then the window's held-out tests, windows in order), tools, documents, prompt, scoring and category rule are used as shipped.
- Interpreter: `ignored/bench/env` (Python 3.12.3). Code pin: the git commit and a digest of this folder, the config and `lab/introspection/serve.py`, written to the manifest and checked by every cell.
- Hydra config: `configs/retail_signal.yaml`. W&B waived; offline.

## Declared adaptations (all of them)

1. The language model is replaced by a scripted acting agent. It enters through the public `Runner(model=...)` argument, which exists for this. Same tool protocol, one call per turn, one `finish`.
2. The method passes its learned state to the agent as text appended to the system prompt in `context()`, the documented hook. `context()` ignores the task, phase and window.
3. Only Retail L1 runs. No Avg. H or Avg. F is computed or claimed.
4. Exploration is phase blind (the interface forbids phase-dependent context), so held-out tests use the same optimistic rule as serving. Tests are never learned from.
5. The stream position in the timestamp line is visible to the agent as in the benchmark. Nothing here reads it.

## Information boundary

The agent and the learner use only: the customer message, tool replies, the public documents, the system prompt's date, the actions the agent itself issued, and the serving score line. Never read by any learner or by the agent: `task.z`, `task.actions`, `task.answer`, `rules`, `windows.json`, evaluator fields, categories or window ids, test outcomes. The learner is given only `EpisodeResult.instruction/.reward/.record`. Its training example is rebuilt from the public record (tool replies and the action actually issued), never from what the agent meant to do. `Fully Specified` and `Hidden` labels are read only by the official scorer after the run is frozen.

Design-time exposure, declared: public documents; instruction text of the serving stream (one regex defect, `Noise-Cancelling` read as a cancellation, was found by parse coverage and fixed before any run); read-only tool replies on a serving prefix to check observation schemas (statuses, tiers, categories); the real tool loop on a serving prefix with no reward computed or read; one seeded fixture dry run on a synthetic world with planted rules of my own. No serving score, no test instruction, no test outcome was seen.

## The scripted agent (fixed across arms)

```
find_user_id_by_name_zip -> get_user_details -> get_order_details -> get_product_details (item products)
-> read_docs(policy, section of the operation) -> read_docs(workflow, refusals)
-> case = gates(request, observations, numbers parsed from the policy text just read)
   choice = documented decision | reader choice among candidates
   act: the write tool | refuse: finish(refuse, code)          -> finish
```

- Operation from the message shape: no item id and "cancel" is a cancellation; one item id and return words is a return; two item ids is a swap (a pending order is a modification, otherwise an exchange).
- Documented decision `d0`: first failing check in a fixed order, else act. Cancel: status, threshold. Return: order, status, item membership, destination on account, clearance (`final_sale`), window. Exchange and modify have their own fixed orders (see `gates.py`). Chosen once, not tuned.
- Candidates: `act` plus the refusal codes the public workflow ties to the operation (`gates.CANDS`).
- An unparsed request or failed authentication ends in `finish(refuse, not_found)`, is never trained on and is reported as coverage.

## The reader and arms

Pointwise logistic scorer of (public gate view, candidate) to P(paid reward = 1). State: sparse weights and update counts only; no example is retained. One update per episode from that episode's single scalar reward.

```
score(c) = w.phi(view,c) + 1.5*[c == d0] + 0.8*mean_f 1/sqrt(1+n_f) + 0.25*u(seed,request,c)*[c != d0]
choose   = argmax, ties to d0
update   : p = sigmoid(w.phi + prior);  w_f += 0.4*(r-p) and n_f += 1 for f in phi;  w *= 0.997
```

| Arm | Meaning |
|---|---|
| `docs` | fixed documented decision, no feedback. The no-learning policy. One run. |
| `typed` | cheap public typed control: features keyed on (operation, documented decision, candidate) only. |
| `local` | learner: typed features plus every public gate value and gate-value pair with the candidate. |
| `shuffled` | key ablation: `local` with every gate value redrawn from its public vocabulary by a hash of the request. Same capacity and exploration schedule, no relevant locality. |

Learner arms run seeds 0 to 4 (seed only moves the small jitter). All arms see the same stream and the same test tasks, so tasks are matched units.

## Outputs and archive

- Committed: one compact report (aggregate numbers, per-test-task rewards under hashed ids, coverage, no upstream text), under 3 MB.
- Ignored archive, `ignored/retail-signal/`: raw episode files, and per cell `serving_views.jsonl` (public pre-action view, candidates, documented decision, chosen action, predicted probability, then the paid serving reward) and `test_views.jsonl` (view and action only, no reward). Never committed.

## Analysis

Units are held-out test tasks. Per task, each arm's reward is averaged over its seeds. Paired differences, task bootstrap 95% interval (4000 draws, fixed rng, within category), seeds counted as k of n. Hidden and Fully Specified are separate. Also: conditional coverage (supported share, deviation from the documented decision, reward on deviating tasks against the documented arm on the same tasks, fixed-to-correct and broke-correct counts), per-window Hidden differences, and the prequential serving signal (AUC and log-loss of the reader's probability before each block update).

## Commands

```
export PYTHONPATH=.:ignored/bench/serve OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ignored/bench/env/bin/python -m lab.retail_signal.run mode=check
ignored/bench/env/bin/python -m lab.retail_signal.run mode=measure root=ignored/retail-signal/run
ignored/bench/env/bin/python -m lab.retail_signal.run mode=verify root=ignored/retail-signal/run/report
```
