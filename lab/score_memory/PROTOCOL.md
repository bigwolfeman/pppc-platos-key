# Score-only memory in a deterministic acting scaffold

Separate CPU controlled experiments on simulated Banking. Not the LLM study, introspection, production software or a leaderboard submission. Pin [ServeLearnBench 57aa919](https://github.com/Infini-AI-Lab/ServeLearnBench/tree/57aa919b5ae71d60c38a7ed559262447406f1e8b); do not modify the upstream runner, environment, feedback schedule or evaluator. Use a programmatic actor instead of a model provider so execution and memory effects are measurable separately. Preserve tool protocol. No access to examiner fields, hidden policy, true answer, test outcomes or window identifiers in any learner. Only serving records update memory. Freeze hypotheses before any measured decisions.

```
read visible documents and current case through tools; freeze policy inside each block
use the same structured actor across conditions; settle once then finish
from serving-only action and binary score, compile state to use in subsequent decisions
record held-out scores with no updates; report Hidden and Fully Specified separately
```

## Pre-run design · 2026-12-12

Question: given a competent fixed tool interface and a domain-specific prior from the public documents, how much of the hidden simulated policy can a small external learner recover from binary episode scores alone? This deliberately factors out 9B instruction following. One scripted controller, no language model, equal tool surface and single-attempt grading for all arms. The public workflow and documentation are inputs, not the hidden thresholds, environment generator, episode categories, grader details or answers. Schema audit before implementation: inspected keys and value types of tool replies on a prefix of the **serving** stream and the public documents/tools. No scored decisions used for design. No test exposure for fitting. Cap: one pinned stream per tier and condition, CPU only, no model endpoint or GPU, no rerun for a poor score. No W&B.

Use Banking L1, L2 and L3 separately. Reset external memory at the start of each tier and arm. Each update after at most 12 serving episodes, as in the public runner. Timestamp is visible, but the learner never receives environmental windows or their labels. Read only the serving `record`, timestamp and binary reward in the update; omit composite feedback because assigning its single score to each proposed line or option would manufacture supervision. Apply learned single-request rules when evaluating candidates in composite cases. The deterministic actor issues at most one public tool call per turn, one final decision and one finish. Report tool errors, dispositions and total calls. Keep raw traces outside Git. Use the unmodified evaluator, scores and order. These are **specialized CPU actor controls, not official LLM leaderboard results**. Do not run on real accounts or data.

### Conditions

- `docs`: always apply the documented policy. The documents cannot identify undisclosed restrictions. No feedback used. This reference needs only the held-out calls.
- `nearest`: retrieve up to five most similar singleton observations of the same type on public numerical and categorical fields. Choose a local action minimizing contradiction with the scored history, preferring the documented answer on ties. No test feedback.
- `rules`: retain scored singleton episodes. Refit up to 12 scoped exceptions after each serving block by greedy reduction of contradictions, starting from the documented policy. The rule vocabulary permits categorical predicates, two-way scopes and scalar cuts on observed values, scoped to the public fields and reason vocabulary. Specific ranges and categories must come from visible records, not hidden rules. Keep earlier successful cases as counterexamples. The cap concerns the live rules; report retained history separately.
- `failures`: same induction, but retain only failures. Losing successes may lead to overcorrection; this is an ablation, not an oracle learner.
- `recent`: same induction with exponentially decaying evidence weight, half-life 64 serving positions. Uses no change notification or window index. Measures passive forgetting, not autonomous identification of the moment of a change.

For a candidate action h(x), observed action a and binary reward r, a contradiction occurs if (r=1 and h(x) differs from a) or (r=0 and h(x)=a). A miss only rules out the attempted action. A different action compatible with a miss is not known to be correct. The deployed policy must try its guess before seeing a score. All learners are deterministic, including tie-breaks. No pseudo-labeled test examples. This is simulation of an external policy learner, not evidence of cross-domain induction or persistent neural skill. Source is locked by clean commit before any scored run.

### Evaluation

Report the upstream setting scores (Hidden and Fully Specified, separate, plus exact counts) on all test tasks. Use paired test IDs for fixed and broken counts. L1: 336 serving tasks, 84 hidden tests and 94 fully specified. L2: 500 serving, 387 total tests. L3: 600 serving, 551 total tests. Do not add them to claim independent replications. On each contrast use 10,000 bootstrap draws with seed 0 of **whole test windows within tier**, ratio of paired net changes to item counts for each draw, averaging tiers equally for the L2/L3 combination. If a draw has no eligible cases in a tier, resample that draw. Report every window so the cluster dependence is visible. The stream is fixed and chronological; these intervals describe sensitivity to the mix of windows, not uncertainty over independent trained agents. Only four, five and six windows; do not treat individual tasks as independent histories. Strictly positive lower endpoint supports the main directional prediction for this stream; negative upper contradicts, otherwise inconclusive. No primary verdict based on a secondary. Never infer safety from failure to detect harm.

Gates: official fingerprints, synthetic tool/control tests, policy serialization and round-trip recovery, exactly one accepted decision and finish per task, complete and matched held-out IDs, no updates on test, nonempty denominator, no state or history sharing across arms. Verify full scores after freezing all methods, not while tuning. Stop on failed gates; retain invalid runs separately. No sweeps or automatic retuning. This study is independent of the pending introspection and real-project gates.

### Independence note · 2026-12-13, before any decisions

After the predictions were committed, inspecting the upstream docs **implementation** for the read interface exposed an L1 comment about undisclosed content to the coordinator. It is not an actor input. Treat L1 as an engineering comparison, **not a blind confirmation**. Two independent implementers without that observation own the learning algorithm and comparison policy. Their only benchmark sources are the publicly retrievable policy and workflow texts. No edits to their algorithms based on that comment or test outputs. No inspection of hidden L2/L3 policies. Check every code and numeric default for derivation from public documents or allowed singleton observations. Evaluate the precommitted L2/L3 comparison unchanged. The earlier scripted empty-agent smoke for L1 looked only at counts, not answers. All simulated transactions remain inside the upstream environment.

### Implementation lock and reproduction

The rule learner searches public categorical values or sets, numeric cuts in gaps between observed values and at most two predicates per rule. Category sets can grow; up to twelve active exceptions, not twelve bytes or twelve records. A new exception must remove at least two weighted contradictions; pruning drops redundancy. Discounting also reduces effective support against that fixed penalty. Reason and verb priors used for ties, the cut grid and tie rules are explicit in [learn.py](learn.py). The [nearest control](reference.py) uses categorical and logarithmic numeric distances and the same contradiction definition; it is not the upstream text-RAG method. Relative improvements include differences in the two methods' inductive biases and follow-on feedback. No arm gets live scored examples from another. Bootstrap confidence level 95%, percentile, paired by test id; the primary across L2 and L3 averages tier scores, not item counts. Tier-level score denominators are supplied by the official scorer. Both predictions were locked at `0f65ad7`.

Use the [pinned ServeLearnBench checkout and isolated environment](../introspection/PROTOCOL.md#offline-checks). Add NumPy 2.5.5 and hydra-core 1.3.8 to the isolated Python 3.12 environment. The OpenAI library is an upstream import; an injected local controller handles every turn and no model endpoint is used. Clean working trees required. A fresh interpreter per arm and tier; at most three streams concurrently, one worker each. No scored outputs are shared between actors. The full upstream files, including all tool responses and evaluation details, stay in `ignored/`. The portable report contains hashed row identifiers, binary rewards, category and form descriptors, block-level sizes and fingerprints, not customer data or hidden rules.

```bash
export PYTHONPATH="$PWD:$PWD/ignored/bench/serve:$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ignored/bench/env/bin/python -m servelearnbench verify --scenario banking_l1,banking_l2,banking_l3
ignored/bench/env/bin/python -m lab.score_memory.run mode=check
# Reproduction only, new empty root (do not run to tune on the test set):
# ignored/bench/env/bin/python -m lab.score_memory.run mode=measure root=ignored/score-memory-reproduction
# Offline reconstruction of saved counts requires only NumPy, Hydra and this checkout:
# python -m lab.score_memory.run mode=verify root=/absolute/path/to/report
```
