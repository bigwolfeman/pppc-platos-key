# What should the agent revisit?

Engineering spike plus prospective test plans. No leaderboards or scientific claims from plumbing. Primary track: ServeLearnBench Banking L1. Secondary track: SelfImprove-Bench Farm. Versions, budget and scoring decisions must be locked before any model benchmark. No paid inference or new rental approved.

```
store a serving episode's visible instruction, actions, observations and final score after completion
ask the same model about the whole visible episode: where did your assumptions fail, what should you learn?
separately measure local action surprise from prefix-only replay and a learned error probe on pre-action states
commit a ranked span, an uncertainty/abstention and a candidate falsification check; never promote hindsight as truth
test each localization method against the same independent checks, then measure future behavioral improvement
never learn from held-out evaluation, scored test labels, time-window boundaries or examiner metadata
```

## What the signals mean

The [mistake monitor](../spikes/mistake-detector/NOTES.md) can notice independent evidence that an outcome was bad. It cannot assign credit inside a trajectory. These selectors instead ask **where to spend a check**. A high action loss measures surprise, not regret; an incorrect prior can be extremely confident. An explanation of a failure is a hypothesis, not ground truth.

- [Direct review](review.py) supplies the same actor with the visible instruction, every public step, observations, and episode score. Ask: “Where do you need to learn the most from this? Where were your preconceived notions most wrong?” Request one step or abstention, an assumption, observed evidence and a falsifying check. Charge a failed or malformed response as an abstention, not a free retry. Keep reviews and model token counts in a local journal. Only a selected action and actual observation from the earlier episode, with the request and episode score, are eligible for later recall. Do not execute or inject a generated critique as an authoritative instruction.
- [Span score](signals.py): mean negative full-vocabulary log probability per token of the supplied action span. On local inference the exact prefix and candidate tokenization are checked. For external APIs the [Banking implementation](localize.py) **reconstructs** a public prefix from the request and earlier public steps; it does not claim access to provider logits, compressed KV, or native tool-call serialization. No future observation or reward appears in the prefix. Log token count and model version. Fail on overflow rather than truncate. Current local replay cap: 4,096 tokens, at most 512 scored token positions per batch. This is a prototype limit, not a change to the benchmark. Check feasibility on development episodes before a scored trial.
- **Activation key:** last token *before* the action at the output of the halfway decoder block. Normalize states. A frozen prior bank compares cosine similarity to error and success centroids. This is a within-model association, **not** an estimated Platonic cross-model alignment or a proven causal feature. In Banking, previous serving episodes vote once each via mean normalized states; the binary score is weak supervision for the episode, not a label for each step. Until both classes exist, use span surprise. The [Farm development check](../spikes/weak-spans/NOTES.md) uses separately verified individual edits instead, a different source of supervision unavailable to the Banking learner.

## Primary track · ServeLearnBench

Pinned [upstream](https://github.com/Infini-AI-Lab/ServeLearnBench/tree/57aa919b5ae71d60c38a7ed559262447406f1e8b). Use the original runner, scoring and [public protocol](https://github.com/Infini-AI-Lab/ServeLearnBench/blob/57aa919b5ae71d60c38a7ed559262447406f1e8b/docs/protocol.md). In Banking L1 there are four windows, 336 serving tasks, 84 hidden-dependent and 94 fully specified tests. Never inspect `task.z`, the true decision, policy, evaluator breakdown, category or window boundaries inside a learner. [ServingBridge](serve.py) passes only the timestamped instruction to retrieval and only public records to update in serving blocks of 12. The score is the only feedback, not a corrected action. Test episodes never update the method. Public records are flat and multiline; reject malformed fields and omit a reply following a private field because that delimiter can be ambiguous. Limit to controlled synthetic records. No private traces for training.

[Method factories](banking.py): `same_model(config, version, journal)` wraps the upstream model for review; pass the same actor configuration to the official `Runner`. `scored(host, 'surprise' | 'key' | 'last')` takes a pinned local host. Each returns the method and its audit object. Construct fresh instances for every run and resume; the runner replays completed blocks. Scored replay incurs additional local forward calls, including on reconstruction. The returned selector counts replay tokens. Keep additional reviewer usage outside actor token metrics and add it to total costs. The common prompt-memory back end uses the upstream BM25 positive matches, up to eight selected-step cards. Terminal empty `finish({})` actions are not meaningful span candidates in Banking. No candidate is promoted to a persistent rule. The full-record review and prefix-only score arms differ in both information timing and cost; do not call it an equal-information comparison.

## Secondary track · SelfImprove-Bench

Pinned [upstream](https://github.com/theseus-labs-rsi/SelfImprove-Bench/tree/569438708d3de1989ba9cbcd0667bf79d2cc5d30). [FarmTrainingBridge](rsi.py) handles completed training feedback in `refine` and ignores examiner metadata. The phase guard belongs to the official runner; there is no phase field on `FeedbackResult`. Its Farm observation includes a reference profit: strip it and task identity before review. One normal Farm action is **one entire JSON plan**. Span localization in a full trial requires a parser mapping public plan days or operations to token positions. The current callback is not a complete `RSIMethod` or a working self-modifying agent. Never refine on replay or evaluation. Freeze the evolved artifact and compare against the unmodified one on the identical holdouts. Faster completion on training examples is not evidence of generalization or recursion.

## Offline checks

From the repo root, with the project environment active. Keep external checkouts isolated and untracked. The small serving environment below needs Python 3.12, OpenAI 2.x, httpx and pydantic. No credentials, network inference or GPU for the checks themselves.

```bash
mkdir -p ignored/bench
git clone https://github.com/Infini-AI-Lab/ServeLearnBench.git ignored/bench/serve
git -C ignored/bench/serve checkout --detach 57aa919b5ae71d60c38a7ed559262447406f1e8b
git clone --filter=blob:none --sparse https://github.com/theseus-labs-rsi/SelfImprove-Bench.git ignored/bench/rsi
git -C ignored/bench/rsi sparse-checkout set benchmark configs/main benches/farm
git -C ignored/bench/rsi checkout --detach 569438708d3de1989ba9cbcd0667bf79d2cc5d30
uv venv --python 3.12 ignored/bench/env
uv pip install --python ignored/bench/env/bin/python 'openai>=2,<3' 'httpx>=0.27,<1' 'pydantic>=2.8,<3' pytest
(cd ignored/bench/serve && ../env/bin/python -m servelearnbench verify)
PYTHONPATH="$PWD:$PWD/ignored/bench/serve" ignored/bench/env/bin/python -m lab.introspection.smoke banking
PYTHONPATH="$PWD:$PWD/ignored/bench/rsi" python -m lab.introspection.smoke farm
python -m pytest tests/unit/test_introspection*.py -q
```

On this checkout all nine upstream fingerprints matched. A fake actor immediately finishing every task and a scripted review tested 336 serving updates in 28 blocks, 178 withheld tests, 336 review files and return of prior cards to the actor. No benchmark performance is implied. A scripted empty plan exercised one real Farm simulator result; the smoke supplies the same training/replay metadata as the official orchestrator. Its 12 upstream planner tests passed. Do not substitute either smoke for a run.
