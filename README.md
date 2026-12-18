# pppc-platos-key

**Home continual learning:** [Current handoff](HANDOFF.md) · [NumPy learner](lab/portable_rehearsal/) · [transfer study](lab/rehearsal_transfer/). The original H100 program below is historical.

Can different language models share one activation space well enough to carry a **memory** between them?

This repo tests "Plato's Key" style maps (one rotation plus one scale between two models' hidden states) on a hybrid frozen host, **Qwen3.5-9B** (GatedDeltaNet plus attention). It asks three questions for a long-running memory system (PPPC):

1. **Portability.** Can a memory fitted on one host move to the next model version with a closed-form map?
2. **Stronger reader.** Can a stronger model (Qwen3.6-27B) read evidence and hand its translated states to the frozen 9B, so the 9B answers what it fails to answer with the same evidence in its own context?
3. **Concept keys.** Does the consensus of several models' mapped states match paraphrases better than any one model?

The host's weights never change. Data is public only.

## Home continual learning

[Moving authority](lab/experiments/results/2026-12-11-authority-follows-evidence/summary.md): with a reviewed criterion the frozen reader solved 37/128 pairs against 8/128 for the matched control, 96/128 after removing the incident, and 123/128 with direct report selection and a deterministic lookup. The [learned writer plus source reader](lab/spikes/compiled-authority/NOTES.md) reached 108/128 in retrospective replay. Next: [versioned criterion replay](lab/experiments/planned/2026-12-12-versioned-criterion-replay.md). See also [CPU-only exception rehearsal and writer checks](lab/home_followup/README.md). The [project history audit](lab/home_followup/SOURCES.md) did not qualify a confirmation cohort. No paid run is enabled.

Read the [completed single-host pilot](lab/decision_replay/PILOT.md), [operator handoff](lab/decision_replay/RUN.md), [test register](lab/decision_replay/DESIGN.md) and [research brief](lab/decision_replay/RESEARCH_PROMPT.md). They do not run the original two-GPU queue. Read the [holdout correction](REPORT.md) before interpreting historical loss results.

## Start

An agent with GPUs starts at [docs/start-here.md](docs/start-here.md). Everyone else:

| Read | For |
|---|---|
| [docs/constitution.md](docs/constitution.md) | goal, scope, principles |
| [docs/reference/pppc-history.md](docs/reference/pppc-history.md) | what the parent program measured, including the "teacher limit" |
| [docs/reference/literature.md](docs/reference/literature.md) | what the shared-geometry papers support, with per-paper summaries |
| [lab/experiments/planned/](lab/experiments/planned/) | unrun experiments with predictions written before measurement |
| [lab/spikes/probe-bank/README.md](lab/spikes/probe-bank/README.md) | quick variants and GPU queue files |

## Quickstart

```sh
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,fla]"
python -m pytest tests -q                 # CPU: maps, hooks, self-replay identity, every config and queue line
bash scripts/smoke.sh                     # every task end to end on two small public models
python scripts/run.py task=key_swap models=qwen_9b_from_27b      # one real run (2 GPUs, W&B online)
python scripts/gpu_queue.py lab/spikes/probe-bank/queue_wave1.txt # a wave, packed onto free GPUs
```

## Layout

```
src/platokey/          library: align (maps), hooks (read/write residual stream), positions, extract, scoring, memtok
src/platokey/evals/    one module per task; scripts/run.py dispatches task=<name>
configs/               Hydra: models/, data/public.yaml, task/
lab/experiments/       predictions before results (template protocol)
lab/spikes/probe-bank/ quick probes and wave queues
docs/                  constitution, reference, paper summaries
.agents/               decision notes, skills, cookbooks (AI project template)
```

The repo follows the [AI project template](https://github.com/bigwolfeman/ai-project-template): predictions before results, one main prediction, verdicts filed as supported, not supported, or can't tell. Check the tree with `python scripts/verify_template.py`.

## Reflective replay · separate CPU mechanism study

[Matched learner protocol and results](lab/reflective_replay/PROTOCOL.md): vary the learner's mistaken prior while keeping the world and experience fixed. Compare predictions under new actions, not just whether the goal was reached. This small explicit simulator is not an LLM benchmark, a real-project trial or a model of sleep physiology.

## Latent scope transfer · frozen 9B

[Pre-choice correction results](lab/experiments/results/2026-12-11-latent-scope-transfer/summary.md) compare historical projections with an explicit textual scope cue after a rule reversal, including every answer order. This is a synthetic intervention study, not a test of persistent learning.

## Self-cued decisions · frozen 9B

The [self-cue report](lab/experiments/results/2026-12-11-self-cued-rule-application/summary.md) separates reading a condition, acting on a cue, detecting order dependence and pooling scores. The main result is inconclusive. Gated and pooled results are diagnostics, not a learned memory.

## Does the decision follow the input? · frozen 9B

The [matched order audit](lab/experiments/results/2026-12-11-invariant-decision-audit/summary.md) and [historical calibration](lab/experiments/results/2026-12-11-portable-position-correction/summary.md) share one verified grid; both were inconclusive. [Post hoc score differences](lab/spikes/paired-drift/NOTES.md) motivate a [test of local references](lab/experiments/refuted/2026-12-11-local-reference-transfer.md) on independently sampled histories. No model change or deployment.

[After a genuine process reset](lab/experiments/results/2026-12-11-local-reference-transfer/summary.md), four prior inputs per rule gave 382 vs 375 correct of 1,024. [Exploratory checks](lab/spikes/shift-decomposition/NOTES.md) separate changing a rule's usual action from identifying individual cases. With verified intermediate values, errors clustered just beyond the upper bound. The [mirrored test](lab/experiments/refuted/2026-12-11-mirrored-boundary-audit.md) separates numeric direction from display position and syntax.

## Which part of a correction transfers?

[Reasons across actions](lab/experiments/results/2026-12-11-reasons-across-actions/summary.md): old action plus governing source and rationale beat the old action alone (189 vs 144 of 256); naming the source without the rationale got 191. The [mirrored boundary audit](lab/experiments/results/2026-12-11-mirrored-boundary-audit/summary.md) reversed the earlier numeric asymmetry. [Evidence trust](lab/spikes/evidence-trust/NOTES.md) checks how a conflicting intermediate value can override a good decision. The [follow-up](lab/experiments/successes/2026-12-11-authority-follows-evidence.md) moves the evidence that made a source authoritative.

## Detecting a learning need

The [local mistake detector](lab/spikes/mistake-detector/NOTES.md) records expectations before action, checks delayed evidence, and learns which tests to prioritize after recurring misses. Run `python lab/spikes/mistake-detector/demo.py` for a controlled regression with real pytest subprocesses. It is a lab prototype, not an installed agent hook.

## Where should the agent learn?

The [episode localization prototype](lab/introspection/PROTOCOL.md) compares asking the actor directly about a completed trajectory with span surprise and history-conditioned activation keys. [ServeLearnBench Banking L1](lab/experiments/planned/2026-12-12-banking-learning-localization.md) is the primary continual-learning track; [SelfImprove-Bench Farm](lab/experiments/planned/2026-12-12-frozen-refiner-transfer.md) is the secondary adaptation track. The [small Farm diagnostic](lab/spikes/weak-spans/NOTES.md) found a collapsed actor, not a benchmark result.

The [9B Farm attempt](lab/spikes/revision-audit/invalid/README.md) stopped on constant actions. Neither localization nor one-slot transfer received a verdict. A [separate exploratory archive audit](lab/spikes/revision-audit/NOTES.md) distinguishes evidence that reinforces a choice from evidence that undermines it. [Directed support loss](lab/experiments/planned/2026-12-12-directed-support-loss.md) is a fresh proposed test, not a validated detector.
