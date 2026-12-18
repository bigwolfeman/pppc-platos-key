# PPPC · home research handoff · 2026-12-18

**Follow-up: [Self-Consolidating Language Models and the missing write-control test](docs/reference/self-consolidation.md).** Separate the decision of where to store an outcome from when to use it.


**New: [Nine-source review and next experiment](docs/reference/pppc-nine-sources.md).** The cheap text baseline narrowly won on balanced final choices. See [the comparator](lab/spikes/lexical-rehearsal/NOTES.md) and [decision-space stress test](lab/spikes/decision-reflection/NOTES.md).

**Use `pppc/home-decision-replay`, not `main`.** [Latest study](lab/experiments/results/2026-12-18-rehearsal-transfer/summary.md) · [manual local learner](lab/portable_rehearsal/WORKSPACE.md) · [research log](RESEARCH_LOG.md). Open `lab/rehearsal_transfer/explorer.html` locally to explore what changes with noise, workload and error cost. No account, server or downloads needed after cloning and installing NumPy.

```sh
git clone --single-branch -b pppc/home-decision-replay https://github.com/bigwolfeman/pppc-platos-key.git
cd pppc-platos-key
python3 -m venv .portable
. .portable/bin/activate
python -m pip install 'numpy==2.5.5'
python -m lab.portable_rehearsal.demo
python -m lab.rehearsal_transfer.audit
```

Python 3.12 tested. First command after installation really refits separate policy weights. Default is one illustrative block; `--full` runs all 32 blocks of the original study. Second audits **the other cohort**, including actual per-request feedback and held-out predictions. [Re-run training](lab/rehearsal_transfer/README.md) with Hydra. The two latest feature banks ship in Git. Older large captures and model checkpoints do not. No automatic deployment, parent training, or private monitoring.

## What to carry forward

On 3,080 held-out public request rows with simulated local rules, spacing eight updates among 256 records reached 225,491/394,240 vs 201,822 once, 192,626 for eight immediately. Reusing verified outcomes improved decisions **during** practice too. This is not a test of human dreaming or general language learning. With a common action, a frequency-only learner beat our rehearsed policy 256,000 to 229,936. Make the expensive policy earn the right to override the cheap one.

## Prompt for the next research session

> Continue PPPC for a home DGX Spark. Read AGENTS.md, the draft constitution, this handoff and the latest RESEARCH_LOG.md entries. Start with both NumPy commands. Do not restart historical H100 queues. Keep the parent frozen and the inference artifact detachable. Treat a verified refusal as evidence against the action taken, not a label for another. Compare against strong simple, lexical and frequency policies. Before adding a more expressive memory, test whether a tiny learned switch can profitably choose between a common default and a contextual exception on a different domain. Charge every extra outcome, report both rescues and regressions, and use held-out workspaces. Start in simulation. Do not deploy, use private data or assume a compute budget. Priorities are actionable learning and credible transfer, not retention research or self-generated truth.

For earlier lines of work see [the migration checkpoint](docs/reference/transfer-checkpoint.md), [prior technical brief](docs/reference/continual-learning-handoff.md) and [the SQLite weight update](lab/portable_learn/README.md).

---

## Archived handoff · 2026-12-12 (historical, not the current priority)

**Resume on `pppc/home-decision-replay`, not `main`.** This branch contains the home studies and the correction to the H100 evaluation. The [CPU writer and checker](lab/authority/CPU.md) are implemented and sealed. The [9B authority result](lab/experiments/results/2026-12-11-authority-follows-evidence/summary.md) is filed. No new run is approved. The original H100 instructions and earlier budget estimates are historical, not authorization.

## Historical prompt (superseded)

> Continue PPPC toward continual learning on a home DGX Spark. Read `HANDOFF.md`, `AGENTS.md`, `docs/constitution.md`, `lab/experiments/AGENTS.md` and the [episode localization protocol](lab/introspection/PROTOCOL.md). Treat the prediction as fixed. Verify the frozen authority fixture and CPU writer outputs before any model run. Keep the 30 lexical ties as a separate diagnostic, never a replacement for the full trial. Do not launch jobs, rent hardware, train, push, or use private data without a new go-ahead. Report which decisions were fixed **and** broken, with denominators and family-level uncertainty. Separate tests of a model's tendency to fail from explanations written after a failure.

## Historical priority · locating the weak belief

The [controlled 9B Farm attempt](lab/spikes/revision-audit/invalid/README.md) was **invalid**: the actor made a constant initial choice across 384 audit offers. Neither localization nor future transfer was established. Do not rerun the old lock. The [retrospective diagnostic](lab/spikes/revision-audit/NOTES.md) motivates a [directed support loss test](lab/experiments/planned/2026-12-12-directed-support-loss.md) against a first-change control. First qualify the response format with independent matched examples; insist on causal sensitivity, not a single exceptional action. No paid work without a new go-ahead.

Use [ServeLearnBench Banking L1](lab/experiments/planned/2026-12-12-banking-learning-localization.md) first for continual learning, [SelfImprove-Bench Farm](lab/experiments/planned/2026-12-12-frozen-refiner-transfer.md) second for refinement. [Implementation and offline commands](lab/introspection/PROTOCOL.md). Both official scores are still unmeasured. Do not equate checked per-item evidence with Banking's scalar-only feedback. The small and large Farm diagnostic actors both exhibited collapse under their respective constrained interfaces.

## Separate internal experiment

Read [Versioned criterion replay](lab/experiments/planned/2026-12-12-versioned-criterion-replay.md). The old source stopped being a reliable pointer when evidence moved. Now separate changes in evidence from changes in the user's criterion. After reset, can a short active criterion outperform showing the full incident under identical version and retrieval decisions? Require successful switches **and** preservation of still-valid behavior. Do not leak a gold criterion to the end-to-end reader.

Keep both the immutable history and the replaceable compiled record. Test lexical traps, reversals, retired rules, competing scopes and unrelated updates. Keep a deterministic executor and short text as serious controls. The learned writer, source selection and tool composition has only been reconstructed retrospectively; it needs a forward test. Use subagents for independent implementation and checking where available. A later dreamer should anticipate the host's failures **before** seeing the outcome. Imagined contradictions can nominate counterexamples; they are not independent evidence.

## Evidence and limits

| Study | Decision-relevant finding |
|---|---|
| [Moving authority](lab/experiments/results/2026-12-11-authority-follows-evidence/summary.md) | 37 vs 8 of 128 pairs with a criterion vs unrelated detail. Criterion alone 96; direct report selection plus lookup 123. [Composed writer + model + tool](lab/spikes/compiled-authority/NOTES.md) solved 108 retrospectively, 16 abstentions. |
| [Project decisions and storage](lab/decision_replay/PILOT.md) | Supplying a scoped rule after reset improved ordinary choices from 9 to 18 of 24. Replay selection scored 13/24 vs recency 12/24: inconclusive. Keep the ledger; limit what is shown first. |
| [Self-model rehearsal](lab/experiments/results/2026-12-11-self-model-rehearsal/summary.md) and [opposed motion](lab/experiments/results/2026-12-11-opposed-motion-rehearsal/summary.md) | Largest personal discrepancies alone performed poorly. Four discrepancies plus their opposites gave 43,251 vs 34,128 goals out of 65,536. Full-data fitting was stronger. Toy dynamics, not an LLM or sleep result. |
| [Scope projection](lab/experiments/results/2026-12-11-latent-scope-transfer/summary.md) and [self-cues](lab/experiments/results/2026-12-11-self-cued-rule-application/summary.md) | A readable branch bit was not a reliable control knob. The projected arm solved 204/288 vs 203 baseline; true text cue 270. Automatic text improved 85 but broke 58 of 576; inconclusive. |
| [Order audit](lab/experiments/results/2026-12-11-invariant-decision-audit/summary.md) and [historical correction](lab/experiments/results/2026-12-11-portable-position-correction/summary.md) | Both equal-cost order triples solved 14/192 changed-input pairs. An old letter correction fixed 32 but broke 38. Do not tune on the same cases. |
| [Local history after reset](lab/experiments/results/2026-12-11-local-reference-transfer/summary.md) | The retrospective 14→55/192 result used coupled class counts. Independent histories gave 382/1,024 vs 375, 231 fixes and 224 losses. Checked intermediate information took native chat from 369 to 925. The [skew gain](lab/spikes/shift-decomposition/NOTES.md) survived shuffling predictions within rule. |
| [Reasons across actions](lab/experiments/results/2026-12-11-reasons-across-actions/summary.md) | **Supported for the combined record:** 189/256 vs 144 for answer alone (+50/−5; +17.58 points [12.50, 22.66]). Action plus source without rationale got 191. No demonstrated incremental advantage of the rationale on changed actions. |
| [State interventions and trust](lab/spikes/evidence-trust/NOTES.md) | A correct pre-lookup state span rescued five of 128 decisions, a conflicting span broke 81. Same-request donor states control behavior, not truth. A deterministic inverse lookup recovered the source on these structured cases only. |
| [Mirrored boundary audit](lab/experiments/results/2026-12-11-mirrored-boundary-audit/summary.md) | The old upper-edge pattern reversed. Above 840 errors vs below 1,081, each out of 2,304 displays over 48 scenarios. The sign changed with clause order. Do not train an upper-only fix. |

These studies do **not** show durable skill acquisition, an autonomous dreamer, or improvement on real user projects. The design target is a replaceable frozen base with a versioned, scoped experience ledger. Text, tools and explicit rules are serious baselines. Treat activations and any future removable adaptations as rebuildable artifacts; do not merge weights or change the constitution without owner review. Keep the [real-data gate](lab/home_followup/SOURCES.md) closed until evidence rights, chronological independence and outcome checks are adequate. See the [longer research register](lab/decision_replay/DESIGN.md) and [writer prototype](lab/home_followup/README.md).

**Original program:** see the [corrected H100 report](REPORT.md). Three of seven were attempted; four and the [probe bank](lab/spikes/probe-bank/README.md) are parked. The donor transplant evaluation did not demonstrate a valid holdout. Do not use the old `main` verdict or assume both complete smoke scripts ran. Keep the stronger-reader, portability and concept-key questions separate from home learning.

## Resume without Lor, GPU credits or model downloads

Use a CPU environment for replay. On a Spark keep the vendor-supported PyTorch/CUDA stack; the L40S environment is not a tested Spark install. No GitHub or Hugging Face token is needed to read this public branch or score the archived rows.

```bash
git clone --branch pppc/home-decision-replay https://github.com/bigwolfeman/pppc-platos-key.git
cd pppc-platos-key
# For a new CPU environment only. Skip these three lines if already set up.
uv venv --python 3.12
source .venv/bin/activate
uv pip install '.[dev]'
# Always activate the environment first; legacy tests spawn `python`.
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
python scripts/verify_template.py
python -m pytest tests -q -m 'not gpu'
D="$PWD/lab/experiments/results"
python -m lab.authority.run mode=verify root="$D/2026-12-11-authority-follows-evidence"
python lab/spikes/compiled-authority/check.py
python -m lab.why.run mode=verify root="$D/2026-12-11-reasons-across-actions"
python -m lab.local_reference.run mode=verify root="$D/2026-12-11-local-reference-transfer"
python -m scripts.verify_local_reference "$D/2026-12-11-local-reference-transfer"
python lab/spikes/evidence-trust/compile_source.py
python lab/spikes/evidence-trust/check.py
```

The archive verifiers reconstruct decisions and summaries; they do not regenerate model logits. Tested in the original Python 3.12 environment: 784 tests plus 18 subtests. Measurement commits: `9f9f690` (pilot), `b67f037` (scope), `d23f707` (self-cues), `862cc61` (orders), `fcb7fa2` (independent history), `284c0ba` (reasons + mirrors), `33e744c` (moving authority). Predictions predate the runs. Use the per-run manifests for exact versions. Latest runs used Qwen/Qwen3.5-9B BF16 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, Transformers 5.27.0, torch 2.15.0, Hydra 1.3.8 and NumPy 2.5.5. Native chat and raw completion token boundaries differ.

**Preservation:** compact synthetic rows, manifests, reports, tests and source are tracked. Full per-prompt caches under `ignored/experiment-artifacts/`, original VM logs and downloaded weights are not required for the commands above and do not travel with Git. Some verifiers hash every Python sibling and the protocol. Put new work in a separate package and Hydra config rather than changing a measured module. Avoid editable installs in a measurement checkout: legacy tracked egg-info can become dirty. The prior W&B waiver applied to these pilots. Never assume funds, logins or approval carry to another platform.
