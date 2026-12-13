# PPPC home research handoff · 2026-12-12

**Resume on `pppc/home-decision-replay`, not `main`.** This branch contains the home studies and the correction to the H100 evaluation. The [CPU writer and checker](lab/authority/CPU.md) are implemented and sealed. The 9B authority test needs separate compute approval. The original H100 instructions and earlier budget estimates are historical, not authorization.

## Paste this into the next session

> Continue PPPC toward continual learning on a home DGX Spark. Read `HANDOFF.md`, `AGENTS.md`, `docs/constitution.md`, `lab/experiments/AGENTS.md` and the planned `authority-follows-evidence` experiment. Treat the prediction as fixed. Verify the frozen authority fixture and CPU writer outputs before any model run. Keep the 30 lexical ties as a separate diagnostic, never a replacement for the full trial. Do not launch jobs, rent hardware, train, push, or use private data without a new go-ahead. Report which decisions were fixed **and** broken, with denominators and family-level uncertainty. Separate tests of a model's tendency to fail from explanations written after a failure.

## The decision to make next

Read [Authority follows evidence](lab/experiments/planned/2026-12-11-authority-follows-evidence.md). **Implemented; CPU checks complete, 9B verdict pending.** Does the lesson need to retain the reason for trusting a source, or just the source's identity?

Example: previously runner A held the shipping image. Trust A because it tested that image. Later the image moves to B. Correct trust should move to B. In a matched control only runtime or a label changes; correct trust must stay with A. A source pointer alone could pass the previous study because authority never moved.

1. The [CPU fixture](lab/authority/world.py) builds fresh project twins where identical earlier observations and corrections are compatible with different criteria. The user's reason, not a hidden test label, distinguishes them. Separate the evidence, selected source, observed value and action. Include stable, changed and misleading cases.
2. Require both members of each switch/stay pair correct. A policy that just changes more often fails. Control for copied words, source order, stale roles, answer labels and extra text. Compare full equally informed feedback, a short rule, an extracted criterion, an explicit source, an unrelated detail and the opposite criterion. Use deterministic tools where possible. Record abstentions and collateral damage.
3. Keep the writer blind to future inputs and labels. Seal its record, reset the process, then draw independent tests. The [sealed record](lab/authority/prior/audit.json) uses separate writer and test processes. Prespecify counts, power assumptions, gates, prompts, model, compute ceiling and halt conditions **before** measurement. Use subagents for independent implementation and checking if available.
4. A later dreamer should predict host mistakes **before** the outcome. Generate both causally meaningful changes and equivalent views. Test whether a proposed belief correction restores the right behavior without erasing valid exceptions. A model contradicting itself is a lead, not independent evidence. Never treat an imagined outcome as verified history.

## Evidence and limits

| Study | Decision-relevant finding |
|---|---|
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
python -m lab.why.run mode=verify root="$D/2026-12-11-reasons-across-actions"
python -m lab.local_reference.run mode=verify root="$D/2026-12-11-local-reference-transfer"
python -m scripts.verify_local_reference "$D/2026-12-11-local-reference-transfer"
python lab/spikes/evidence-trust/compile_source.py
python lab/spikes/evidence-trust/check.py
```

The archive verifiers reconstruct decisions and summaries; they do not regenerate model logits. Tested in the original Python 3.12 environment: 784 tests plus 18 subtests. Measurement commits: `9f9f690` (pilot), `b67f037` (scope), `d23f707` (self-cues), `862cc61` (orders), `fcb7fa2` (independent history), `284c0ba` (reasons + mirrors). Predictions predate the runs. Use the per-run manifests for exact versions. Latest runs used Qwen/Qwen3.5-9B BF16 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, Transformers 5.27.0, torch 2.15.0, Hydra 1.3.8 and NumPy 2.5.5. Native chat and raw completion token boundaries differ.

**Preservation:** compact synthetic rows, manifests, reports, tests and source are tracked. Full per-prompt caches under `ignored/experiment-artifacts/`, original VM logs and downloaded weights are not required for the commands above and do not travel with Git. Some verifiers hash every Python sibling and the protocol. Put new work in a separate package and Hydra config rather than changing a measured module. Avoid editable installs in a measurement checkout: legacy tracked egg-info can become dirty. The prior W&B waiver applied to these pilots. Never assume funds, logins or approval carry to another platform.
