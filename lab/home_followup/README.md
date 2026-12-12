# Home follow-up · operator guide

**Status: engineering only.** [The first pilot](../decision_replay/PILOT.md) tested supplied guidance. Here, rehearsal varies the kinds of practice examples and the writer must extract a rule from a past incident. No starting cohort is approved. Read the [locked comparisons and sample-size analysis](PROTOCOL.md) and [source review](SOURCES.md) before seeking data or money. No GPU, external teacher or private transcripts are required for the checks below.

## Exercise the code

From a clean clone, use the development environment from the first pilot (Transformers 5.27.0 with per-row `logits_to_keep`). On the Lor computer use `source .venv/bin/activate`. On other machines, first install the appropriate PyTorch and project development dependencies; do not overwrite vendor CUDA packages. In the repository root:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/verify_template.py
OMP_NUM_THREADS=2 python -m pytest tests/unit/test_home*.py -q
python -m lab.home_followup.run                     # no model or network
OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 python -m lab.home_followup.run mode=smoke
python -m lab.home_followup.run mode=verify
```

Remove `HF_HUB_OFFLINE=1` only to fetch the public pinned Qwen3.5-0.8B checkpoint if absent. `mode=smoke` always runs on CPU and uses only the generated Workshop fixture. This checks dataflow, not whether the predictions hold. No deployment or adaptation occurs. Change `root=ignored/another-folder` in both commands for an intentional new smoke. The same output root with an unchanged contract resumes from atomic checkpoints; never run two writers in it simultaneously. If the source, model, manifest or environment changes, use a fresh directory, not a copied cache.

A complete smoke has three past corrections, 18 practice decisions × two contexts, and six later decisions × nine contexts: **90 rows**, not 90 independent outcomes. Practice gives each replay method four paired examples per rule, with two shared ordinary examples. The writer sees one historical correction per rule and nothing from the audit. The generated, incident, and curated readings use the same forced family match. The `all` policy means every rule is retained but only the applicable one is shown. A strict three-field parser drops malformed advice to no memory; it does not verify factual correctness. Failed writer calls stop the run. Count a failed format as abstention and include that case. Do not present fixture accuracy as a research result.

`ignored/home-followup/result.json` contains the host pin, measured costs for this invocation, notes and statuses, the selected rule IDs, probe token accounting, choice logits and per-stream effects. `data.summary.balanced.paired` has `mixed-ordinary` and `generated-raw`. `fixed` and `broken` are raw flips, `mean` weights projects equally; the development `ci` must be null. `manifest.json` binds source, cohort and configuration. `mode=verify` reconstructs the report offline using `notes/`, `lengths/` and `scores/`, not fresh generations. These checks detect accidental mixing, not malicious tampering. Do not publish raw caches. No check here establishes that a valid-looking generated rule is grounded.

## Inspect potential real streams without scoring them

```bash
python -m lab.home_followup.run mode=inspect manifest=/absolute/path/to/candidate.json
```

Use `schema: 1` and `streams: [...]` in a JSON object. For exact field types see [records](types.py), [inspector](validation.py) and the mock-only shape in `tests/unit/test_home_followup.py`. Each stream requires:

- Unique `project` and public GitHub `repository` URL. Distinct repo URLs do not prove independence. Record a human `independence_review`, including pilot family exclusion and similarity checks.
- `rights` entries `source`, `incidents`, `fixtures`, each with a boolean `cleared` and an explicit `basis`. A string in a manifest is not legal clearance. Keep private and uncleared content out of the runner.
- `source_sha256`, `checker_sha256`, `test_command`: metadata for independent human review. The inspector checks hash shape, not the external files. It never executes commands in the manifest.
- `rules` and `decisions` arrays. Every entry needs a distinct `work_id` within the repo, a 40-hex `base_commit` for the pre-decision state and `record` with the appropriate fields from `types.py`. Keys must be globally unique. Times use UTC epoch seconds. A rule records only evidence available then and a separate reference note. Each decision includes a sibling `passes` list of three actual checker booleans, exactly one true, consistent with the zero-based `record.gold`. Do not infer an observed unsuccessful alternative from silence.
- Per project: 3 or more distinct rules in multiples of three. Per rule: four ordinary and two exception `practice` cases, then one `audit` of each group. All practice outcomes must be available strictly before the first audit in that stream. No duplicate incident or work item, and no leaked audit request. Include no unreviewed discussion text.

Inspection prints a content hash and structural inventory only. `mode=collect` rejects every unapproved manifest **before loading weights**. The allowlist is deliberately empty. A future change must verify provenance, license scope, exact checker outputs, independent sample size, tokenizer/gradient compatibility as applicable, and explicit run budget before locking a cohort. Do not add a CLI bypass. Real-host smoke, parity tests and timing must precede scale-up. This is a restricted first-action task, not a completed coding benchmark or deployment system.
