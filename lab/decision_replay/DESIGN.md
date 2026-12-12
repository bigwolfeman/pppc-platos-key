# Home decision replay — test register

**Classification:** individually gated experiments, not an automated trial search. No queue runs through a decision point. This register comes before implementation and observation. The first two study whether memory helps and which lesson to retain. Later rows are conditional designs, not runnable claims. Give each conditional row its own frozen planned file, independent evaluation data and budget before measuring it. Do not recycle a development result as confirmation. Design rationale: [home learning note](../../.agents/notes/proposed/architecture/2026-12-11-home-decision-replay.md).

## First controlled world

Use twelve public, synthetic coding-workflow families, each in two opaque projects with opposite valid conventions. Each decision offers three actions in seeded order. One is a context-specific exception. A deterministic, non-LLM checker applies the selected action to a sandboxed toy state and checks its postcondition. Never execute arbitrary generated text. This is **constrained first-action choice** with supplied rules, not learning to write rules or solving entire issues. Score the next single label by logits. Fresh context per decision; never expose the gold index, future outcome, phase, family ID or checker to the model. Same choices across arms. No chain-of-thought generation. Include a simple lexical baseline and report action-position skew. Keep the formats and token limits fixed before confirmation.

```
observe one adjudicated incident per project and family; hold back at least one delayed correction
probe later, different prefixes with/without that family's correct note; record wins and losses
freeze stores and chooser using only information then available
score new task variants and exceptions under common history (no audit feedback)
reveal changed rules for a subset; invalidate the old versions before retrieval
score changed rules plus retained old rules; keep before and after scores separate
```

Observe, replay and audit examples differ in work items. Order and project assignments come from a fixed seed; multiple renderings are repeated measures, not independent families. An explicit rule change must be visible as feedback before a policy is expected to adapt. Delayed outcomes, a stale record, identical basenames in different projects, and an untrusted event are plumbing tests. Policy input excludes future facts; the evaluator alone can look up the correct family for oracle and deliberately wrong controls. Fix the history across systems to estimate a decision effect, not the effect of changed future trajectories. No adapter updates during evaluation.

## Test order and stopping decisions

| ID | Single comparison or check | What would change the next step |
|---|---|---|
| G0 Evaluation integrity | Stable document and group splits before sampling, duplicate detection, holdout hashes, log provenance; fixing a seed alone is insufficient. | Mark historical transplant generalization invalid; no paid rerun by default. |
| G1 Offline gates | Unique project/event/time, no future or gold input, exact checker, balanced twins, shuffled choices, untrusted and delayed events, supersession, deterministic restart, identity/off switch. | Fail closed. A cheap heuristic ceiling means redesign before spending. |
| E1 [Project decision transfer](../experiments/successes/2026-12-11-project-decision-transfer.md) | Automatic lesson vs no memory. Diagnostics: forced correct vs wrong twin, recent, lexical raw retrieval, curated instructions, exceptions and reversals. | No forced benefit: check prompts, checker or task capability. Forced beats automatic: address retrieval. If a fixed rule solves it, keep it. |
| E2 [Counterfactual write selection](../experiments/refuted/2026-12-11-counterfactual-write-selection.md) | Historical paired uplift vs recency under equal storage. Credible random and surprise diagnostic arms. | If tied, do not build a more complex selector yet. Inspect selected-set overlap and variance. |
| D1 Writer bottleneck | With routing forced, compare rules distilled from a failed action, fix and evidence vs supplied rules, raw trace and hindsight demonstration. Verify content, scope and exceptions with executable evidence. | If generated rules lose, fix writer or feedback attribution before training. |
| D2 Intervention chooser | Train a regularized rescue/regression predictor from earlier paired replays; compare abstain vs lexical trigger with the same store, plus always-fire and never-fire. Hold out families and calibrate on development only. | If tied use the trigger. Count correct tasks lost as well as newly solved. |
| D3 Transfer beyond labels | On public chronological repo snapshots, restore the pre-decision prefix and evaluate free-form patches with hidden tests and a fixed call/time budget. Include curated instructions, deterministic tool, raw retrieval and the winning lesson system. Compare dependent and unrelated tasks. | No gain: stop generalizing from this simulator; inspect action-generation failures. |
| D4 Targeted parameter learning | Corrected-action-only rank-4 LoRA vs strongest text arm, alone and combined. Replay old valid decisions, exceptions and unrelated tasks. Compare targeted output projections to matched-size broader placement on independent families, not the CounterFact peak. | Proceed only on repeat errors despite correct context, or demonstrated serving savings. No merging. |
| D5 Gated residual | At the last prefill decision site, h' = h + gate · B A norm(h); compare rank-4 intervention vs D4, off, forced-on and wrong-scope. Test separately whether paired with/without-note activation differences help initialization vs action loss alone. | If the gate explains the gain, keep only the gate. Require cache reset, base identity and actual serving measurements. |
| D6 Dream teacher | Compare verified corrective actions vs same-model hindsight distillation vs stronger offline demonstrations. Identical prefixes and verifier; teacher alone sees hindsight. Compare to no night, matched replay tokens and no replay. | Drop self-teaching if errors compound. Train on action spans, never private reasoning traces. |
| D7 Long horizon | Interleave projects over seven staged updates, switch conventions twice, delay a correction, retract one false lesson and test reconstruction and rollback. Compare no updates, retrieval and best approved learner in separate closed loops. | Report time to correction, recovered and lost tasks, old-rule intrusions, bytes and cumulative time. Reject irreproducible rollback or cross-project activation. |
| D8 Replacement | Replay the same retained ledger on a new pinned host. Compare fresh, text, rebuilt parameters and activation mapping at matched adaptation cost. | Prefer rebuilding unless the translated carrier saves cost at matched behavior. |
| D9 Optional geometry | After G0, repeat held-out web and agent transplant grouped by issue; on new reader tasks compare question-first, post-question summary, question positions, evidence-minus-no-evidence delta vs full replacement and same-information text. | Only if a stronger teacher is useful and text/serving cost is limiting. Not required for E1–E2. |

Keep old v2 consensus, teacher tokens, memory portability and article LoRA oracle plans separate. Do not treat an unrelated QA score as evidence for home learning. For any training branch: tiny loss/gradient, memory, checkpoint/resume and rollback smoke first; select learning rate and sites on development, lock a separate promotion set, test once on a future audit slice. Hard invalidations precede model scoring. Save lineage from source episodes to each candidate, including negative results and deletions.

## Evidence standard

Report numerator/denominator, paired rescues/losses, cost per net rescue, exceptions, wrong-project effect, retention and reversal separately. Bootstrap whole rule families with both projects attached; also show per-family effects. The interval describes these synthetic families under a resampling assumption, not population-level certainty. Shared templates, same model and correlated errors limit inference. One seed by default; more seeds measure sensitivity, not more independent projects. Separate constrained policy tests from end-to-end coding outcomes. No changes to prediction meaning after observing data.

## Conditional training plumbing (D4–D5 only)

No real-model adaptation is part of E1–E2. Build and test the following primitives on **random tiny models only**, without fitting to any benchmark labels. The scope check is external, not a learned policy. The projection branch is an additive low-rank update with scale one (equivalent to LoRA alpha = rank); the residual branch edits only the last valid prefill state. The full sequence cannot be the loss target. No merge, serialization of the base, recurrent-state writes or concurrent serving.

```
lock host in eval, no gradients; choose named linear projection OR decoder layer
initialize FP32 factor A, zero B; require host identity at step zero
for a verified one-token decision: recompute prefix, no cache, gate by scope
    projection: add BAx to the linear output on prefill
    residual: add BA rmsnorm(h) at last decision site only
    minimize CE on the verified next action; detach hook after forward
save factors and optimizer with host, shape, site and evidence digest
restart and compare with uninterrupted run; disable and prove base identity
```

These checks establish mechanics only. Choose the actual candidate, training schedule, retention criteria and deployment format in a new protocol after the earlier decision points. A later test of real action spans needs token masks, not training on A/B/C shortcuts.

## Locked pilot details

Two opaque scopes (Cedar, Slate), randomized opposite assignments for each family, identical work items and option order across twins. Six virtual file-discovery and six formatting families use executable postconditions. The pre-audit ledger has twelve adjudicated corrections per scope, one delayed, plus an ignored untrusted event. The available-at check is strict. Two separate replay requests per family and scope precede the audit. A later feedback wave flips six families in both scopes; score another item in every family. Immediate response to announced changes is tested, not discovery of hidden drift. Never adapt on audit outcomes. The task checks use public fixtures, not actual builds. The untrusted event is a plumbing check, not evidence of adversarial robustness.

Use a plain, fixed `Answer:` prefix and first-token scores of ` A`, ` B` and ` C`, not generated reasoning or a multiple-choice judge. The actor sees only project, guidance, current request and choices. Decision pass = selected operation satisfies its postcondition. For the diagnostic `both_twins` count, both opposite projects must be correct on the same work item. A project-blind choice can be right on at most one of a pair of ordinary items. On exceptions both twins need the same special action. Counts use one independent resampling unit per family, not per choice or prompt. No cross-seed pooling.

| Arm | Visible guidance and selection |
|---|---|
| `none` | Empty. The project name is present in all arms. |
| `recent` | Most recently available trusted current rule in scope. |
| `raw` | One lexically selected incident correction, not a structured rule. |
| `instructions` | All current supplied rules in availability order. More tokens; cost comparator. |
| `automatic` | One lexically selected rule from all current trusted records. |
| `forced`, `wrong_twin` | Evaluator selects the correct family in this project or its opposite. Diagnostic only. |
| `stale` | Same lexical reader but frozen at the first audit, not a forced obsolete match. |
| `recency`, `random`, `surprise`, `uplift` | E2: four eligible records per scope selected by time, fixed random draw, historical verified-label surprise conditional on the three choices, or average historical correctness change from a forced rule. Same one-rule lexical reader. |

Lexical matching uses request-only cosine on binary lowercase alphanumeric words after the fixed stop list in `protocol.py`. Abstain on zero, break ties by most recent availability. Scope and eligibility are determined before similarity; never use the hidden family for automatic routing. Controls share full rendered prompts and logits when identical. `family_hits` counts project/family matches, not version validity or causal benefit. The selector uses privileged **past** labels available in this simulator. It is not an online estimate from unobserved actions. Neither E1 nor E2 tests spontaneous rule extraction, nor do four slots imply exactly equal token counts.

## Independent review · 2026-12-11

The research memo reviewed the older GitHub main. The local branch already separates document groups and puts text first. [ServeLearnBench §4.2](https://arxiv.org/html/2610.07792) reports 95.4 vs 14.1 for disclosed vs hidden environment knowledge across six models on Hidden cases. This is neither a coding result nor a measured ceiling for this host. [UpliftMem](https://arxiv.org/abs/2609.36805) and [MemCredit](https://arxiv.org/abs/2611.15600) are relevant to utility-aware retrieval; the pilot is about admitting rules to a bounded store. Do not claim priority or assume utility beats recency. The method amendment in E2 isolates storage from routing without changing the registered comparison. For the text gap, report both directions of disagreement with the forced rule. Net change alone can hide damage. Equal accuracy can also conceal that two systems solve different cases.

**Next data priority: review-comment replay (D3), not the 27B rerun.** Begin by qualifying one permissively licensed project before any expensive rollout. Check rights for source, issue text, comments and derived fixtures separately; do not bulk redistribute author comments. Find timestamped rule evidence, a later independent use, an exception, and a superseding event. Select by history, not by model failure. Require these fields per decision: project, immutable pre-decision commit, issue and rule-family IDs, decision time, exact evidence available then, adjudication time, rule effective interval, exception condition, permitted tools, checker revision and reproducible test command. Use fresh tasks after the frozen checkpoint when possible; a repository modification date does not prove training cutoff. Exclude duplicate cherry-picks, templated replays and related PRs across development and audit. Stop if a usable stream, rights or checkers cannot be established.

Start with a few historical positive and intentionally incorrect patches to validate checkers. Never include a later review, merged patch or test revealing the solution in an earlier prefix. Compare no memory, reset-time fixed instructions, as-of BM25 rule retrieval, an updated full ledger and a disclosed rule; keep the same starting snapshot, time, tool and output budgets. Current `instructions` in the simulator is a *live* bank, not a frozen reset file; `automatic` is word-set cosine, not BM25. First compare supplied vs extracted notes with routing fixed. Use independent checkers for task success and rule adherence. Count broken old successes, wrong-scope actions, stale applications and time to adapt separately. Lock the stream, primary outcome, family grouping, information budgets, costs and acceptable harm before collecting outcomes. The number of distinct families and discordant cases matters more than the number of rollouts. Do not infer equivalence from a wide interval, or promote an adapter just because the text approach is imperfect.
