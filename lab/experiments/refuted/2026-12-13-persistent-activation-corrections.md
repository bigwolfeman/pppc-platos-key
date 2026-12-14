# Experiment: Persistent activation corrections

Status: refuted

Date proposed: 2026-12-13
Owner: PPPC home · post-reset neural transfer

## Question

Can a single shared fast-weight branch written from verified past corrections improve novel decisions after a clean restart without retrieving the correction or being told which memory to apply?

## Hypothesis

An activation pattern that recurs when one governing criterion matters may let a small output-projection correction transfer to cases that require a different action. If it only raises the old action token, that is not rule learning. The [previous criterion study](../successes/2026-12-11-authority-follows-evidence.md) supplied the rule in context and is not evidence for this mechanism.

## Predictions

Main prediction: the shared projected fast branch solves more held-out switch-and-stay pairs than the unchanged parent after reset, with a positive paired interval over independent rule families.

Other predictions: the branch beats matched shuffled correction associations on those pairs; protecting validated old behaviors reduces old-task regressions versus an otherwise identical unconstrained update.

If supported, test interference over increasing numbers of corrections, competing project scopes and actual open-ended actions. If not, separate inability to write from inability to generalize or self-address before testing a nonlinear reader. If inconclusive, estimate needed independent families and stop. Any old-task harm blocks automatic adoption, even if the primary is positive.

## Method

```
freeze fresh public or synthetic task families, one model revision, eligible serving evidence and a disjoint audit
within each family establish a visible task identity, an initially unstated rule and plausible alternatives
log the unassisted decision before feedback, including successes as protected evidence
collect verified replacement actions on observed errors; no reward-only pseudo-labels
replay the original prefix with a frozen parent; form candidates without editing the parent
lock a single shared checkpoint per condition; strip all episodes, writer state and prior caches from serving
restart in a new process with only the pinned parent, serving tensors and the fresh user task
cross changed facts requiring a different action with irrelevant edits requiring preservation
score both members correct; report old-task losses, new-task gains, refusals and capacity as writes accumulate
```

Controls: native, disabled branch, ordinary matched update without protection, equal-budget shuffled associations, compact verified note and full history as separate context benchmarks. Include label permutations, wrong-scope controls, unrelated prompts and close exceptions. Never pass a gold rule ID, task-to-module mapping, hidden boundary or evidence from future tests. One matrix serves all scopes; a legitimate project name or working tree can be visible in the ordinary task. If exactly identical inputs require conflicting answers, withhold the impossible cases from the identifiable primary by design and report them as a negative control. Use all planned families, including no-error and no-write families. Separate fitting the original token from transfer to a changed answer. Counterbalance action frequencies; measure reader latency and writer cost. No real project data without authorization.

The [engineering spike](../../spikes/fast_voice/NOTES.md) is the linear reference. A fixed linear delta folded into the same projection is algebraically the same intervention; do not count it as a distinct algorithm or modify the parent. Test an activation-conditioned nonlinear MLP separately, then a learned input/output bridge only if there is evidence of a bottleneck. A separate writer comparison should fix the reader and the evidence, and vary whether matched replay includes discriminating counterexamples. Do not attribute the whole system's performance to the watcher without a budget-matched write-selection control.

Before inference, lock exact model and revision, layer, rank, step budget, protected-span capacity policy, training and admission splits, cohort count, sources, tokenizer, metrics, family resampling and spending limit. Require a competent base interface, verified teacher corrections, unchanged base hashes, exact disable and reload controls, disjoint held-out prompts and balanced changed actions. No authorization for paid inference, parent edits, live deployment or a leaderboard claim is implied by this plan.

### Method lock · 2026-12-14 UTC, before model measurement

One frozen `Qwen/Qwen3.5-9B` revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, native non-thinking chat, restricted single-token North/East decision (North on exact tie; keep raw logits and full vocabulary ranks). BF16 host, FP32 width-32 branch on layer 23 feedforward output projection (zero-based). One fixed compression drawn with seed 0. Same branch serves both projects in each of 32 independent synthetic streams, reset between streams. A then B, eight verified practice items each. Never expose project-to-policy bindings to neural inference. One proposal per original native error under the relevant arm, skip already corrected items. Differentiate full-vocabulary target cross entropy, limit Frobenius step to 0.1 and halve at most five times until the original practice loss drops. No audit optimization. Before B, protect up to eight leading right-singular directions of the compressed inputs (every unpadded position) of native-correct A cases. This is approximate, not the full-span protection of the tiny engineering test. Compare an unprotected arm sharing the exact after-A checkpoint, and a protected placebo swapping project names during practice only, with the same target and proposal opportunity schedule. Report actual steps. Compare native, the three neural conditions, compact explicit criterion, and criterion plus full practice history. Text references intentionally get privileged information. Separately verify disabled equals native, read after A, and probe the protected checkpoint with project names exchanged. The latter diagnostic changes the visible project only and retains the original scoring target.

Hold out two switch/stay pairs per project (128 pairs, 256 decisions), plus 64 unrelated queries with explicit instructions. Compare protected after B versus native on complete pairs; both answers must be right. Retention measures losses on A between the common A checkpoint and each final branch. Preserve all streams and report corrections, losses, abstentions, time and memory. Paired percentile intervals across 32 whole families, 10,000 draws at seed 0. A positive lower endpoint supports the registered main prediction, an upper endpoint below zero contradicts it, otherwise inconclusive. Require additional separation from shuffled training for a claim of correct project association. No deployment on any observed retention harm.

Engineering gates: independent checker, prompts and single-token continuations disjoint where required, no truncation. A dry run on tiny random dense and hybrid models. On the single authorized L40S run first exercise four disjoint smoke streams. Explicit-rule smoke must produce both labels and beat always-first on the balanced paired-task decisions scored singly. Require actual loss reduction, finite bounded updates, checkpoint save/resume, matching reload and native rollback, frozen parent, memory and time headroom. Quarantine a broken run. Freeze writer output before sending test prompts. Separate processes for the neural reader and reference text. No test rewards in either process. No additional seeds, no retries, no model API, no W&B; one machine for at most 60 minutes and $2.35. This is a pilot, not a deployment or a full benchmark.

## Results

[Registered scores, retention counts, controls and reproducibility](../results/2026-12-13-persistent-activation-corrections/summary.md). Protected final 42/128 pairs vs native 53/128, 2 gained and 13 lost. Plain 36, shuffled 41, compact verified rule 100, full practice plus rule 125. The A-only checkpoint solved 18/64 A pairs vs native 17. Following B, protected lost 5/53 initially correct A singles, plain lost 9/53. The frozen parent and all diagnostic outputs survived the restart gates. There is no deployment.

## Verdict

not supported: −8.59 percentage points [−14.84, −2.34] for protected vs native, paired over 32 independent streams. The registered comparison goes the wrong way. Neither secondary resolves: vs shuffled +0.78 [0.00, 2.34], and protection minus plain A-loss rate −7.55 [−17.24, 2.00]. This is one configuration, seed and synthetic two-project grammar, not a rejection of all neural sidecars or evidence that parent weights must change.

## Updated hypothesis

Changing a shared answer preference may be easier than binding an observed property to a project identity. The first project's practice fit already failed to transfer reliably before B, so better protection alone is insufficient. Inspect paired score changes under a name exchange, then test project-sensitive updates on fresh held-out conflicts against an equal-budget ordinary gradient. Do not deploy or retune on this cohort.
