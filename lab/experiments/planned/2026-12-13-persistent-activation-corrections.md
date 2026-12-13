# Experiment: Persistent activation corrections

Status: planned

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
