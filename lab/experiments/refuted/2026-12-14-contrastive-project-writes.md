# Experiment: Contrastive project writes

Status: refuted

Date proposed: 2026-12-14
Owner: PPPC home · paired neural pilot

## Question

Can a neural write trained on the difference between independently verified project outcomes change the answer when the project changes, without merely pushing both projects toward the same token?

## Hypothesis

The [first post-reset pilot](../refuted/2026-12-13-persistent-activation-corrections.md) changed the output score on both projects in the same direction for 125/128 matched situations and in opposite directions for none. Ordinary per-example training may reward changing a shared answer preference. A loss defined on the difference between the two projects' scores removes a pure common offset. It still needs a representation capable of binding the project to the relevant property.

## Predictions

Main prediction: on fresh project families after reset, a contrastive update beats equal-budget paired cross entropy on complete four-decision groups, with a positive paired interval over independent streams.

Other predictions: reducing correct rule-to-project associations by swapping project names reduces the contrastive arm's score; its common share of squared output-margin change is lower than that of matched cross entropy.

If supported, stress-test acquisition without matched examples at every update and retention as project count grows. If not, test a nonlinear interaction between project identity and current evidence before increasing rank or changing the parent. If inconclusive, keep the exact estimand and increase independent streams rather than adding repeated phrasings.

## Method

```
construct fresh matched practice twins where the same evidence implies different verified actions in two projects
include concordant cases where the project should make no difference, and unrelated anchors
obtain both labels independently; never treat swapping a name as proof that the answer reverses
give both writers identical examples, schedules, step budgets, regularizers and active parameter counts
m(x) = score(East) - score(North); s = +1 if A requires East on a conflict, otherwise -1
contrastive loss on a conflict = softplus(-s * (m(A,x) - m(B,x)))
matched control = mean binary cross entropy on the same two margins and correct labels
use matched ordinary retention loss on concordant cases; monitor margin change, rank and saturation
seal all branches, restart, provide only new tasks, record all four answers for each project-by-property group
require both projects right under both changes; report simpler single/pair transfer, losses and abstentions separately
```

This is a new paired consolidation schedule, not a rerun of the previous sequential A-then-B study. Include common-shift and project-only shortcuts: neither can solve a full group with opposite required answers across projects and across evidence states. The contrastive objective alone is invariant to a shared offset, not guaranteed to put either action above the decision boundary. Include secondary direct evidence of correct signed separation and ordinary action accuracy. Require no growing per-project key table, gold router, old examples or state cache at inference. Use identical-length or fixed-padding batches for the matched twins, with a repeated identical-input floor. Compare native and explicit text references. Freeze independent family count, data hashes, source seal, model, gradient scale, sites, budget, stop tests and compute approval before inference. Do not promote this hypothesis from retrospective pilot rows.

### Method lock · 2026-12-14, before inference

The owner requested continuing experiments after the earlier pilot. Use [the binding protocol](../../binding/PROTOCOL.md). The primary test is `linear_diff` vs `linear_ce` on 64 complete four-answer groups in 32 fresh paired streams. Keep the original internal branch, equal practice evidence, optimization schedule and fixed site in both arms. Swapped association and squared common change are secondary, not replacements for the primary. A separate paired-writer study of a structured neural interface shares the task data and references. Do not pool the two studies or tune on either.

## Results

[All matched streams and controls](../results/2026-12-14-contrastive-project-writes/summary.md). The original linear fast branch solved zero of 64 conflict quartets under ordinary training and zero under the difference objective. Their individual scores were 126/256 and 123/256. The swapped arm also solved zero. The common component of squared margin movement fell from 99.62% to 98.32%; that small change did not produce successful binding.

## Verdict

can't tell: 0.00 percentage points [0.00, 0.00] paired change in all-four success, all 32 streams tied at the floor. This degenerate bootstrap cannot bound the population effect. No evidence of a benefit here. This is not a rejection of all contrastive training or equivalence between the two update rules.

## Updated hypothesis

Ordinary correction of an internal linear projection may lack the interaction needed to distinguish projects. Change the interface, not just the objective. See the separate [warmed-interface test](../successes/2026-12-14-warming-the-interface.md) and prospective [new-wording consolidation](../planned/2026-12-14-new-wording-consolidation.md) comparison. More copies of the same floor cases would not identify the transfer failure.
