# Experiment: Nearby semantic changes

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC overnight · scope challenge

## Question

Can an activation-based familiarity check tell when a **small** change in instructions invalidates a correction, rather than just when the text looks different?

## Hypothesis

[The closed-format replay](../../spikes/style-support/NOTES.md) separated whole templates easily. A single changed word may instead alter the meaning of a quantity while preserving almost all the activation context. Test the gate on the difference between a harmless paraphrase and a change that should reverse the action.

## Predictions

Main prediction: the fixed radius has a higher false acceptance rate for a changed meaning in the same template than for a distant unseen format, paired family interval above zero.

Other predictions: wrong accepted corrections increase regret over the known template on matched action reversals; a typed semantic control distinguishes quantity and complement without seeing rewards.

If supported, require an independent meaning check instead of assuming proximity means eligibility. If not, test invariant unit and role transformations with a new schema. If inconclusive, count how often meaning, eligibility and actual best decision separately change.

## Method

```
construct public matched requests with unchanged syntax, action options and displayed quantities
contrast unchanged, benign phrasing, meaning change, distant format and counterbalanced actions
verify semantics independently and keep both reversing and stable ground truth
freeze the admission criterion, safety fallback and compiled reader before grading new jobs
measure false admission, unjustified rejection, reversal accuracy, cost and conditional damage
```

Planning only. Before new workloads, register exact operational problem and guard, balanced sources, new holdouts, code, checks, limits and inference procedure. Do not use the already observed distance gap to tune a gate. Do not spend for this plan without checking the common account's remaining budget, the owner's constraints and the benefit over CPU checks.

### Execution lock · 2026-12-17 UTC

[Exact design](../../near_scope/PROTOCOL.md). Single-word change in a repeated in-memory SQLite task. Family is the paired experimental unit, conditional on the existing frozen library. The original eligibility rule is unchanged. Ineligible means the deployed library has no rendering for these new descriptions, not that every accepted output will be incorrect. The primary does not condition on measured costs. Main and all control votes are sealed before any new test plan is run.
