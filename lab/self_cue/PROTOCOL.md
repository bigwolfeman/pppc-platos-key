# Self cue · prospective synthetic controls

This is a temporary intervention study, separate from both continual project learning and the earlier [privileged scope test](../latent_scope/PROTOCOL.md). One immutable Qwen3.5-9B, BF16, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, seed 0. No learning on the audit. No second model. Use the same three-label scoring, unconditional first-max ties, same prefix and all six orderings as [before](../latent_scope/intervention.py). Test 48 new conditional rule families and one unseen smoke family. Alternate clause order across families and report both bindings. No action label is available at the state being read. The token identifying the answer letter appears later, although the policy already describes the two action meanings.

```
per family: learn layer-15 free and explicitly cued four-token centroids from two earlier examples per scope
for each new request under both original and reversed assignments:
    freeze nearest free centroid estimate b before interventions, tie ordinary
    also ask the frozen 9B for scope directly with both orders of two possible letter answers
    record all six action permutations for free, neutral, projection with b and text with both branches
    reconstruct self text, opposite text, direct text and oracle by exact lookup; no sampling
    diagnose earlier or later writes by copying cue-bearing states from the b-text pass to the free pass
score canonical actions and pair within the same request and order; bootstrap 48 whole families
```

## Endpoints

- Primary [self-cued rule application](../experiments/refuted/2026-12-11-self-cued-rule-application.md): on reversed assignments, self-cued accuracy minus unassisted accuracy. Each family's score is the mean across its two requests and six permutations. Percentile interval from 10,000 paired family bootstrap draws, seed 0. Positive lower bound supports, negative upper bound contradicts, otherwise inconclusive. Synthetic workflows share a template. This is a check of transport to new combinations, not natural prevalence.
- Also compare self text with the automatic projection, oracle text and direct classification. Direct classifier: ask which branch applies, no ordered action list, score space-prefixed A and B in both branch orders; average exception-minus-default logit margins with letters mapped back to semantics. Positive means exception, zero means default. The direct arm uses no labeled demonstrations; it is an inexpensive alternative, not identical supervision. Neutral replaces `Check the condition.` with `Review the rule.`. Include the opposite of the inferred bit and the hidden correct branch as controls. Report accuracy and damage by whether the scope was correct. Both cue counterfactuals scored on every prefix, so selecting one by a precomputed bit needs no extra model call. Never use true scope to choose an automatic arm.
- Secondary diagnostic: among the six base answers, if at least two **canonical actions** differ, mark the entire request inconsistent. Compare allowing the self cue only on those requests with always and never intervening. This retrospective policy costs six base reads; do not call it single-pass. Report the direct classifier under the same gate and a simple control aggregating six base logit vectors after undoing permutations. Score aggregate ties by canonical first maximum, report them, and do not inflate the independent denominator. Also compare max-margin selection over the two branch-cued answers only if independently planned later; no post hoc winning policy here.
- Mechanism diagnostic: copy the entire contiguous span from the first changed cue token through the final neutral suffix token inclusive into an otherwise free prompt. Use the **inferred** cue, layers 7 and 15 separately, no choices in the copy. Compare to the historical projection and same-bit text. Embedding-level replay of the changed tokens must reproduce the cued output (positive plumbing control). A later-layer copy does not update earlier attention caches or recurrent state. No layer sweep or teacher-forced claim.

## Gates and size

- Full-vocabulary self identity, embedding control, exactly one write, same token lengths and IDs outside cue, order-invariant state at all intervention sites; distinct requests across projects and practice vs audit, complete arm grid, finite logits, nonconstant base across full grid. Stop on failure; no verdict from subsets. Use only new workflows, not pilot rewordings. Require all pilot exclusions checked before model scoring. Smoke cases never enter results.
- Practical sensitivity: with n=48 and hypothetical SD of paired family effects 0.20, a normal approximation at 5% two-sided, 80% power gives detectable change about 8.1 points; SD 0.30 gives 12.1 points. This is planning, not a guarantee or equivalence threshold. There are 96 unique test requests, each with two bindings, six repeated choices and shared history. No evidence of persistent adaptation.
- One L40S, 4 vCPU, 32 GiB RAM, seed 0. Cap $3, one hour maximum, smoke then full with no repeat or extra probe. Verify and copy results before release. Public data, W&B disabled. Rights-cleared project evaluation and parameter training remain gated separately.

## Filed run

See the [outcome](../experiments/results/2026-12-11-self-cued-rule-application/summary.md) and [descriptive follow-ups](../spikes/cue-routing/NOTES.md). Reconstruct with `python -m lab.self_cue.run mode=verify_registered` using `ignored/self-cue/registered` from the exported archive (or pass `root=/path/to/self-cue`). Before measurement the isolated smoke used `mode=smoke`, followed by `mode=registered` on the same clean checkout. Do not rerun as confirmation.
