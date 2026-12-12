# Can a model cue itself? · Frozen Qwen3.5-9B

**The model often knew which rule applied, but acting on its own estimate every time was unreliable.** Under reversed rules, an automatic cue gained 85 correct choices and lost 58. Using it only when the original choices disagreed across orderings retained all 85 gains and cut losses to 21. The strongest unassisted diagnostic was simpler: pool six sets of scores after matching letters back to actions. That solved 92/96 requests. These are synthetic classification tasks, not persistent learning or verified introspection.

## What was held fixed

48 fresh rule families, each with an ordinary situation and a closely matched exception. Each request appeared with both original and reversed action assignments. Only the rule-to-action mapping changed; the model always saw the current policy. The three options appeared in all six orders. **576 presentations per binding are just 96 requests in 48 paired families.** Reversal does not mean the model retained an old chat. The historical reference vectors came only from four other examples per family with the original mapping.

Before presenting options, we read the last four neutral states at decoder layer 15 and picked the nearest of two unassisted practice centroids. The choice was frozen before any cue outcome was available. We then replaced “Check the condition.” with “Apply the default.” or “Apply the exception.” according to that bit. Scoring both cue branches allowed exact paired evaluation, including wrong cues. A separate comparison asked the 9B for the branch directly without demonstrations, averaging margins across both label orders. Greedy first maximum throughout, not random sampling.

## Main prediction and controls

| Intervention | Original / 576 | Reversed / 576 | Reversed fixed / broken vs base | Reversed correct all six ways / 96 |
|---|---:|---:|---:|---:|
| No cue beyond baseline | 481 | 469 | 0 / 0 | 39 |
| Neutral rewording: “Review the rule.” | 534 | 513 | 50 / 6 | 65 |
| One-coordinate historical projection | 484 | 468 | 3 / 4 | 39 |
| Copy inferred cue span at layer 7 | 505 | 493 | 84 / 60 | 69 |
| Copy inferred cue span at layer 15 | 505 | 496 | 81 / 54 | 67 |
| **Hidden-state estimate → text** | **506** | **496** | **85 / 58** | **70** |
| Opposite of hidden-state estimate → text | 306 | 300 | 17 / 186 | 22 |
| Direct classification → text | 500 | 498 | 74 / 45 | 78 |
| Hidden-state cue only on disagreement | 535 | 533 | 85 / 21 | 82 |
| Direct cue only on disagreement | 515 | 505 | 74 / 38 | 82 |
| Correct branch supplied in text | 572 | 571 | 102 / 0 | 92 |

**Primary verdict: can't tell.** Always using the hidden-state estimate as text vs base on reversed rules: +4.69 percentage points, paired 95% bootstrap [−0.35, +9.90], 10,000 resamples of whole families. The same-bit text vs projection contrast was +4.86 [−0.17, +10.07]. Both intervals include zero. Do not infer equivalence. Neither was clearly better than the neutral rewording. This is not a win for automatic self-cueing.

## Why an intervention can hurt

- On the reversed mapping, the implicit estimate classified 74/96 requests correctly; the direct classifier got 80/96. The implicit estimate was correct on 38/48 ordinary and 36/48 exception requests. Where it was correct, guidance changed 354/444 to 439/444 (85 fixed, zero lost). Where it was wrong, guidance changed 115/132 to 57/132 (zero fixed, 58 lost). This split uses the evaluator's answers for diagnosis only.
- A predeclared inconsistency check asked whether all six base choices selected the same action after undoing permutations. **39/39 unanimous requests were correct** on the reversed mapping (52/53 on the original). On the remaining 57/96 reversed requests, cueing changed 235/342 to 299/342. Withholding cues on the unanimous set prevented 37 errors and cost zero gains on this binding. The gated gain vs base was +11.11 points [+6.94, +15.45]; vs always cueing +6.42 [+3.30, +10.07]. On the original mapping withholding prevented 33 losses but gave up four gains.
- Prompt wording matters. A neutral rewording alone fixed 50 and broke six on the reversed mapping. The gated method was only +3.47 points above neutral [−0.35, +7.29], an exploratory comparison. The gate requires additional inference, not a free improvement. All these diagnostic intervals are unadjusted, not independent confirmatory tests.

## Which latent change actually moved behavior?

When the inferred textual cue changed a reversed decision, copying the full **10-token span** from the inferred-cue pass at layer 7 reproduced the changed action on 142/143 presentations. Layer 15 reproduced 133/143. The one-coordinate projection on the four late suffix positions reproduced just 5/143. Original mapping: 124/127, 115/127 and 4/127 respectively. These are post hoc concordance counts, not correctness or evidence of memory. The copy uses the same request and a second forward pass: it can transport bad advice just as faithfully as good advice. These controls vary the content, span and intervention, not just dimensionality. They do not localize a unique causal circuit.

## What six readings reveal

Map A/B/C back to the actual actions before summing raw scores. A fixed additive preference for any letter then contributes equally to each action. That cancellation does not require the model to know the correct answer. It does not eliminate all content-order interactions.

- **Planned diagnostic:** the pooled baseline solved 92/96 reversed requests (44/48 ordinary, 48/48 exceptions) and 93/96 original, with one top tie in each binding. Compared to the average accuracy over individual orders, the reversed gain was +14.41 percentage points [+10.24, +18.58]. This is one consensus answer per request, not 92 requests right under every ordering. One of the 96 decisions used canonical tie-breaking. The original predictions favored C 244 times and A 122; reversed C 251 and A 104. Gold positions were balanced by construction.
- **Exploratory:** across the two balanced three-order cycles per reversed request, where each action visits every letter, 183/192 pooled choices were correct with two ties. Both cycles succeeded on 89/96 requests. Across the other 18 possible three-order subsets per request, 1,600/1,728 were right. These are overlapping subsets, not new examples. Verify one fixed cycle prospectively on fresh data before claiming a speedup.
- **Exploratory:** the two scope classifiers agreed on 60/96 reversed requests and were correct on 59 of those 60. On disagreement the direct estimate was correct on 21/36 and the hidden-state estimate on 15/36. Applying the hidden-state cue only where both agreed gave 525/576 correct, not an externally validated abstention policy.

## Limits and next test

This controlled task has short synthetic prompts, a shared template and an often easy distractor. It tests re-reading and steering, not month-to-month skill retention. A stronger demonstration would alter naming, clause order and perspective while preserving meaning, then test that predictions **also change when a fact that really matters changes**. Use independent checkers. Distinguish a model that correctly resists incidental changes from one that repeats the same error consistently.

## Reproduction and cost

Single seed 0, frozen BF16 revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, source `d23f70794455b475f3c1c71a0e7d0332ea7b8fd8`. Smoke 24 rows, main 1,152 wide rows with eight measured arms plus deterministic policy lookups. Full-vocabulary self replay, embedding-level cue restoration, single-write hooks, pre-choice invariance and exact off-machine score reconstruction passed. Independent tally confirmed the counts. No fine-tuning, private logs, second model, external judge or W&B. No tuning after seeing results.

One L40S with four vCPUs and 32 GiB host RAM. VM running to ended: 426.229 seconds (0.1184 GPU-hours), estimated $0.28 at $2.340064/hour, not a settled invoice. Main scoring took 209.37 seconds with peak allocated 18.24 GB. GPU utilization averaged about 95% over the central scoring samples and 53% across the captured log including download and setup time. Archive `ignored/experiment-artifacts/selfcue-d23f707/results.tgz` SHA-256 `9aed750ccc1a171bb14f5d56cd4280e5f901f9f7aeea235e1b5a314e1dd775df`. VM deletion confirmed.
