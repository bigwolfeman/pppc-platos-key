# Prediction revision and one-slot carryover

Two predictions on one controlled instrument, not an official leaderboard run. The earlier [tiny development probe](../spikes/weak-spans/NOTES.md) had a collapsed actor. New seeds, new input interface and a separate smoke. No external API. One frozen Qwen/Qwen3.5-9B BF16 (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`), seed 0, one L40S with 4 CPU, 32 GiB RAM, 60 minutes max, $2.35 ceiling, no second rental. No W&B or model weight updates. No tuning after seeing scores.

## Worlds

Use unmodified SelfImprove-Bench Farm simulator and generator `569438708d3de1989ba9cbcd0667bf79d2cc5d30` on difficulty 3, but **adapt the decision interface and evidence**, not the engine. First 8 eligible seeds starting at 51000 for smoke, 32 at 52000 for key calibration, 128 at 53000 for audit. For each independently generated farm select three distinct jointly affordable crops with positive net returns; omit only worlds without such a triple. Buy and plant one or skip per offer; automatically harvest and sell on the first mature day when possible. No other actions. Verify all eight plans for each season against independent arithmetic on CPU. No adaptation to the actor's errors. Crops, numerical structure and rules recur. Resampling approximates uncertainty over generated farms only, not environments, checkpoints or projects.

Initially show an estimated maturity equal to true duration plus an integer offset, three distinct draws from −2..2 per farm. For each crop choose dates near the real cutoff (last possible day plus two distinct offsets sampled from −2..2, one per season). The estimate persists unless overwritten. Quantities are positive and two-digit formatted. The post-episode feedback supplies measured maturity for **all** offers including skipped ones, as if independently measured on nearby plots. This is extra evidence unavailable from an aggregate score alone. It is not an answer label. All current observations and the original plan profit are available for whole-episode review. No selected method sees audit counterfactual labels. In particular an analyst with the rules and measured values could solve this directly. Include a deterministic rule comparator.

## Decisions and localization

Each offer is a fresh Qwen native chat, thinking disabled, identical instructions, fixed `Decision:` assistant prefix. Score the complete ` Plant one` and ` Skip it` spans (two tokens each) by summed causal full-vocabulary log probability. Greedy maximum, plant on a tie. Same positions and all other tokens identical in original and revised calls. Correct the maturity field in place, never append a corrective explanation. An incidental two-digit reference receives the same signed numeric change as a placebo. A misleading update moves the duration by that amount in the opposite direction, floored at 1. Store the original and updated scores, plus pre-action hidden states at zero-based layer 15. No sampling, no layer sweep.

```
1. Direct self-review: after the outcome, ask the actor where its preconceived notions were most wrong.
   Give it all three offers, decisions, measurements and total profit; force a one-slot choice A/B/C.
2. Span surprise: highest negative mean token log probability of the chosen action.
3. Uncertainty: smallest absolute difference between original summed action log probabilities.
4. Historical key: normalized similarity to the error centroid minus similarity to the success centroid.
   Fit from pre-action states and actual profitable flips in calibration only; never fit on audit.
5. Evidence revision: largest Jensen–Shannon divergence (natural logs) between the original and
   remeasured distributions, after softmax over the two summed action scores at temperature one.
```

Compare with the same JSD for placebo and misleading replays, normalized state movement (one minus cosine), an absolute numeric-change heuristic, uniform random expectation, first/last offer, and a deterministic known-rule choice with access to true duration and old decisions. First maximum at ties, report ties. Conditional on a slot, count strictly positive flips and most profitable flips (any best tied positive); otherwise neither. Actually rerunning with evidence versus blindly flipping is a separate diagnostic. Also report abstention via a separate 0/A/B/C read; free one-step nomination and short rationale on the first eight audit episodes only. These cannot change any primary. The historical key has extra supervision, review and revision have extra evidence and differ in forward cost; no claim of equal compute.

## Transfer and controls

Write all selected indices with the one corrected value per method **before** the new dates enter the inference process. Seal off-machine, restart. For each future decision measure raw and corrected inputs once; compose each policy using the corrected scores only for its selected offer, other inputs using raw scores. This is exact reuse of independent calls, not cross-query memory. Include no-write, all-write, uniform one-slot expectation, historical-best and future-best diagnostics. Future-best uses the test reward and is not a policy. Profit is signed cash, not the benchmark's relative score. Tabulate gains and losses, both immediate and later. Unchanged choices count as unchanged even if a logit changes.

## Gates

Clean implementation and fixture before GPU. Test CPU alignment, paired outcomes and no future access. Use disjoint real BF16 smoke before calibration and audit, with distinct finite scores and nonconstant aggregate actor decisions on smoke and on audit. Fail closed on malformed inputs, absent calibration classes, bad prefix identity, missing scores, or a failed simulation check. No threshold on model quality beyond these engineering checks. 128 whole audit farms, seed 0, 10,000 paired percentile bootstrap draws in ascending seed order. Strictly positive 95% lower endpoint supports, negative upper contradicts, otherwise can't tell. Nominal per comparison; no auxiliary arm controls a verdict. At family difference SD .50, rough 80% power for 12.4 percentage points; at SD 50 cash, about 12.4 units. No equivalence claim.

### Token boundary amendment 2026-12-12 · before inference

The space-prefixed digit in the diagnostic abstention arm was two tokens on the pinned tokenizer. Use ` D` for none in the **separate** abstention probe, keeping A/B/C for the primary forced review. No primary prediction changes. Full prompt construction and formatting in `decisions.py`, exact grid hashes in `lock.json`. Actor readouts prefill `Decision:`; the unconstrained final review uses native chat with no answer prefix. Smoke uses a development-only mock second date and its own calibration, excluded from both predictions. The original, corrected, wrong-direction and irrelevant replays are independent causal forward rows with identical position budgets. Activation and action scores come from the same forward. Training uses the calibration outcomes only for a within-model contrast. No claim of an aligned cross-host representation.

### Quarantine after invalid attempt · 2026-12-12

The [first trial](../spikes/revision-audit/invalid/README.md) hit the constant-action stop. Do **not** run this `lock.json` again for evidence. Source `954c3a1` is the historical measurement code. The revised runner deliberately refuses the old grid: check actor-visible prior prompt intersections, and reject a reader that becomes constant if one distinct offer is removed. Save scores and state arrays **before** checking model variation. A subsequent experiment must first qualify a discriminating reader on independent matched early/late pairs; design disjoint substantive contexts, including cross-farm future overlap, on CPU before rental. The stronger gate is a safety stop, not an accuracy prediction. These changes do not rehabilitate a failed result.
