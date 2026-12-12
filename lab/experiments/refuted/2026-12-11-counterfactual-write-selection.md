# Experiment: Counterfactual write selection

Status: refuted

Date proposed: 2026-12-11
Owner: home learning handoff
Date run: 2026-12-11 (America/Chicago)
Artifacts: [selection, flips and bank reference](../results/2026-12-11-counterfactual-write-selection/summary.md)

## Question

Does measured benefit on historical decision replays choose a better bounded lesson bank than recency?

## Hypothesis

A verified correction is useful only if it changes subsequent behavior. Past rescues minus regressions should identify useful rules more often than a clock does.

## Predictions

Main prediction: at equal lesson capacity, replay-selected lessons give more correct ordinary first audit decisions than most-recent lessons, with a paired family interval above zero.

Other prediction: replay selection beats uniformly sampled credible lessons.

If supported, test the selection rule in a new stream with real costs. If not, keep the simpler baseline and check whether replay had any discriminating information. If inconclusive, repeat on independent projects with more separate past examples.

## Method

```
use the same fixed history, host, seed, choices and checker as Project decision transfer
before audit, compare each past replay item with its scoped note vs without it
rank records by mean paired correctness lift, ties resolved by recency
keep four per project; compare most recent, seeded random and surprise × credibility
read one by the same lexical rule from each bank; do not use audit scores to update
pair by item on the entire first ordinary audit; resample whole families, 95% interval
```

Surprise is negative log probability of the verified action under no-memory label scoring, averaged over earlier replay cases. Credibility is binary in this controlled test: only adjudicated records are eligible. This is a controlled special case, not a full utility model. Match slots, text format, history, read and inference budget; reuse paired past scores for all selectors and report their acquisition cost separately. Record selected IDs, ties, overlap, rescues, regressions, and exception harm. Gates: distinct replay vs audit prefixes, no access to future checks, equal capacity, complete grid. Banks compete across families so the family interval is conditional on the realized bank; it does not estimate variation over new banks. See [test register](../../decision_replay/DESIGN.md).

### Method amendment 2026-12-11 · before registered outcomes

The main comparison still uses lexical reads, four slots per project, seed 0. Add the following **diagnostics** to distinguish writing from finding, following independent review. No new model calls. No change to Predictions or stopping rules.

```
for each frozen bank and ordinary or exception case:
    use the existing forced result if its exact scoped rule was kept, else use none
    compare ideal_uplift with ideal_recency, ideal_random and ideal_surprise
    compare each ideal read with the actual lexical read (gains and losses)
for each project, enumerate the 495 four-slot subsets of its 12 rules
    count net flips vs none using forced-minus-none outcomes for kept rules only
combine the two independent histograms (245025 bank pairs); locate the locked uplift bank
```

This isolates retention under perfect family addressing, not perfect task performance. Include every case, not just hits. The histogram is an exact finite reference for uniform random banks **under this reader on this audit**, not a significance test, a new sample or an optimization target. Use one fixed bank across ordinary and exception cases. Never use this diagnostic to tune policy or choose the reported comparison. Report ties as well as strict wins. It does not replace the registered seeded random arm or imply independent outcomes across templates.

## Results

Four rules per project. The historical probes used two examples of ordinary work per rule; none were exception drills. With a supplied note they scored 34/48 vs 20/48 (16 fixed, two broken). Those are **past** decisions, not the primary test. [All results](../results/2026-12-11-counterfactual-write-selection/result.json) include the selected IDs, scores, ties recoverable from scores and bank overlaps. See [reproduction and shared costs](../results/2026-12-11-project-decision-transfer/reproduction.md).

| Selection | Ordinary | Both twins | Exceptions | Ordinary with perfect routing | Exceptions with perfect routing |
|---|---:|---:|---:|---:|---:|
| Recent four | 12/24 | 2/12 | 11/24 | 11/24 | 11/24 |
| Credible random | 13/24 | 3/12 | 10/24 | 13/24 | 10/24 |
| Surprise | 14/24 | 3/12 | 12/24 | 14/24 | 11/24 |
| Replay uplift | 13/24 | 3/12 | 11/24 | 13/24 | 10/24 |

On ordinary work, replay fixed three and broke two vs recency; fixed two and broke two vs random; fixed one and broke two vs surprise. The extra correct choice for surprise does not establish a winner. On exceptions, replay and recency traded one win each. The unbounded lexical policy from [E1](../successes/2026-12-11-project-decision-transfer.md) had 18/24 in each group. A four-slot constraint is artificial here: retaining all twelve does not require showing all twelve.

**Diagnostic, not another trial:** perfect routing within the replay bank left ordinary accuracy at 13/24, with no flips. Versus perfectly routed recency, the difference was +8.3 points [−12.5, +33.3]. Conditional on these observed choices, replay beat 173,015 of 245,025 possible bank pairs (70.6%) on ordinary work, tied 45,930 and lost to 26,080. On exceptions it beat only 21,750 (8.9%), tied 44,250 and lost to 179,025. This compares to all equally weighted four-of-twelve subsets per project, not 245,025 independent samples. No benchmark answer was used to choose a bank.

**Post hoc:** both rules with negative estimated uplift during practice (`Cedar/schema_source`, `Slate/plugin_registry`) rescued an exception under forced routing. The latter also broke an ordinary decision. This is a reason to test separating the default from the exception, not proof of that idea. Scores were coarse: two rules at +1, twelve at +0.5, eight at 0, two at −0.5. Recency broke ties and shared 5/8 slots with replay. Four unassisted and one forced historical choice had ties for highest logit, resolved by first maximum per implementation. No primary ordinary comparison had top ties. Bank membership is potentially sensitive to order and precision.

E1 passed its gate (forced 17/24 vs 9/24 unaided and 3/24 wrong twin). All 720 rows verified; the 432 shared rows are exact copies, not new evidence. E2 added 106 unique prefixes (11,734 tokens, including 96 historical reads totaling 10,512 tokens). Scoring took 2.11 seconds, invocation 12.42 seconds. Each project kept four of its twelve rules; the banks have equal slot counts, not equal exact token costs. The runner scored all policies together, so no per-arm energy or marginal inference price is inferred.

## Verdict

can't tell. Replay vs recency: 13/24 vs 12/24, +4.2 percentage points, paired 95% family bootstrap [−16.7, +29.2]. The secondary random comparison was 13/24 vs 13/24 [−16.7, +16.7 points]. There are 12 families and only five discordant choices in the primary contrast; non-significance is not equivalence.

## Updated hypothesis

Ordinary replay may systematically undervalue conditional overrides. Keep all valid rules in cheap storage and prioritize what to show, not what to erase. No paid expansion is implied. The [next planned test](../planned/2026-12-11-exception-aware-replay.md) asks whether diverse probes help on fresh independent rules under the same write budget.
