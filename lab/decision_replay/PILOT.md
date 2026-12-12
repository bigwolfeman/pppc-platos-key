# PPPC home pilot · 11 December 2026

**Keep the rule history. Limit what you show the model before limiting what you save.** A frozen Qwen3.5-9B got 18/24 ordinary decisions right with one automatically retrieved project rule, compared with 9/24 without memory. Restricting the underlying store to four rules per project dropped the score to 12–14/24 depending on the selector. Replay-based selection did not establish an advantage over recency.

## What was measured

Cedar and Slate are synthetic software projects with opposite conventions. Each of 12 workflows presents the same request and three actions in both projects. A checker applies the chosen action to a virtual state. The agent starts each decision with a fresh context. We supplied trusted rules, including exceptions and announced replacements. The system did **not** extract lessons from transcripts, write patches, train weights or discover a rule change independently.

| Context | Ordinary | Both projects correct for the same ordinary task | Exception | Ordinary prompt tokens, total |
|---|---:|---:|---:|---:|
| No memory | 9/24 | 0/12 | 8/24 | 2,446 |
| Last available rule | 11/24 | 1/12 | 9/24 | 2,806 |
| Retrieved incident text | 18/24 | 6/12 | 6/24 | 2,812 |
| One retrieved rule | **18/24** | **7/12** | **18/24** | 2,808 |
| All current rules | 20/24 | 8/12 | 18/24 | 8,038 |
| Correct rule supplied directly | 17/24 | 7/12 | 18/24 | 2,824 |
| Opposite project's rule | 3/24 | 0/12 | 17/24 | 2,824 |

**E1 · supported.** Retrieving one rule fixed 10 choices and broke one vs no memory: +37.5 percentage points, 95% paired family bootstrap [+16.7, +58.3]. All six errors with automatic retrieval happened with the right rule present. Supplying every rule cost 2.86 times as many ordinary prompt tokens and gained four choices but lost two vs retrieving one. That gap is inconclusive. The two projects share the same exception clauses, which helps explain why even the opposite project's rule often worked on exceptions. Raw incident text did not necessarily contain those clauses; this is not a format-only comparison.

**Reversal check.** With six rules changed per project, updating the ledger got 8/12 changed decisions right vs 1/12 with stale rules (eight fixed, one broken). Both got the same 10/12 unchanged decisions right. This tests retirement after explicit feedback, not automatic drift detection.

## What happened when space was scarce?

We selected four of twelve rules per project, holding the reader fixed. The replay selector compared two past ordinary requests per rule with and without that rule. No future outcomes entered the ranking.

| Selector | Ordinary | Exceptions | Ordinary: correct rule if stored, otherwise no context |
|---|---:|---:|---:|
| Most recent | 12/24 | 11/24 | 11/24 |
| Credible random | 13/24 | 10/24 | 13/24 |
| Most surprising verified action | 14/24 | 12/24 | 14/24 |
| Replay benefit | 13/24 | 11/24 | 13/24 |

**E2 · can't tell.** Replay fixed three and broke two vs recency: +4.2 points [−16.7, +29.2]. The two banks shared five of eight slots. Perfect addressing made no difference to replay's ordinary choices. Only five choices distinguished replay from recency; do not select a winning algorithm on this result.

**Why exception coverage matters.** Under perfect addressing, replay ranked strictly above 70.6% of all possible four-rule bank pairs on ordinary decisions but only 8.9% on exceptions. These are exact comparisons on the same observed tasks, not independent replications or probabilities of generalization. Both rules that hurt during practice helped on a later exception. For example, Slate's plugin rule hurt on routine registration but helped for an offline editor bundle. This is exploratory: the practice requests had no exception cases.

## Decision and resources

Retain a versioned external ledger. Use one retrieved rule as the cheap baseline and the whole current instruction set as the accuracy comparator. Next qualify independent chronological coding streams and test whether including exceptions in practice helps at equal replay cost. Do not deploy learned updates or use the pilot tasks as new confirmation data.

One L40S ran 210.956 seconds (0.0586 GPU-hours) at $2.340064/hour, about **$0.14** by rate, not a settled invoice. The model download dominated. E1 and E2 scored new prompts in 8.13 and 2.11 seconds respectively. VM deletion confirmed; outputs checked by SHA-256, then reconstructed off GPU. Source `9f9f690` on `pppc/home-decision-replay`. The 432 E1 and 720 E2 rows overlap; E2 reuses all 432 E1 controls. The primary denominator is 24 choices across 12 synthetic families, not the row count.

Repository records: [E1](../experiments/successes/2026-12-11-project-decision-transfer.md), [E2](../experiments/refuted/2026-12-11-counterfactual-write-selection.md), [reproduction](../experiments/results/2026-12-11-project-decision-transfer/reproduction.md), [unfunded follow-up](../experiments/planned/2026-12-11-exception-aware-replay.md).
