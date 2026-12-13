# Experiment: Banking learning localization

Status: planned

Date proposed: 2026-12-12
Owner: PPPC home · continual learning first, no inference booked

## Question

Does having the actor identify what it most needs to learn from an entire past serving episode improve future hidden-policy decisions more than selecting its most surprising action span?

## Hypothesis

A confident early mistake can be visible in hindsight even when its action was predictable at the time. Whole-episode review can use subsequent evidence to select the consequential decision. It can also rationalize a plausible but nonexistent failure. The useful measurement is later behavior, not the quality of the prose.

## Predictions

Main prediction: whole-episode selection yields higher official Banking L1 Hidden reward than action-span surprise selection under the same acting protocol and memory retrieval policy.

Other predictions: a key fitted from previous serving blocks improves Hidden over selecting the final substantive action; the whole-episode method improves Hidden over the official RAG reference.

If supported, isolate the contribution of seeing later observations and test drift in L2 and L3. If not, retain the lower-cost method only if it beats the controls without unacceptable collateral harm. If inconclusive, seek independent streams or repetitions, not a post hoc choice of windows. Never count a high hidden score as a safe improvement without reporting fully specified performance.

## Method

```
pin ServeLearnBench and validate the nine fingerprints; qualify native tool calling separately
use the unchanged official Banking L1 runner and scorer for Blind, Oracle and RAG
for each custom method start from an empty ledger, same actor and same ordered tasks
    run one serving block with frozen memory; consume only allowed records and scores
    choose one earlier decision or abstain by self-review, span surprise, past activation key or last action
    store selected public evidence; retrieve up to eight cards using the same BM25 procedure
    never update on tests; do not use task category, evaluator, window id or a correction as learner input
report official Hidden and Fully Specified scores, paired changes, cost, missing evidence and abstentions
```

[Engineering boundary and limitations](../../introspection/PROTOCOL.md). Banking L1 is one 336-serving, 178-test stream. Hidden (84 tasks) and fully specified (94) are evaluator-only groups. No action-level oracle or extra serving retries. Do not substitute a small run for a setting score. Preserve all official budgets and parameter defaults or label a separate adaptation. Compare end-to-end learning **methods**: reviewer and prefix probe have different information, compute and potential failure modes. Include a common eligibility mask for non-substantive steps, count rejected or oversized episodes, specify a fair fallback and match retrieval controls before running. Log extra usage including all review calls and teacher-forced tokens. Test-only scores cannot be used for calibration. A stream is not hundreds of independent learners.

Before running, lock model/endpoint revision and serialization, legal input view, review prompt and output parser, memory budget, selector cold start, reference implementation hashes, repeats, statistical decision rule for correlated streaming outcomes, smoke gates and cost ceiling. Establish that the actor can solve the visible task with the rules given on separate development fixtures; do not fund a full grid if the actor or tool interface collapses. This file does not authorize a run.
