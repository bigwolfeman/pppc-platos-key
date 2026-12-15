# Experiment: Farm proposal construction

Status: planned

Date proposed: 2026-12-15 UTC
Owner: PPPC home · upstream transfer

## Question

Can feedback change the plans the agent produces, rather than help it recognize the same successful heuristic?

## Hypothesis

The [two-planner comparison](../refuted/2026-12-14-farm-plan-transfer.md) reached the available ceiling on harder tasks but missed 18/20 reference scores. Learning where to spend a bounded search budget could improve actual plans. A fixed arithmetic controller might already suffice.

## Predictions

Main prediction: a practice-trained proposal policy produces higher mean executed relative score on harder held-back Farm tasks than a fixed arithmetic search with the same proposal and simulation budget, with the paired task interval above zero.

Other predictions: practice beats inverted feedback at the same budget; the learned proposals reach more reference profits than the fixed search.

If supported, test a full frozen policy before and after official refinement. If not, keep arithmetic search and test tasks whose changing rules cannot be recovered by calculation alone. If inconclusive, size a fresh schedule from the number of differing scores.

## Method

```
lock fresh public practice and harder transfer seeds; exclude earlier holdouts; use the upstream generator and evaluator
keep proposal representation, legal-action masks, simulator calls, planning time and final action budget identical
compare practice-trained, inverted and frozen proposal priorities inside the same bounded search
use only visible rules for arithmetic; never read the hidden reference plan or score at decision time
exit trainer, keep only parameters, and synthesize complete daily plans without examples or retrieval
seal final executable JSON strings before grading; compare executed scores, validity, profit and reference success
```

This future fresh-schedule experiment is an adaptation, not the official RSI protocol. Lock candidate representation, optimizer, runtime, split sizes, seed count, paired resampling details and gates before any measurement. Do not spend extra game or model calls for learned arms. No launch implied.

### 2026-12-15 UTC execution lock

[Exact protocol, data allocation, controls, budget and gates](../../farm_search/PROTOCOL.md). Four trajectories each; compare fixed log priorities and neural residuals trained by verified same-state intervention on practice tasks. No changes to the main prediction. This CPU experiment tests the writer in a transparent numerical policy, not an LLM or official RSI submission.
