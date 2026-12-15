# Experiment: Farm proposal construction

Status: success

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

## Results

[Full trial, receipts and ablations](../results/2026-12-15-farm-proposal-construction/summary.md). On 128 harder tasks the learned policy reached the reference 53 times vs 11 for fixed priorities, 42 reference gains with no losses. Mean profit rose from 2,421.29 to 3,313.59. Against inverted feedback it improved all 128 scores (+0.68069 [0.65430, 0.70822]). Against the action-only learned correction, 120 better, two worse and six ties (+0.18215 [0.16199, 0.20295]). At the training difficulty, 56/64 vs 26/64 fixed reached the reference; five scores declined.

## Verdict

supported: +0.23950 [0.21624, 0.26287] mean paired relative score on the 128 harder tasks (0.95383 vs 0.71432). 122 better, none worse, six tied. This is evidence that feedback improved the proposals in a numerical planner, not evidence for a Qwen update, a new optimal solver or official RSI performance.

## Updated hypothesis

A tiny learner can condition on operational facts when those facts are directly represented and changing one decision produces verifiable feedback about a whole trajectory. A serious competing explanation is that shallow fixed rankings were easy to beat. Test the same checkpoint against independent, resource-sensitive heuristics on new tasks, before attributing the gain to a general learning mechanism.
