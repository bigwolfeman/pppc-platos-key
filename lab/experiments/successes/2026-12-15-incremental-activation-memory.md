# Experiment: Incremental activation memory

Status: success

Date proposed: 2026-12-15 UTC
Owner: PPPC home · compact streaming writer

## Question

Does a frozen activation reader improve as 64 sequential practice worlds arrive, compared with stopping after 16, when the writer keeps sufficient statistics but no examples?

## Hypothesis

The [numeric planner](../successes/2026-12-15-farm-proposal-construction.md) improved with more training data. The [contextual fork readout](../refuted/2026-12-15-activation-guided-farm-decisions.md) could also benefit, but a fixed-depth linear branch might acquire crop preferences rapidly and then plateau. Exact accumulation of old constraints does not guarantee retention of old decisions.

## Predictions

Main prediction: mean d5 executed relative score rises between the 16-world and 64-world contextual checkpoints, paired task interval above zero.

Other predictions: on d5 the final cumulative state beats fitting only the last 16 worlds; the 64-world improvement over 16 worlds is positive on the disjoint d3 test as well.

If supported, measure longer streams with changing rules. If not, separate representational limitations from interference by tracking early practice decisions and a recent-only control. If inconclusive, prioritize improving the action representation before scaling the same cohort. Algebraic replay is a gate, not a positive finding.

## Method

```
reuse the locked frozen features of the activation intervention experiment, without opening test rewards
at each practice decision accumulate verified unequal-return outer products into one state, never retain rows
save the writer after 16 worlds; resume it in another process with no first-block records supplied
issue weight-only snapshots at 4, 8, 16, 32, 48, 64 worlds; also train on only the last 16 worlds
seal choices for the same 192 audit worlds from all snapshots before any holdout grading
compare to the batch solution, previous checkpoint, and recent-only; record both gains and regressions
```

[Execution and restart gates](../../stream_voice/PROTOCOL.md). This is a second analysis on the same cohort, not independent replication. Locked during model acquisition and before any trial feature or audit outcome was opened. No extra simulator service or GPU. Nonstationarity, retention over months, and cross-encoder portability are not established here.

## Results

[Curve, receipts and checkpoints](../results/2026-12-15-incremental-activation-memory/summary.md). Relative score increased from 0.73123 after 16 to 0.74258 after 64 on d5; the final memory also beat training only on the last 16 (+0.00555 [0.00070, 0.01082], 23 better, 13 worse). On d3 the 64 versus 16 comparison was +0.00812 [−0.01012, 0.02693], inconclusive. Final scores reproduced the independent batch solution within 8.46×10⁻¹³ and all 192 selected schedules matched exactly on captured activations.

## Verdict

supported: all 64 versus the first 16 gave +0.01135 mean paired d5 relative score [0.00237, 0.01967], 38 better, 12 worse and 78 tied. Reference successes nonetheless fell from 15/128 to 13/128; there is no claim of monotonic improvement or superiority to simpler numerical policies.

## Updated hypothesis

The streaming update reproduces the cumulative linear optimum without keeping examples. That does not guarantee preservation of individual decisions. Use separate admission tests for regressions, and test real changes in the verification rule and task distribution before claiming robust long-run retention.
