# Experiment: Incremental activation memory

Status: planned

Date proposed: 2026-12-15 UTC
Owner: PPPC home · compact streaming writer

## Question

Does a frozen activation reader improve as 64 sequential practice worlds arrive, compared with stopping after 16, when the writer keeps sufficient statistics but no examples?

## Hypothesis

The [numeric planner](../successes/2026-12-15-farm-proposal-construction.md) improved with more training data. The [contextual fork readout](2026-12-15-activation-guided-farm-decisions.md) could also benefit, but a fixed-depth linear branch might acquire crop preferences rapidly and then plateau. Exact accumulation of old constraints does not guarantee retention of old decisions.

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
