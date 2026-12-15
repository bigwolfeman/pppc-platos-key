# No examples in the checkpoint

[Experiment](../experiments/planned/2026-12-15-incremental-activation-memory.md). Shared frozen [source study](../farm_voice/PROTOCOL.md), seed, public tasks, official scores and exclusions. No additional GPU, no additional held-out rollouts. CPU only. Freeze every checkpoint decision before `farm_voice.offline grade`. Keep layer 15 last-token for every step regardless of other outcomes. Actions score independently; max, first alphabetic tie. Disjoint smoke checks precede trial; independent examples test the storage contract.

```
for each verified event with feature matrix X and returns u:
    for i < j with u_i != u_j, d = X_j - X_i:
        add d d^T to A, d sign(u_j - u_i) to b, increment n
when publishing, solve (A + trace(A)/n I) w = b (empty or zero information gives zero)
serialize only w and identity/shape/count metadata for reading; retain A,b,n for future training
restart writer at 16 tasks with the same encoder fingerprint and only later verified events
score each frozen held-out candidate from w and its own current feature
```

The scale is exactly the mean squared training difference norm in the original ridge fit. Compare final actions exactly and real scores to the independent batch solution (max absolute score difference below 1e-5). The 4096-wide writer carries 128 MiB for A alone in FP64, plus b; the reader only 32 KiB of coefficients. This is not a claim the moments provide differential privacy or prevent inference of examples. The caller is responsible for independent veracity checks, clocks, duplicate handling and identity. A model version change must invalidate the state. Old and new weights are independent objects.

Use the supplied chronological practice order, aggregating all the designated forks of one practice task before incrementing its world counter. From a clean process take the first 16 worlds with publications at 4, 8 and 16. Restore writer in another invocation and add worlds 17–64 with publications at 32, 48 and 64. Build a control from worlds 49–64 only. The harness may keep archived features for replay and verification, never required by the serving payload or recommencing writer. Separate reader process. Use the original unaltered 192 decisions at the same as-of test; no selection of checkpoints or other fits based on test results. Count d3 and d5 by checkpoint, absolute reference success and profit, paired gains and losses versus 16 and last-only 16. Primary d5 score difference, paired percentile 95% over 10,000 task draws sorted task id, default_rng seed 0 restarted per difficulty. Above zero supports, below zero contrary, otherwise inconclusive. Descriptive forgetting diagnostic only: for the first 16 practice worlds measure how many of those already achieving the best available profit after their block lose that status at 64, and how many acquire it. These are in-sample training choices, not independent retention tasks. Aggregate across original forks, including reward ties as successes when maximal. Do not confuse continued optimization of a stationary objective with solving catastrophic forgetting.
