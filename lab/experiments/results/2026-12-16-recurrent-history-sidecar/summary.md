# Does the sidecar need to learn its internal dynamics?

**No demonstrated advantage on this fork.** Exact [precommitted endpoint and verdict](../../refuted/2026-12-16-recurrent-history-sidecar.md), [architecture](../../../latent_dynamics/PROTOCOL.md), [frozen decisions](trial/decisions.json.gz), [audited outcomes](rows.json.gz) and [independent replay](replay.json). The precommitment calls its endpoint “relative score” and explicitly defines it as **profit change from the anchor divided by 1,000**. It is **not** the upstream relative score, which divides by reference profit. The table below includes both. All arms choose one legal intervention, not a complete autonomous plan.

| d5 model | Profit over routine, game units | Official mean score | Reference successes by seed /256 |
|---|---:|---:|---:|
| Train full rank-two recurrent model | +575.33 | 0.77985 | 42, 39, 45 |
| Same, erase history at inference | +545.42 | 0.77249 | 25, 24, 43 |
| Random frozen hidden, fit output only | +622.10 | 0.79154 | 43, 41, 49 |
| Recurrent factors + output | +636.17 | 0.79553 | 40, 47, 45 |
| Input mapping + output | +606.12 | 0.78773 | 46, 39, 46 |
| Current-state MLP only | +679.91 | 0.80989 | 44, 47, 47 |

Across 256 task-level differences after averaging three training seeds, full vs readout-only: 13 better, 150 worse, 93 tied; −46.76 [−56.32, −36.93] game units. Full vs its own reset: 61 better, 56 worse and 139 tied, +29.91 [4.36, 56.76]. Full vs MLP: 10 better, 169 worse, 77 tied, −104.58 [−119.33, −90.26]. History **affected** the trained computation but a model trained from the start without it could do better. Reset is a distribution change, not an optimal memoryless predictor. The learned MLP can use the 17 current variables, including time and resource summaries. The large seed spread, single experience stream and shift from d3 to d5 matter; bootstrap intervals cover tasks conditional on the three models. No winner was chosen by seed. No raw grade was changed on replay.

The article [How learning shapes connectivity in low-rank recurrent neural networks](https://arxiv.org/abs/2612.21961) derives a large-system posterior whose readout has a ridge form while the underlying activity can also change with adaptation strength. The present 32-unit Adam learner tests a design implication, not the theory, phase diagram, non-Gaussianity, or evidence of emergent specialized units. The comparison is on public numerical input, not Qwen. One useful positive control is to withhold a required contextual bit until only a prior event can supply it. Do not infer the effect of recurrence on such tasks from Farm alone.

The exact simulator replay of 3,604 choices used the unchanged pinned scorer and verified schedule, anchor, decision digest, seed-averaged primary and interval; no extra training. Run `python -m lab.latent_dynamics.replay` with the local upstream checkout. Preserved measured source `06a5a3d`; local original receipts in `ignored/experiment-artifacts/latent-dynamics-06a5a3d`. This audit adds missing task counts and clarifies units without replacing the registered variable.
