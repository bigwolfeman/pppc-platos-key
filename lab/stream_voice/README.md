# PPPC local reader · test entry point

Start with [running the demos and understanding the deployment boundary](STORE.md). This is an experimental **candidate ranker**, not a general chat model, monitor, automatic patcher or production deployment. `Memory` and `GapMemory` learn from verified outcomes on alternatives in the *same* situation. Each update retains fixed-size statistics, not a library of prompts. A caller supplies the frozen encoder, features, verification, ordered delivery and admission tests. Same objective, encoding and score units are mandatory within a store.

```bash
python -m lab.stream_voice.demo    # isolated temporary store, promotion and rollback
python -m lab.stream_voice.replay  # local 4/16/64 snapshots and two captured public examples
```

## Evidence trail

1. [Correcting the strongest numerical planner](../experiments/refuted/2026-12-15-correcting-a-strong-planner.md). Inconclusive. Masking practice rewards under a fallback discarded most contrasts. The overwritten slot was never uniquely best on the audit, so no loss was possible with the unchanged fallback.
2. [Single intervention from a frozen 9B](../experiments/refuted/2026-12-15-activation-guided-farm-decisions.md). Contextual layer 15 lost to action-only learning on harder tasks, though both beat the prior. A raw-number nonlinear policy is a serious competitor.
3. [Incremental activation memory](../experiments/successes/2026-12-15-incremental-activation-memory.md). After a writer restart, the detached vector reproduced all 192 batch choices. From 16 to 64 practice farms average d5 return rose, but 12/128 profits regressed. [Batched updates and rollback](../spikes/batched-preferences/NOTES.md) preserved the registered decisions. Retaining old constraints does not preserve every old choice.
4. [Sparse feedback](../experiments/successes/2026-12-15-one-verified-alternative.md). On new tasks, a random verified rival taught a more profitable policy than the runner-up. The numerical gap arm did better still, a secondary finding. No direct comparison between these separate cohorts. One logged result alone needs deliberate randomization and an appropriate estimator, not a fabricated contrast.
5. [Next independent test](../experiments/planned/2026-12-15-cross-domain-credit-transfer.md). Before generalizing to a personal assistant, check whether factual context improves decisions after a second stream. A near-perfect identity preference in a narrow domain is not sufficient.

The two activation experiments used unmodified SelfImprove-Bench Farm execution on custom schedules, not an official RSI protocol. One frozen Qwen3.5-9B on one L40S per study. Approximate cost from running intervals $0.31 + $0.26; VM archive hashes in the result directories. No parent updates. No inference on private projects, no online service installed, no hardware test on a Spark. Per-candidate hidden extraction is a real inference cost, not a free extra token. For a live candidate test with the exact cached model see [the Farm adapter instructions](STORE.md#farm-test-adapter).
