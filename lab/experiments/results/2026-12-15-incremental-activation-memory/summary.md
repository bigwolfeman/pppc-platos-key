# Incremental memory with an isolated reader

After 64 practice worlds, the learned reader earned more on 38/128 hard tasks than at 16, less on 12 and the same on 78. The increase in mean relative score was statistically distinguishable from zero under the paired task resampling, **not** a monotonic rise. Best-intervention choices peaked at 32 practice worlds, and reference successes were lower at 64 than 16. No checkpoint was selected after grading. The final reader still trailed the crop-only comparator in the [shared experiment](../2026-12-15-activation-guided-farm-decisions/summary.md).

[Protocol](../../../stream_voice/PROTOCOL.md) · [practical interface](../../../stream_voice/STORE.md) · [sealed decisions](frozen.json) · [statistics](result.json) · [resume](resume-receipt.json) · [exactness check](predict-receipt.json) · [final reader](64.npz). The separately committed [source outcomes](../2026-12-15-activation-guided-farm-decisions/rows.json) cover the same decisions. This is not independent replication. Registration `662a547`, streaming implementation `b438c13`, frozen feature and offline branch `192b52d`. Same single rental and 64-world practice stream, no extra inference or paid compute. Before opening holdout outcomes, both ordinary batch and incremental choices were locked. The final incremental choice digest was `06656128be04e156c93ceac6db0e139a3ecc524e760d61108b33cdc2caab5e2c`.

Update only on verified within-event reward differences. At 16 worlds there were 587 strict pairs. A separate process loaded the sufficient statistics and observed only later events, ending at 2,325 pairs. Training state is a 4,096 × 4,096 matrix and a vector plus count and provenance (134,252,502 bytes serialized). Each reader carries a detached 4,096-value vector, 32,768 bytes before metadata or 34,540 serialized. The 9B model and activation computation remain separate costs. The writer spent 88.61 seconds on 171 observations on this CPU, roughly 0.52 s per event, with 1.27–1.37 s per cumulative publication. It is suitable for evaluation outside the decision path, not a claim of production speed. The large archived feature banks support validation, not inference-time retrieval. No action identities or examples are in the reader. Moments are not a privacy guarantee.

On the first 16 training worlds, 36/40 practice decisions attained maximal observed profit at the first publication under comparison and 36/40 after the full stream. **One previously optimal decision was lost and one acquired.** This is in-sample diagnostic replay, not a test of preservation under regime change. No claims of immunity to catastrophic forgetting or old behavior being correct indefinitely.

The adapter rebuilt all 192 test plans byte-for-byte using the recorded candidate activations and published reader. This is not a fresh GPU or DGX Spark execution. `python -m lab.stream_voice.replay` uses the included illustrative `examples.npz` and `examples.json` and 4, 16 and 64 checkpoints. The illustrations were chosen **after grading**: first d5 improvement and first d5 regression from 16 to 64 in generation order. They show actual decisions, not an unbiased sample. Use the complete tables for inference.

## Difficulty 5

| Practice worlds | Relative | Profit | Reference reached | Best available |
|---|---:|---:|---:|---:|
| 4 | 0.72596 | 2462.77 | 14/128 | 9/128 |
| 8 | 0.72708 | 2469.77 | 14/128 | 9/128 |
| 16 | 0.73123 | 2477.97 | 15/128 | 14/128 |
| 32 | 0.74291 | 2516.76 | 13/128 | 24/128 |
| 48 | 0.74518 | 2525.00 | 14/128 | 22/128 |
| 64 | 0.74258 | 2516.29 | 13/128 | 19/128 |
| Last 16 only | 0.73703 | 2496.45 | 13/128 | 16/128 |

All 64 minus first 16: +0.01135 [+0.00237, +0.01967]. 38 better, 12 worse, 78 tied.

All 64 minus last 16: +0.00555 [+0.00070, +0.01082]. 23 better, 13 worse, 92 tied.

## Difficulty 3

| Practice worlds | Relative | Profit | Reference reached | Best available |
|---|---:|---:|---:|---:|
| 4 | 0.93650 | 1049.06 | 22/64 | 27/64 |
| 8 | 0.97624 | 1092.58 | 29/64 | 41/64 |
| 16 | 0.97934 | 1096.95 | 30/64 | 43/64 |
| 32 | 0.98881 | 1107.66 | 31/64 | 46/64 |
| 48 | 0.98977 | 1108.36 | 30/64 | 46/64 |
| 64 | 0.98746 | 1104.84 | 30/64 | 44/64 |
| Last 16 only | 0.96479 | 1081.09 | 24/64 | 37/64 |

All 64 minus first 16: +0.00812 [-0.01012, +0.02693]. 11 better, 10 worse, 43 tied.

All 64 minus last 16: +0.02267 [+0.00491, +0.04282]. 11 better, 3 worse, 50 tied.
