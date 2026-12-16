# Does sign-independent energy improve the reader?

The mixed kernel achieved the highest observed mean, but did not clearly beat the centered linear control. Pure quadratic scoring changed many decisions without a clear net gain. This is a separate prediction on the same 512 outcomes, **not** independent evidence for the active selector or a demonstration of recurrence. It was locked during the GPU job before acquiring or evaluating any trial feedback.

[Registered test](../../refuted/2026-12-16-even-activation-readout.md) · [choices](choices.json) · [results](result.json) · [shared data, cost and controls](../2026-12-16-normalized-early-acquisition/summary.md). The `raw` reader exactly reproduces the 512 uniform Qwen picks. `linear`, `even`, and `mix` use the same centered, unit-normalized inputs and respectively dot product, its square, and their equal-weight mean. The second-order scoring term is a signed sum of squared projections on at most 16 directions. It costs up to 16 × 4096 FP64 coefficients (512 KiB excluding center, eigenvalues and linear term) versus one 32 KiB raw vector. No per-example lookups during evaluation. Intervals resample complete streams. No extra simulation calls or rental. Choice seal `76d05e50ec39f39327ad7631077b6ac1d0c541d502c28a00d1989bbb83d53f6b`. Raw state in the shared archive, `trial/even/fit/parameters.npz`. Replay `lab.even_voice.run.summarize` on `choices.json` and the decompressed active-voice `rows.json.gz` in order.

| Method | Mean relative score | Mean profit | Best /512 | Reference /512 |
|---|---:|---:|---:|---:|
| even | 0.65335 | 2275.70 | 56 | 28 |
| linear | 0.65365 | 2276.29 | 61 | 26 |
| mix | 0.66106 | 2304.75 | 73 | 29 |
| raw | 0.65353 | 2276.24 | 61 | 23 |

| Difference | Mean [95% interval] | Better / worse / tied |
|---|---:|---:|
| even-linear | -0.00030 [-0.01266, +0.01216] | 247/231/34 |
| linear-raw | +0.00011 [-0.00401, +0.00445] | 29/35/448 |
| mix-linear | +0.00742 [-0.00018, +0.01538] | 101/80/331 |
| mix-raw | +0.00753 [-0.00111, +0.01702] | 105/84/323 |
