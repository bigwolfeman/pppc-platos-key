# Stronger donor state transplant: summary

Run: `python scripts/run.py task=transplant_loss models=qwen_9b_from_27b` on 2 x H100 (host Qwen3.5-9B on one GPU, donor Qwen3.6-27B on the other), 48 potentially overlapping documents per domain, donor depth = host depth (host layers 3, 7, 11, 15, 19 = depths 0.125 to 0.625; all five are full-attention layers). Run time 406 s. Data: this folder.

Replay and floor checks (not independence): `self` equals `native` to 0.000000 nats on all 8 gate documents per domain and depth; the mean-state floor is far worse than native (8.8 to 14.7 nats against 1.0 to 3.0); `random_rotation` recovery is 0.00 to 0.24 (near zero, never above the fitted maps). 97.9 to 99.6 percent of host positions were patched.

Host NLL with 27B states minus the host's own NLL (nats per token; negative = the 27B states predict the text better than the host's own states). 95% interval in brackets. n = 48 documents per cell.

| host layer (depth) | web, rotation | web, ridge | code, rotation | agent, rotation | agent, ridge |
|---|---|---|---|---|---|
| L3 (0.125) | +0.041 [+0.03, +0.05] | +0.036 [+0.02, +0.05] | +0.060 [+0.04, +0.08] | -0.241 [-0.28, -0.21] | -0.225 [-0.26, -0.19] |
| L7 (0.25) | +0.107 [+0.09, +0.13] | +0.046 [+0.03, +0.06] | +0.220 [+0.19, +0.25] | -0.276 [-0.36, -0.19] | -0.536 [-0.59, -0.49] |
| L11 (0.375) | +0.041 [+0.03, +0.06] | +0.037 [+0.02, +0.05] | +0.102 [+0.08, +0.12] | -0.755 [-0.83, -0.70] | -0.436 [-0.47, -0.40] |
| L15 (0.5) | +0.016 [+0.00, +0.03] | +0.012 [-0.00, +0.03] | +0.072 [+0.05, +0.09] | -0.318 [-0.39, -0.26] | +0.384 [+0.35, +0.42] |
| L19 (0.625) | +0.133 [+0.10, +0.17] | +0.058 [+0.04, +0.08] | +0.309 [+0.27, +0.35] | +0.481 [+0.41, +0.54] | -0.246 [-0.32, -0.18] |

Native host NLL: web 2.10, code 0.99, agent 3.02 nats per token.

Not run (cut for budget): pooled multi-donor transplant (`models=qwen_9b_multi_donor`), which the second other-prediction needs.

Correction (2026-12-11): the original verdict is withdrawn. The document split was invalid. See the [corrected filing](../../refuted/2026-12-10-stronger-donor-state-transplant.md#results).
