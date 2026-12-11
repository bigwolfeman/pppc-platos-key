Runs: `task=key_swap seed=0,1,2` (916 s for seed 0) and `task=frame_sweep` (1079 s), both `models=qwen_9b_from_27b` on 2 x H100 (Qwen3.5-9B host, frozen, Qwen3.6-27B donor). The default config was used: 8000 CounterFact facts, 125 web + 64 code + 64 agent anchor documents (6236 aligned position pairs per layer), depth grid 0.125 to 0.625 for donor and host (36 layer pairs). Data: [results/2026-12-10-frame-transfer-hybrid-host/](../results/2026-12-10-frame-transfer-hybrid-host/). The three seeds resample the swap pairs and the anchor draw; they share the same fact pool, so they measure pair-sampling spread only.

Gates held. The CPU tests and the GPU smoke test pass (writing the host's own state back changes no logit; `self` equals `native` to 0.000000 nats in the transplant run). `self_swap` is 0.40 to 0.44 at the peak layer against 0.01 to 0.02 for `random_rotation`. The known-by-both filter kept 550, 573 and 580 swap pairs (the plan's floor is 500; seed 0 is only 10 percent above it).

Swap success at the best layer pair (donor layer 31 = depth 0.5, host layer 15 = depth 0.5, a full-attention layer). Every seed picks the same pair. Difference intervals are paired bootstrap over the swap pairs:

| seed | pairs | rotation_web | ridge_web | rotation_facts | random_rotation | self_swap | rotation minus ridge | rotation minus random |
|---|---|---|---|---|---|---|---|---|
| 0 | 550 | 0.391 | 0.362 | 0.365 | 0.022 | 0.440 | +0.029 [+0.005, +0.053] | +0.369 [+0.329, +0.409] |
| 1 | 573 | 0.384 | 0.330 | 0.354 | 0.009 | 0.435 | +0.054 [+0.031, +0.077] | +0.375 [+0.335, +0.414] |
| 2 | 580 | 0.376 | 0.345 | 0.331 | 0.017 | 0.397 | +0.031 [+0.009, +0.053] | +0.359 [+0.321, +0.398] |

Rotation was at or above ridge in 31, 30 and 32 of the 36 layer pairs. The peak layer pair was chosen on the same pairs it is scored on, so the three means are optimistic by an unknown amount; the three-seed agreement on the pair is the evidence that the choice is stable. `rotation_web` minus `rotation_facts` at the peak: +0.025 [-0.005, +0.056], +0.030 [0.000, +0.059], +0.045 [+0.014, +0.076].

Best `rotation_web` success by host layer (seed 0; best over donor layers): layer 3 (0.125) 0.247; 7 (0.25) 0.367; 9 (0.31, GatedDeltaNet) 0.333; 11 (0.375) 0.373; 15 (0.5) 0.391; 19 (0.625) 0.260. The curve rises to a peak at 0.5 and falls after it. The peak sits at the end of the first half, and layer 9, the only GatedDeltaNet layer on the grid, dips below its two neighbours.

Dark memories at (31, 15), seed 0: 321 facts the 27B knows and the 9B misses with a direct prompt. Swapping the mapped 27B key in recovers 0.159 against 0.097 for the random-rotation control (difference +0.062 [+0.022, +0.106]). Seed 1: 0.142 vs 0.107 (+0.035 [-0.006, +0.076], n = 317). Seed 2: 0.139 vs 0.095 (+0.044 [+0.003, +0.085], n = 317). This is a spike-level number, not a prediction.

`frame_sweep` (held-out R² of the map on aligned positions, 6236 pairs, donor and host at the same depth): rotation 0.28 to 0.44 and ridge 0.44 to 0.62 across the eight diagonal depths (depth 0.5: rotation 0.38, ridge 0.51). Ridge fits held-out states better than rotation at every one of the 64 layer pairs, even though rotation swaps keys as well or better. `random_rotation` is -0.81. Anchor curve at depth 0.5 (rotation R² for 16, 64, 256, 1024, 4096, 16384 anchors): -0.80, -0.69, -0.48, -0.16, +0.13, +0.31, still rising at 16384 (the `n` field in the anchor-curve rows holds the held-out count, 6236, not the anchor count; the counts come from the config). PCA curve at depth 0.5 (16, 64, 256, 512, 1024 dims): 0.16, 0.25, 0.35, 0.39, 0.41. Coverage: a map fitted on web scores R² 0.53 on web, 0.08 on code and 0.06 on agent text at depth 0.5.
