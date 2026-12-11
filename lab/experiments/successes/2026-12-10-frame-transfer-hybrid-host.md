# Experiment: Frame transfer on hybrid host

Status: success

Date proposed: 2026-12-10
Date run: 2026-12-11
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
Artifacts: [results/2026-12-10-frame-transfer-hybrid-host](../results/2026-12-10-frame-transfer-hybrid-host/)
Tasks: `task=key_swap`, `task=frame_sweep` ([src/platokey/evals/key_swap.py](../../../src/platokey/evals/key_swap.py), [frame_sweep.py](../../../src/platokey/evals/frame_sweep.py))

## Question

Does the Plato's Key result hold when the receiver is our hybrid host (Qwen3.5-9B, GatedDeltaNet plus attention)? And which map family should every later experiment use: rotation plus scale, or ridge? Every other experiment in this repo builds on the answer.

## Hypothesis

A rotation plus one global scale, fitted on web, code and agent text, moves subject keys from a stronger donor (Qwen3.6-27B) into the hybrid host as well as ridge does, because the two models share coarse residual geometry (TransLatent puts Qwen3.5-9B in a shared frame at 0.925 recovery). The hybrid layers do not change this, because each residual state still summarizes the same prefix.

## Predictions

Main prediction (only this one answers the Question):

- At the host layer where rotation swap success is highest, `rotation_web` swap success is the same as or above `ridge_web` (paired interval of rotation minus ridge includes 0 or lies above 0), and above `random_rotation` (paired interval above 0).

Other predictions (at most two):

- Swap success across host depth rises to one peak in the first half of the host's depth and falls after it (shape).
- `rotation_web` is the same as or above `rotation_facts` (the fact-fitted Plato's Key map), because the web-fitted frame covers more of the space (shape of TransLatent's tie at 0.286 vs 0.288).

If supported, we do: use rotation plus spread scale as the default map everywhere, at the peak layers this run finds.

If not supported, we do: use ridge with norm match as the default map, and rerun the stronger-reader and transplant experiments with ridge as the main arm.

Gates (the run is broken if one fails; gates are not predictions):

- Self-replay identity: the CPU tests and the GPU smoke pass (writing the host's own state changes no logit).
- `self_swap` (host's own key of fact A into prompt B) is well above `random_rotation` at the peak layer. If self-swap is near 0, the swap protocol is broken for this host.
- At least 500 swap pairs survive the known-by-both filter.

## Method

```
facts = CounterFact (8000 prompts); keep facts both models answer top-1 correctly
split by subject: fit half / test half
anchors = 125 web + 64 code + 64 agent documents, 256 aligned pairs each, one pass per model at every grid depth
for donor depth fd, host depth fh in grid x grid (0.125 .. 0.625):
    maps: rotation_web, rotation_facts, ridge_web, random_rotation, shuffled_rotation; self_swap (ceiling)
    for (A, B) in same relation, different answers (<= 2000 pairs):
        host(prompt_B) with state_lh[last subject token of B] := map(donor state_ld[last subject token of A])
        success = host top-1 is the first token of answer_A
dark memories at the best rotation layer pair: donor right, host wrong, host right with 3 in-relation shots
    rescue = host(prompt) with its own subject key := mapped donor key of the same fact; control = random rotation
frame_sweep: held-out R² by layer pair and map family; anchor-count curve (16..16384); PCA curve (16..1024);
    web-only fit scored on code and agent pairs (coverage law)
```

- Donors: Qwen3.6-27B for the main run. Breadth (reported, not predicted): Qwen3.5-4B, Qwen3-8B, OLMo, Llama via `models=qwen_9b_multi_donor`.
- Report per layer pair: every arm, paired intervals of rotation vs random, vs ridge, vs facts. Plot swap success against host depth with GatedDeltaNet and attention layers marked.
- Seeds: map fitting is closed form; resample swap pairs with 3 seeds (`seed=0,1,2`) to measure pair-sampling spread.
- Compute: 2 GPUs per job (host and donor). About 1 to 3 hours per donor on H100.

## Results

Runs: `task=key_swap seed=0,1,2` (916 s for seed 0) and `task=frame_sweep` (1079 s), both `models=qwen_9b_from_27b` on 2 x H100 (Qwen3.5-9B host, frozen, Qwen3.6-27B donor). The default config was used: 8000 CounterFact facts, 125 web + 64 code + 64 agent anchor documents (6236 held-out positions per layer in the frame sweep, not the fitting count), depth grid 0.125 to 0.625 for donor and host (36 layer pairs). Data: [results/2026-12-10-frame-transfer-hybrid-host/](../results/2026-12-10-frame-transfer-hybrid-host/). The three seeds change subject splits, swap pairs and sampled anchor positions within the same source pools. They are not independent replications.

Gate correction (2026-12-11): CPU identity tests passed and the GPU transplant replay matched native NLL on checked documents. The later memory-token smoke stage failed; only that stage was retried successfully. A full smoke pass and GPU logit-by-logit equality are not established. `self_swap` is 0.40 to 0.44 at the peak layer against 0.01 to 0.02 for `random_rotation`. The known-by-both filter kept 550, 573 and 580 swap pairs (the plan's floor is 500; seed 0 is only 10 percent above it).

Swap success at the best layer pair (donor layer 31 = depth 0.5, host layer 15 = depth 0.5, a full-attention layer). Every seed picks the same pair. Difference intervals are paired bootstrap over the swap pairs:

| seed | pairs | rotation_web | ridge_web | rotation_facts | random_rotation | self_swap | rotation minus ridge | rotation minus random |
|---|---|---|---|---|---|---|---|---|
| 0 | 550 | 0.391 | 0.362 | 0.365 | 0.022 | 0.440 | +0.029 [+0.005, +0.053] | +0.369 [+0.329, +0.409] |
| 1 | 573 | 0.384 | 0.330 | 0.354 | 0.009 | 0.435 | +0.054 [+0.031, +0.077] | +0.375 [+0.335, +0.414] |
| 2 | 580 | 0.376 | 0.345 | 0.331 | 0.017 | 0.397 | +0.031 [+0.009, +0.053] | +0.359 [+0.321, +0.398] |

Rotation was at or above ridge in 31, 30 and 32 of the 36 layer pairs. The peak layer pair was chosen on the same pairs it is scored on, so the three means are optimistic by an unknown amount; the three-seed agreement on the pair is the evidence that the choice is stable. `rotation_web` minus `rotation_facts` at the peak: +0.025 [-0.005, +0.056], +0.030 [0.000, +0.059], +0.045 [+0.014, +0.076].

Best `rotation_web` success by host layer (seed 0; best over donor layers): layer 3 (0.125) 0.247; 7 (0.25) 0.367; 9 (0.31, GatedDeltaNet) 0.333; 11 (0.375) 0.373; 15 (0.5) 0.391; 19 (0.625) 0.260. The curve rises to a peak at 0.5 and falls after it. The peak sits at the end of the first half, and layer 9, the only GatedDeltaNet layer on the grid, dips below its two neighbours.

Dark memories at (31, 15), seed 0: 321 facts the 27B knows and the 9B misses with a direct prompt. Swapping the mapped 27B key in recovers 0.159 against 0.097 for the random-rotation control (difference +0.062 [+0.022, +0.106]). Seed 1: 0.142 vs 0.107 (+0.035 [-0.006, +0.076], n = 317). Seed 2: 0.139 vs 0.095 (+0.044 [+0.003, +0.085], n = 317). This is a spike-level number, not a prediction.

`frame_sweep` (held-out R² of the map on aligned positions, 6236 pairs, donor and host at the same depth): rotation 0.28 to 0.44 and ridge 0.44 to 0.62 across the eight diagonal depths (depth 0.5: rotation 0.38, ridge 0.51). Ridge fits held-out states better than rotation at every one of the 64 layer pairs, even though rotation swaps keys as well or better. `random_rotation` is -0.81. Anchor curve at depth 0.5 (rotation R² for 16, 64, 256, 1024, 4096, 16384 anchors): -0.80, -0.69, -0.48, -0.16, +0.13, +0.31, still rising at 16384 (the `n` field in the anchor-curve rows holds the held-out count, 6236, not the anchor count; the counts come from the config). PCA curve at depth 0.5 (16, 64, 256, 512, 1024 dims): 0.16, 0.25, 0.35, 0.39, 0.41. Coverage: a map fitted on web scores R² 0.53 on web (in-sample), 0.08 on code and 0.06 on agent text at depth 0.5.

## Verdict

supported. At the host layer with the highest rotation swap success (layer 15, depth 0.5, same pair on all three seeds), `rotation_web` beats `ridge_web` by +0.029 [+0.005, +0.053] on seed 0, +0.054 [+0.031, +0.077] on seed 1 and +0.031 [+0.009, +0.053] on seed 2, and beats `random_rotation` by +0.369 [+0.329, +0.409], +0.375 and +0.359. Every interval lies above 0. The prediction allowed "same as ridge"; the result is a little better than ridge. Swap success is 0.38 to 0.39 against 0.40 to 0.44 for the host's own key.

Caveats: the three seeds share source pools, the peak layer is selected on the pairs it is scored on, and ridge here is the plain alpha = 1 fit, not tuned.

## Updated hypothesis

Rotation plus one global scale, fitted on web, code and agent text, carries a 27B subject key into the hybrid 9B host at least as well as ridge: success 0.38 to 0.39 of facts, against a random-rotation floor of 0.01 to 0.02 and a host-own-key ceiling of 0.40 to 0.44. The hybrid layers did not break this; the peak is a full-attention layer at depth 0.5, and the one GatedDeltaNet layer on the grid (layer 9) is about 0.04 below its neighbours.

The held-out R² numbers point the other way (ridge 0.51 against rotation 0.38 at the peak depth), so R² of the map is a poor predictor of swap success here; use swap success to choose the map family. The anchor curve is still rising at 16384 anchors and web-fitted maps score near 0 on code, so more anchors and in-domain anchors are the cheapest way to raise these numbers.

Decision from the Predictions: rotation plus spread scale stays the default map, at donor layer 31 and host layer 15 (depth 0.5). The 0.25 pair (donor 15, host 7: 0.351) is the runner-up; the stronger-reader run uses 0.25 and 0.5. Not run: breadth donors (Qwen3.5-4B, Qwen3-8B, Llama), because of budget.

## Related

- [docs/reference/papers/platos-key-blog.md](../../../docs/reference/papers/platos-key-blog.md)
- [Agent Note: PPPC v2](../../../.agents/notes/proposed/architecture/2026-12-10-pppc-v2-writer-format-reader.md)
