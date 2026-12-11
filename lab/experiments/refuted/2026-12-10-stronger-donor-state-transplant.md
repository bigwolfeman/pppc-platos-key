# Experiment: Stronger donor state transplant

Status: refuted

Date proposed: 2026-12-10
Date run: 2026-12-11
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
Artifacts: [results/2026-12-10-stronger-donor-state-transplant](../results/2026-12-10-stronger-donor-state-transplant/)
Task: `task=transplant_loss` ([src/platokey/evals/transplant_loss.py](../../../src/platokey/evals/transplant_loss.py))

## Question

If the host's residual states over a text are replaced by a stronger model's translated states, can the host predict the text BETTER than it does with its own states? This is the cheapest test of the PPPC v2 premise that a strong writer can do the computing and a frozen host can use the result.

## Hypothesis

At some early-to-middle host layer, translated Qwen3.6-27B states carry more useful prediction than the host's own states, because the 27B models text better and the shared frame carries whole state sequences (TransLatent: 89.9% of the loss gap recovered on Qwen3.5-9B with weaker or similar donors). The host's upper layers read the frame coordinates, not where they came from.

## Predictions

Main prediction (only this one answers the Question):

- At the best host depth, host NLL with `27B:rotation` states is BELOW native host NLL on held-out web text (paired interval of transplant minus native lies below 0). Fixed anchor: native NLL (recovery 1.0).

Other predictions (at most two):

- Recovery falls as host depth rises past one half (shape), because later layers hold more host-specific computation.
- `pooled:rotation` (mean of several donors' translated states) recovers more than the best single donor (paired interval above 0), as in TransLatent (93.5% vs 89.9%).

If supported, we do: the strong-writer premise holds at the format level. Run the stronger-reader experiment at that layer as the first priority, and test a strong-model "latent note" (compressed donor states) next.

If not supported, we do: transplanted states are at best a copy of what the host computes itself. The stronger-reader experiment still runs, because evidence transfer can help where the host's own reading fails even if average loss does not improve, but the expected win moves to the text-note arm.

Gates (the run is broken if one fails; gates are not predictions):

- `self` (host's own states written back) equals `native` to within 1e-3 nats per token.
- `_:mean` (positions erased to the mean state) is worse than native: the erasure floor exists.
- `random_rotation` recovery is near 0 or negative.

## Method

```
domains: 48 held-out documents each of web (FineWeb-Edu), code (codeparrot), agent trajectories (SWE-agent)
for host depth fh in (0.125, 0.25, 0.375, 0.5, 0.625), donor at the same relative depth:
    P = aligned positions (same end character), skip the first 8 host tokens
    native  = host NLL
    mean    = state_lh[P] := mean host state                (floor)
    self    = state_lh[P] := host's own states             (gate)
    k       = state_lh[P] := map_k(donor state_ld[P])       for k in rotation, ridge, random_rotation, per donor
    pooled  = mean of rotation-mapped states of all donors at positions every donor shares
    NLL scored on host tokens after the first patched position, identical tokens for every arm
recovery = (L_mean - L_arm) / (L_mean - L_native);  report raw L_arm - L_native with paired intervals
```

- Main donor Qwen3.6-27B. Pooled run: `models=qwen_9b_multi_donor`.
- Report per domain and per depth, with GatedDeltaNet vs attention layer types marked. Report the fraction of host positions patched.
- Throw at the wall (probe bank): write at two adjacent layers at once; write only every k-th position; write only the last 25% of the sequence; mix alpha*donor + (1-alpha)*host for alpha in (0.25, 0.5, 0.75).

## Results

**Correction (2026-12-11): the held-out interpretation is withdrawn.** The Method above describes the intended split. The loader took the first eligible documents, then shuffled them. With deterministic streams, the first 48 documents were among the 125 web, 64 code and 64 agent anchors for their respective domains. A [synthetic reproduction](../../../tests/unit/test_document_split.py) found overlap on 48 of 48 documents in each domain. The original artifacts lack document identifiers, so the historical overlap cannot be counted directly. The [fix](../../../.agents/notes/implemented/bug-fix/2026-12-11-document-holdouts.md) applies only to future runs. The measurements below describe the sampled texts, not generalization.

Run: `python scripts/run.py task=transplant_loss models=qwen_9b_from_27b` on 2 x H100 (host Qwen3.5-9B on one GPU, donor Qwen3.6-27B on the other), 48 documents per domain, donor depth = host depth (host layers 3, 7, 11, 15, 19 = depths 0.125 to 0.625; all five are full-attention layers). Run time 406 s. Data: [results/2026-12-10-stronger-donor-state-transplant/](../results/2026-12-10-stronger-donor-state-transplant/).

The listed numerical gates held: `self` equals `native` to 0.000000 nats on all 8 gate documents per domain and depth; the mean-state floor is far worse than native (8.8 to 14.7 nats against 1.0 to 3.0); `random_rotation` recovery is 0.00 to 0.24 (near zero, never above the fitted maps). 97.9 to 99.6 percent of host positions were patched.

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

## Verdict

can't tell. At the best web depth (host layer 15, depth 0.5), `27B:rotation` NLL minus native is +0.016 nats per token (interval +0.00 to +0.03, n = 48 documents; recovery 0.998). Every other depth is worse (+0.04 to +0.13). These numbers do not test the main prediction on unseen documents. The original “not supported” verdict is withdrawn.

## Updated hypothesis

On this sample, translated 27B states are a near-copy of what the host computes itself on web (recovery 0.995 to 0.998 at layers 3, 11, 15) and on code (0.99), not an improvement. Recovery drops as host depth rises past one half on web (L15 +0.016, L19 +0.133), as the shape prediction said, but the curve is not monotone (L7 is worse than L3 and L11 for rotation).

One result goes the other way and was not predicted: on agent trajectories (SWE-agent), 27B states give LOWER loss than the host's own at four of five depths with rotation (L11: -0.755 nats [-0.83, -0.70]; L3 -0.241; L7 -0.276; L15 -0.318) and with ridge at L3, L7, L11, L19. Rotation and ridge disagree at L15 (ridge +0.384, rotation -0.318) and L19 (rotation +0.481, ridge -0.246), so the effect depends on the map family. This is a post-hoc observation. It is not a verdict on anything, and it was not written down as a prediction before the run. The host's own NLL on this text is high (3.02), so a likely reason is that the 9B reads long tool-output transcripts poorly and the 27B reads them better. That reason is a guess.

Next test, if funded: [held-out web and agent transplant](../../decision_replay/DESIGN.md#test-order-and-stopping-decisions) with fresh predictions, disjoint documents and one trajectory per issue. The agent result above could also reflect overlap with fitting data.

## Related

- [docs/reference/papers/steering-and-probe-transfer.md](../../../docs/reference/papers/steering-and-probe-transfer.md) (TransLatent)
- [Stronger reader evidence transfer](2026-12-10-stronger-reader-evidence-transfer.md)
