# Experiment: Stronger donor state transplant

Status: planned

Date proposed: 2026-12-10
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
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

## Related

- [docs/reference/papers/steering-and-probe-transfer.md](../../../docs/reference/papers/steering-and-probe-transfer.md) (TransLatent)
- [Stronger reader evidence transfer](2026-12-10-stronger-reader-evidence-transfer.md)
