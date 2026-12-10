# Experiment: Frame transfer on hybrid host

Status: planned

Date proposed: 2026-12-10
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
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

## Related

- [docs/reference/papers/platos-key-blog.md](../../../docs/reference/papers/platos-key-blog.md)
- [Agent Note: PPPC v2](../../../.agents/notes/proposed/architecture/2026-12-10-pppc-v2-writer-format-reader.md)
