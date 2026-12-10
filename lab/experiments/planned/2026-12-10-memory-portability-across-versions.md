# Experiment: Memory portability across versions

Status: planned

Date proposed: 2026-12-10
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
Task: `task=memory_portability` ([src/platokey/evals/memory_portability.py](../../../src/platokey/evals/memory_portability.py))

## Question

The owner's goal is a memory that lives for months, across model versions. Can memory tokens fitted on Qwen3.5-9B move into another host (Qwen3.5-4B, Qwen3-8B as an older version, Qwen3.6-27B) through a closed-form map of the input-embedding spaces, and still carry document-specific knowledge?

## Hypothesis

Input embeddings of models in one family share geometry up to a rotation and scale, and the vocabulary gives tens of thousands of free paired anchors. A fitted memory is a set of input-space vectors, so the same map carries it. Some loss is expected, because the memory was fitted to the source host's own layers.

## Predictions

Main prediction (only this one answers the Question):

- On the target host, `mapped_own:rotation` scores above `mapped_other:rotation` (paired interval above 0, clustered by document): the mapped memory still carries its own document.

Other predictions (at most two):

- `mapped_own:rotation` scores below `native_target` (a memory fitted on the target itself), so the map loses part of the memory.
- `chain_rotation` (9B -> 4B -> target) is the same as the direct rotation (inside the measured spread), as Plato's Key chains keep 99%.

If supported, we do: memories can be carried forward through host upgrades with a cheap map. Recompiling from the log becomes a fallback, not a requirement. Test across families with a token-string anchor set.

If not supported, we do: fitted memory tokens are host-specific. A portable PPPC store must keep its content in a host-independent form (text notes or frame-space states) and recompile memory tokens per host.

Gates (the run is broken if one fails; gates are not predictions):

- On the source host, own memory beats other memory (from the memory_tokens run). A memory with no own-vs-other signal cannot test portability.
- `full_context` on the target is above `none`.

## Method

```
source memories: <memory_tokens run on Qwen3.5-9B>/memories/*__host.pt (40 QuALITY articles)
shared = token strings in both vocabularies (all ids for same-tokenizer pairs); 60000 sampled rows
maps from E_source[shared] -> E_target[shared]: rotation (spread scale), ridge (norm match), optional chain via a third model
for each target host in (Qwen3.5-4B, Qwen3-8B, Qwen3.6-27B):
    arms: none | mapped_own:{rotation, ridge, chain} | mapped_other:* | random at mapped norms |
          native_target (memory_tokens run on the target) | full_context
```

- Order: run `task=memory_tokens` on the 9B (source) and on each target (for the native arm), then this task per target.
- Throw at the wall (probe bank): map through the layer-0 output instead of the embedding table; map with a frame fitted on transcripts of hidden states at layer 0; test the reverse direction (4B -> 9B).

## Related

- [Stronger teacher memory tokens](2026-12-10-stronger-teacher-memory-tokens.md)
- [docs/reference/papers/platos-key-blog.md](../../../docs/reference/papers/platos-key-blog.md) (chains)
