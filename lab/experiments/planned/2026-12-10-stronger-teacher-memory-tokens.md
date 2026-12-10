# Experiment: Stronger teacher memory tokens

Status: planned

Date proposed: 2026-12-10
Owner: compute-machine agent session
Task: `task=memory_tokens` ([src/platokey/evals/memory_tokens.py](../../../src/platokey/evals/memory_tokens.py), carrier in [src/platokey/memtok.py](../../../src/platokey/memtok.py))

## Question

The PPPC carrier (64 input-embedding memory tokens, self-study by tail-bucket KL) is bounded by its teacher, the host itself. Qwen3.5-9B and Qwen3.6-27B share a vocabulary, so the 27B can be the teacher directly, with no map. Does a memory distilled from the 27B teacher help the 9B host answer questions about a document more than a memory distilled from the host itself?

## Hypothesis

A memory can only hold what its teacher shows. The 27B, reading each chunk, gives better answer distributions on the self-study questions than the 9B does. Distilling those into the 9B's memory tokens puts more correct document knowledge into the memory, so closed-book accuracy with the memory rises.

## Predictions

Main prediction (only this one answers the Question):

- On QuALITY questions with the memory and no document, `own:donor` scores above `own:host` (paired interval above 0, clustered by document). Fixed anchors: 0.25 = chance, `full_context` = ceiling.

Other predictions (at most two):

- `own:host` scores above `other:host` (own-document memory beats another document's memory; replicates the PPPC own-vs-other result on public data).
- `random:host` is the same as `none`.

If supported, we do: the writer, not the carrier, was the limit. The PPPC v2 writer is the strongest same-vocabulary model available; run the portability experiment on these memories and push m (64 -> 512).

If not supported, we do: the carrier or the self-study objective limits the memory even with a better teacher. Test memory size (m = 512) and a trained reader (Memorilla style) before more teacher work.

Gates (the run is broken if one fails; gates are not predictions):

- The fit lowers KL for every document (first KL above last KL).
- `full_context` is above `none` (the questions depend on the document).
- The donor shares the host vocabulary (`models.same_vocab`); the task fails loud otherwise.

## Method

```
docs = 40 QuALITY articles; their MCQ questions are the test set and never reach a fit
writer = host (config task.writer); questions = 8 per 3000-char chunk
for teacher in (host, 27B):
    targets = teacher([chunk; question]) greedy answer, top-64 log-probs per answer token + tail bucket
    M[doc, teacher] = 64 vectors, Adam lr 0.01, 300 steps, batch 8, host frozen
eval per question (letter argmax over options): none | own:host | own:donor | other:host | other:donor |
     random:host | random:donor | full_context
```

- Memories are saved to `<run dir>/memories/` for the portability experiment.
- Throw at the wall (probe bank): writer = donor; teacher sees the whole article instead of the chunk; m in (16, 64, 256, 512); steps 1000; a teacher that is the 27B with a PPPC-style filter (keep only targets where the 27B is confident AND the 9B host without context is wrong: post-prior surprise).

## Related

- [docs/reference/pppc-history.md](../../../docs/reference/pppc-history.md)
- [Memory portability across versions](2026-12-10-memory-portability-across-versions.md)
