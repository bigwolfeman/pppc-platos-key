# Experiment: Consensus keys for concept matching

Status: planned

Date proposed: 2026-12-10
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
Task: `task=consensus_retrieval` ([src/platokey/evals/consensus_retrieval.py](../../../src/platokey/evals/consensus_retrieval.py))

## Question

PPPC needs keys that match concepts, not words. A rotation cannot change cosine neighbors inside one model, so a shared frame alone cannot help. Does the AVERAGE of several models' frame-mapped states give a key that separates paraphrases from high-overlap non-paraphrases better than any single model's states?

## Hypothesis

Each model's mean-pooled state mixes shared meaning with model-specific features (tokenization, surface form). The shared part aligns across models through the frame; the model-specific part does not. Averaging the mapped states keeps the shared part and averages down the rest, so the consensus key is more concept-level. PAWS hard negatives share almost all words with their pair, so they punish word matching.

## Predictions

Main prediction (only this one answers the Question):

- At the depth where the best single model has its highest PAWS AUROC, `consensus:all` AUROC is above the best single model's AUROC (bootstrap intervals do not overlap), and retrieval hit@1 of consensus minus best single has a paired interval above 0. Fixed anchor: AUROC 0.5 = chance.

Other predictions (at most two):

- `bag_of_words_floor` (mean input embeddings) is at or below 0.5 AUROC on PAWS (PAWS is built to defeat word overlap).
- `relative_consensus:all` (model-free relative coordinates) is the same as or above `consensus:all`.

If supported, we do: use consensus keys (several cheap models, one frame) as the PPPC addressing key, and test them on stale-vs-current and alias records next.

If not supported, we do: drop model averaging for addressing. Test shared sparse codes (SharedSAE attach) and a trained small encoder as the key, against the host's best single layer.

Gates (the run is broken if one fails; gates are not predictions):

- The host's single-model AUROC is above the bag-of-words floor (paired hit@1 interval above 0). If the host cannot beat word matching, the pooling or layer choice is broken.
- At least 3 models in the consensus.

## Method

```
pairs = PAWS labeled_final test (4000 pairs; label 1 paraphrase, label 0 high-overlap non-paraphrase)
for depth f in (0.25, 0.5, 0.75):
    k_m(s) = mean-pooled state of model m at depth f (masked)
    rotation per donor fitted on anchor token states (web+code+agent) into the host frame; host = identity
    z_m = normalize(map_m(k_m) - mu_host)
    consensus = normalize(mean_m z_m);  donors_only = same without the host
    relative_m(s) = cos to 1024 anchor-sentence keys (centered); relative_consensus = mean over models
    floor: bag of words (mean host input embeddings)
    metrics: AUROC of cos(a, b) for label 1 vs label 0 (1000-sample bootstrap); hit@1 of b given a over every b
```

- Models: `models=qwen_9b_multi_donor` (host + 5 donors).
- Throw at the wall (probe bank): last-token keys instead of mean; per-model best depth instead of matched depth; weighted consensus by each model's single AUROC (fitted on a held-out split only); add Qwen3-Embedding as a reference embedder; stale-vs-current synthetic records ("X moved to A" then "X moved to B").

## Related

- [docs/reference/papers/alignment-metrics.md](../../../docs/reference/papers/alignment-metrics.md) (relative representations)
- [docs/reference/papers/convergence-theory-and-critiques.md](../../../docs/reference/papers/convergence-theory-and-critiques.md) (local neighborhoods diverge)
