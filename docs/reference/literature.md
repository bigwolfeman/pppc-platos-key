# Shared activation geometry: what the literature supports

Reference. Synthesis of about 34 papers and posts read on 2026-12-09 (Platonic Representation Hypothesis follow-ups, Oct to Dec 2026, plus foundations). Per-paper summaries with numbers, limits and experiment ideas:

- [Steering and probe transfer](papers/steering-and-probe-transfer.md): TransLatent, Train Once Transfer Where, Interpretability Is Not Model-Specific, MATCHA, Linear Representation Transferability, Cross-modal Steering.
- [Stitching and cross-model maps](papers/stitching-and-cross-model-maps.md): Chess AIs, Five Architectures, Inter-Model Semantic Hub, Native Geometry vs Linear Recoverability, Model Stitching, vec2vec, Rosetta Stone.
- [Convergence theory and critiques](papers/convergence-theory-and-critiques.md): PRH, Universality, Plato to Aristotle, Scale/Drivers/Limits, Wyart theory, Aristotelian View, Back into Plato's Cave, Debates of the PRH.
- [Shared dictionaries and the Master Key](papers/shared-dictionaries-and-master-key.md): Master Key, Jacobian-space PRH, Ariadne, Gated Bottleneck SAEs, Universal SAEs, SharedSAE.
- [Alignment metrics](papers/alignment-metrics.md): lossy-observation CKA, where alignment emerges, dense convergence, JEPA PRH, CKA, relative representations, looped-LM rotation.
- [The Plato's Key blog post](papers/platos-key-blog.md) (Hazy Research, 2026-11-25).

The summaries were written by reader agents from the papers' HTML. Numbers were checked against the text by those agents; the two papers closest to this repo (TransLatent, Inter-Model Semantic Hub) were also checked by the orchestrator. Treat any single number as "verify before you build on it".

## Plato's Key in one paragraph

Take a model's hidden state at the last subject token ("France"). Map it into another model with one rotation plus one global scale (orthogonal Procrustes, closed form, fitted on fewer than 5,000 facts both know). Write it over the receiver's state at another subject ("Germany"). The receiver now answers "Paris". Median swap success 41% against 55% for the receiver's own state (73% of self-swap), random controls at most 2.2%, over 20 pairs of 12 base models. Chains A->B->C keep 99% of a direct map. Best layers sit at 22 to 38% of depth; choosing layers by mutual kNN fails. "Dark memories": facts the receiver stores but cannot recall directly; a donor key rescues 18% of them. Single-token, single-hop facts on base models only; no hybrid models; no code release.

## What moves between models

```
✅ moves well
   identity ("which entity / concept")           Plato's Key, Semantic Hub, J-space
   coarse behaviors (refusal, CoT mode, topic)    Master Key, Armstrong, TransLatent
   whole mid-layer state sequences                TransLatent: 89.9% of the next-token loss gap, ON QWEN3.5-9B
⚠️ moves partly
   facts the receiver stores but cannot reach     18% of dark memories
   shared concept dictionaries                    SharedSAE: a Qwen3.5-2B hybrid attaches at 0.972
❌ does not move, or untested
   knowledge the receiver lacks                   "cannot add knowledge the host lacks" (Semantic Hub)
   fine local distinctions (stale/current, alias) local neighborhoods diverge (Wu & Khosla); dense galleries fail (Koepke)
   project conventions or priors                  no paper tests them
```

## Design rules every group repeated

1. **Rotation plus one scale** is the default map between two LMs. Ridge, MLP, whitened maps rarely do better and often worse. Keep the receiver's own scale. From a foreign encoder into an LM, ridge with a norm-match step is needed.
2. **Coverage law.** A map carries only what its anchors cover (90% of off-domain cells negative in 2611.12675; code recovery 0.75 -> 0.85 after adding code to the fit in TransLatent). Anchors must include code and agent text.
3. **Choose layers by transfer, not by similarity.** mKNN and CKA peak at the wrong depth.
4. **Write early for content.** Semantic Hub hosts stop reading written states after about a third of depth (written at 9 to 27%). TransLatent writes whole sequences at half depth. Plato's Key swaps at 22 to 38%.
5. **A rotation cannot change cosine neighbors inside one model.** A shared frame alone cannot improve concept matching within one host. Gains must come from averaging models, sparse codes, or a non-orthogonal transform.
6. **Report before and after a fitted map**, and calibrate any max over layers against a permutation null.

## Our host in the literature

- TransLatent (2612.09098): Qwen3.5-9B is a core model, frame at block 16 of 32. Best receiver of six (0.925 loss-gap recovery as receiver, 0.915 as source). Attaches to a frozen frame with 125 FineWeb-Edu documents. Unknown-fact transfer: receiver top-1 21%, top-10 65%.
- Inter-Model Semantic Hub (2611.05401): Qwen3.5-4B and Qwen3.6-27B (both hybrids) receive mapped states at block 6 of 32 and 17 of 64. The hybrid layout did not block it.
- SharedSAE (2609.04344): Qwen3.5-2B-Base (hybrid) attaches to a frozen shared dictionary at layer 20 of 24.
- No paper separates GatedDeltaNet layers from attention layers. That is open, and cheap to measure here.

## Implications for PPPC

1. Portability across host versions is the best-supported use. Build on it.
2. A map does not add knowledge, so it cannot fix the teacher limit by itself. A stronger WRITER must compute the prior; the map only carries the result. Whether the frozen host can use states that carry computations its own lower layers did not do is the open question (TransLatent's 90% loss recovery says "mostly yes" for ordinary text).
3. Concept matching inside one host will not come from a rotation. Test consensus across models, relative representations and shared sparse codes.
4. Text notes written by the same strong model are the competitor every latent route must beat.
