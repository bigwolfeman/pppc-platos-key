# PPPC history and measured results

Reference. What the parent program (in a private repository) tried and measured, so this repo does not repeat it. All runs used a frozen Qwen-family host on one local GPU machine. Scores on the transcript benchmark use a 0 to 2 grade from a local judge model. Intervals are paired 95% bootstrap intervals over items.

## What PPPC is

Post-Prior Predictive Consolidation. A memory for a frozen LLM. The selection rule (the "predictive consolidation gate") writes what the host failed to predict (post-prior surprise) and what later proved credible: reverts, an error followed by a fix, user corrections. The goal is concept matching, not word matching, and project priors "as if fine-tuned", without weight updates.

## Carrier and addressing (synthetic worlds, 2026-07 to 2026-08)

| Result | Number | Meaning |
|---|---|---|
| Native complete-hybrid payload replay | 1.000 | Writing back the exact stored states gives the full behavior. The carrier is not the failure. |
| Exact lexical routing | works | Retrieval by exact strings is solved. |
| Frozen paraphrase retrieval at the embedding layer | 27/37 = 0.730 hit@1 | Semantic matching is real but partial. |
| Parser-free paraphrase | 25/37 = 0.676 | |
| Two-hop alias join, parser-free | 0.263 | One closing vector finds the role but loses the exact alias. Records must be multi-key. |
| Static stage-2 scorers (sum-IDF) | dead | Template tokens outvote the alias. |
| Peer-contrast scorer | 17/17 precision, 17/38 coverage | Precise, abstains often. |
| Titans NeuralMemory as a Qwen adapter | dead twice | probe lift 0.001 to 0.007 on Qwen3-4B. |
| Future-lens | | Meaning lives in the endpoint plus the evolving cache, not in one projected vector. |

Lesson: storing and replaying states works. Finding the right record by activation similarity is the hard part.

## Memory tokens on facts (2026-10)

- Residual memory tokens on a synthetic fact world: 0.917 on far wordings, RAG 0.988. The carrier holds facts, but fact lookup is "RAG-shaped": retrieval already does it.
- Distilled KV bank (3 seeds): direct 0.53 vs RAG 0.87. Not supported.
- A context-distilled "memory stream" was parked after four runs.

## Session memory on real coding transcripts (2026-10 to 2026-11)

Benchmark: questions written and graded by a local model from real Claude Code sessions in three private projects. Baselines on detail questions: RAG 1.67 at 64k+ context, full context 1.93, BM25 top-100 recall 89%.

| Run | Result |
|---|---|
| Session memory, 64 input vectors per chain, self-study | beats the window by +0.089 and +0.099 on far questions (two runs) |
| Memory chunk specificity | at about 50 transcript tokens per vector, the memory is chunk-specific but reaches only about 29% of the evidence anchor; gist beats literal detail |
| Carrier size | 512 vectors beat 64 by +0.259 [0.019, 0.5]; own-project 512 beats another project's 512 by +0.463 [0.204, 0.722] |
| Carrier-ceiling main prediction | +0.111 [-0.111, 0.315]: not supported |

## The priors benchmark and the teacher limit (2026-11)

The detail benchmark only kept items one chunk states, so it could not see priors. A priors benchmark (conventions, preferences, failures, renames, rationale shown in at least 3 chunks) was built and failed its own quality gate:

- The screen kept 11 of 48 items. 10 of the 11 were answerable from one chunk. A hand check failed 7 of 11.
- **Key finding.** With all cited evidence in context (about 73k tokens), the 9B host scored 0 on 21 of 48 items, and met no checklist point on 20 of them. It could not pull the lesson out of long tool-heavy evidence.
- Self-study uses the host-with-evidence as the teacher. So the memory is bounded by what the host can read, before the carrier matters. This is the **teacher limit**.

## What this repo inherits

- The host, its revision and the BF16/FP32 rules.
- The carrier: input-embedding memory tokens fitted by tail-bucket KL self-study (`src/platokey/memtok.py`).
- The controls habit: own vs other-project memory, random memory at fitted norms, memory off, evidence anchor.
- The open questions: can a stronger model be the writer (teacher limit), can memory move to a new host (months, across versions), and can keys match concepts (addressing).
- A related design worth knowing: Memorilla (2610.21375), a frozen-encoder store plus a small trained Perceiver reader that writes 16 input-embedding tokens into a frozen Qwen3-8B. The store is host-independent; only the reader is host-specific.

The owner holds a private benchmark (plan B). Do not ask for it in this repo; it is the final check, kept away from tuning.
