# Agent Note: PPPC v2 splits writer, format and reader

Status: proposed

## Problem

The PPPC program treated "memory in activation space" as one thing: a small set of vectors fitted by self-study on the host itself. Two measured walls say this is three things, with different evidence each:

- The teacher limit. On a priors benchmark built from real coding transcripts, the frozen Qwen3.5-9B host scored 0 on 21 of 48 items with all cited evidence (about 73k tokens) in context. Self-study uses the host-with-evidence as the teacher. A memory cannot learn what its teacher cannot show. This limit sits before the carrier.
- No map adds knowledge. Every shared-geometry paper read on 2026-12-09 agrees that a closed-form map carries identity, coarse behavior and whole mid-layer state sequences, but not knowledge the receiver lacks (Inter-Model Semantic Hub 2611.05401: "cannot add knowledge the host lacks"; Plato's Key dark memories: only facts the receiver already stores). Summaries: [docs/reference/literature.md](../../../../docs/reference/literature.md).

At the same time the same papers give strong support for the part we had treated as hard: portability. One rotation plus one global scale, fitted on about 125 documents, attaches a new model to a shared frame (TransLatent 2612.09098, which includes our exact host as its best receiver). Chains of maps keep 99% of a direct map (Plato's Key).

## Proposal

Split the memory system into four parts and test each on its own evidence:

```
WRITER   computes the prior. A model strong enough to read the log (or the evidence) and form the lesson.
         PPPC selects what to write: post-prior surprise x credibility (reverts, error->fix, corrections).
FORMAT   portable states in a shared frame: rotation + scale per host, anchors = web + code + agent text.
STORE    raw log (source of truth) | prior bank (small, always on) | detail records (geometry proposes, time decides)
READER   the frozen host. Reads states at an early-to-middle layer, or memory tokens at the input layer.
```

The experiments in `lab/experiments/planned/` map onto the parts:

| Part | Experiment |
|---|---|
| Format | [Frame transfer on hybrid host](../../../../lab/experiments/successes/2026-12-10-frame-transfer-hybrid-host.md) |
| Writer -> reader through format | [Stronger donor state transplant](../../../../lab/experiments/refuted/2026-12-10-stronger-donor-state-transplant.md), [Stronger reader evidence transfer](../../../../lab/experiments/refuted/2026-12-10-stronger-reader-evidence-transfer.md) |
| Writer for the memory carrier | [Stronger teacher memory tokens](../../../../lab/experiments/planned/2026-12-10-stronger-teacher-memory-tokens.md), [Fine-tune oracle imitation](../../../../lab/experiments/planned/2026-12-10-fine-tune-oracle-imitation.md) |
| Store across host versions | [Memory portability across versions](../../../../lab/experiments/planned/2026-12-10-memory-portability-across-versions.md) |
| Store addressing | [Consensus keys for concept matching](../../../../lab/experiments/planned/2026-12-10-consensus-keys-concept-matching.md) |

## Alternatives considered

- **Keep self-study on the host and grow the carrier.** The PPPC "carrier ceiling" run showed 512 vectors beat 64, but the teacher limit is independent of carrier size. Rejected as the main line; kept as a baseline arm (memory with host teacher).
- **Text notes plus retrieval only.** The most portable format. Kept as the competitor every latent route must beat (constitution, Principle 3), not as the plan, because the goal is "as if fine-tuned" priors at low context cost.
- **Train a reader per host (Memorilla 2610.21375 style).** A host-independent store with a small trained reader is a strong design for details. Not tested first, because it does not address the teacher limit. A candidate follow-up after the reader-transfer result.
- **The SSM recurrent state as carrier.** Owner rule: fallback only. No paper read tests mapping a recurrent state across models.

## Acceptance criteria

- Each experiment in the table above is filed with a verdict word, result.json, W&B runs and pins.
- The Format row passes its gates (self-replay identity, random-map floor below the fitted map) on the hybrid host. If it fails, the Writer->reader rows stop.
- The note is moved to `implemented/` only after the owner reviews the results and accepts the split as the program's architecture.

## Risks

- Hybrid layers: no paper separates GatedDeltaNet from attention layers for writes. The best write layer may differ from dense models.
- Domain coverage: maps fitted on web text fail off-domain (90% of off-domain cells negative in 2611.12675). Agent and code anchors are required and may still be too far from a given private project.
- The stronger-reader premise may fail for a reason the papers predict: the host's upper layers may be unable to use states that carry computations its own lower layers did not do. That would move the program toward text notes plus a trained reader.
- Public benchmarks are a proxy. The owner holds a private benchmark (plan B) for the final check.

Related proposal: [Learn the next decision](2026-12-11-home-decision-replay.md) tests experience selection separately from the cross-model format.
