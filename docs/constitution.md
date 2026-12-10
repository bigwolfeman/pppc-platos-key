# Project Constitution

**Status**: DRAFT. Written by the orchestrator session from the owner's stated goals (2026-12-10). The owner reviews it. Until then, treat it as the best current statement of intent, not as ratified law.

**Version**: 0.1.0
**Ratified**: unfilled
**Last Amended**: 2026-12-10

## Vision

A frozen language model that runs for months on one project should get better at that project. It should carry a memory that corrects its wrong priors, and gives it project understanding "as if it had been fine-tuned on the project and its chat history". The host's weights never change. The memory lives in activation space (residual stream states, input-embedding vectors, or pseudo-tokens), so it works across architectures and survives a move to a newer host version.

This repository tests one idea for getting there: shared activation geometry across models, the "Platonic Representation Hypothesis" line of work and the "Plato's Key" result. If different models share most of their internal geometry, then (1) a memory written once can move to a new host with a cheap closed-form map, (2) a stronger model can do the reading and hand its computed states to a weaker frozen host, and (3) concept-level keys may be found where the models agree.

The parent program is **PPPC (Post-Prior Predictive Consolidation)**. PPPC is the selection rule: write what the host failed to predict and what later proved credible (reverts, an error followed by a fix, user corrections). History and measured results: [docs/reference/pppc-history.md](reference/pppc-history.md).

## Problem

Today a frozen model forgets the project at every context clear. Retrieval (RAG) brings back stated facts, but not the priors nobody wrote down: conventions, preferences, what failed, renamed things, why choices were made. Fine-tuning would absorb those, but it changes the weights, risks damage to the model, and must be redone for each new model version.

The PPPC program found two concrete walls (details in the history doc):

- **The carrier works; addressing failed.** Exact native replay of stored states gives the host 1.000 of the behavior. Finding the right record by activation similarity did not work well enough.
- **The teacher limit.** Memory tokens are fitted by self-study: the host itself, with the evidence in context, is the teacher. On a priors benchmark the 9B host scored 0 on 21 of 48 items **with all the evidence in context**. A memory cannot learn what its teacher cannot show.

## Users and operators

- Operator: the owner (Wolfe) and agent sessions that run experiments on rented H100s.
- User of the eventual system: a long-running coding agent built on a frozen open model.
- Who is harmed if it is wrong: the program, by spending months on a carrier that cannot hold what matters. Honest negative results are a success of this repo.

## Scope

**In scope**

- Closed-form maps between models' activation spaces (rotation plus scale, ridge, controls), on the hybrid host Qwen3.5-9B.
- Behavioral tests of transfer: key swaps, whole-sequence state transplants, stronger-reader evidence transfer, consensus keys, memory-token portability, fine-tune imitation.
- Public data only.

**Out of scope (non-goals)**

- Updating the host's weights as the memory. A LoRA fine-tune appears only as an oracle (a measuring stick and a teacher), never as the deployed memory.
- Private transcripts. The PPPC transcript benchmark stays on the owner's machines.
- Production serving, latency work, a polished library API.
- The SSM (GatedDeltaNet) recurrent state as the main carrier. It is a fallback only.

## Success criteria

- Every planned experiment ends filed as supported, not supported, or can't tell, with result.json, W&B runs and pins.
- The repo answers, with intervals, the three questions in the Vision: portability, stronger reader, concept keys.
- A later agent can rerun any result from its W&B config and the commit pin alone.

## Constraints

- Host: frozen Qwen3.5-9B (hybrid: 24 GatedDeltaNet layers plus 8 full-attention layers), revision c202236235762e1c871ad0ccb60c8ee5ba337b9a.
- BF16 resident model and states. FP32 or FP64 for statistics, map fitting and optimizer state.
- Hydra for every run. Online W&B with the full resolved config.
- Public data only. Nothing private is uploaded anywhere.
- Compute: H100 nodes. Fill the GPUs; run variants in parallel.

## Principles

### Principle 1: Behavior, not similarity

**The rule**: A map or a memory counts only when the receiving model's behavior changes against controls (accuracy, loss, swap success). Similarity scores (CKA, mutual kNN, R²) are diagnostics.

**Why**: The literature shows similarity scores and behavioral transfer disagree (mKNN picks the wrong layers in Plato's Key; a rotation cannot change cosine neighbors).

**How to apply**: Every experiment has a behavioral main prediction. Similarity numbers go under "reported, not predicted".

### Principle 2: Every arm has its floor and its ceiling

**The rule**: Report a random-map floor, a shuffled control, a self-replay gate and an oracle ceiling next to every transfer arm.

**Why**: A number with no anchor cannot be read from one run. The PPPC program lost months to unanchored scores.

**How to apply**: Self-replay (the host's own states written back) must equal the unpatched host: it is a gate. Random rotation and shuffled pairs are floors. The donor alone or the full context is the ceiling.

### Principle 3: Text is the competitor

**The rule**: Any latent route must beat the same content as text (a note written by the same strong model).

**Why**: Text is the most portable format of all. If a latent route loses to a text note, activation space is only a compression layer.

**How to apply**: Reader-transfer and memory experiments carry a note arm.

### Principle 4: The log is the source of truth

**The rule**: Any memory must be rebuildable from the raw log. Maps and memories are caches.

**Why**: Shared geometry is coarse. Fine distinctions (stale vs current, exact alias) are untested and may not transfer.

**How to apply**: Store enough to recompile. Never design a memory that cannot be rebuilt for a new host.

## Architecture sketch

```
PPPC v2 (decision: .agents/notes/proposed/architecture/2026-12-10-pppc-v2-writer-format-reader.md)
├── WRITER       computes the prior; the bottleneck. A stronger model, gated by PPPC (surprise x credibility)
├── FORMAT       portable states in a shared frame (rotation + scale per host; ~125 documents + in-domain text)
├── STORE        raw log (truth) + prior bank (small, always on) + detail records (geometry proposes, time decides)
└── READER       the frozen host, today Qwen3.5-9B, tomorrow its successor
```

Code: `src/platokey/` (library and tasks), `configs/` (Hydra), `scripts/run.py` (single entry). Experiments: `lab/experiments/`. Quick probes: `lab/spikes/probe-bank/`.

## When this constitution applies

- All new work that could change what the project is.
- New experiments and any change to the frozen-host or public-data rules.

**Override**: only with explicit owner authorization and a one-line rationale recorded in the change.

## Governance

Amend with the owner when the vision or a principle is wrong. Bump MAJOR if the project becomes a different thing, MINOR for a new principle, PATCH for wording.
