# Agent Note: Learn the next decision

Status: proposed

## Problem

The [v2 split](2026-12-10-pppc-v2-writer-format-reader.md) separates writer, format and reader. It does not tell us which experiences deserve a write, whether a rule travels to tomorrow's work or whether the reader can retire it. An entity swap between facts both models already answer does not establish learning. A document representation from positions preceding a question cannot include the later question.

## Proposal

On 2026-12-11 the owner endorsed exploring removable learning around a replaceable foundation model. Preserve the [draft](../../../../docs/constitution.md) as the charter for the original experiments. This is a separate public-data experimental track, not permission to train, deploy or merge weights. The ledger of verified decisions and counterexamples survives upgrades. Notes, interventions, routing scores and host-specific weights can be rebuilt. Track source, availability (not just event time), project, revision, exception, supersession, test and policy version. Deletion invalidates dependent artifacts. External tool text cannot become authority. Keep private streams local and out of this repository.

Day: filter scope and version before retrieval, apply at most one intervention or abstain, predict before feedback, log decisions. Night: replay a credible correction on copies of the same earlier situation, estimate incremental benefit and collateral damage on separate examples, allocate a bounded write budget. Prefer a deterministic tool for an invariant. A nightly no-op is valid. Train only on verified action spans with replay of still-valid older actions and near misses. Never learn stale specifics where a live fact lookup suffices. Gate the release on independent future cases; retain an off switch and the last passing artifact.

Start with the [decision program](../../../../lab/decision_replay/DESIGN.md). Isolate a component at a time, with a shared history before considering closed-loop learning. Use one resident model, no donor. The owner waived W&B for local work; retain config, revisions, data hashes, per-item pairs, time and resource measurements locally. New methods stay in lab until reviewed.

## Alternatives considered

- Finish v2 first: costly cross-model geometry does not identify which local mistakes will recur. Keep its controls and separate hypotheses, not its critical path.
- Permanent nightly fine-tunes: hard to unlearn a reversal, transfer to another base, attribute failures or roll back. Compare detachable candidates against text first.
- Adopt Tsuki wholesale: borrow its outcome linkage, hindsight and rollback. Its architecture-specific cut through cross-token backward and reported incremental memory on other hardware are not evidence for our host. Port only after measuring a training bottleneck.

## Acceptance criteria

The first harness can test opposite conventions with fresh prompts, exceptions, reversal and retention. Matched selectors use the same past, candidate format, retrieval, budget and outcome checks. Negative controls expose leakage. A later learned candidate must beat the best external system on future work, or match it at materially lower measured cost under a predeclared comparison, without violating separate regression limits.

## Risks

A tiny simulator may measure option selection, not task completion. Rule extraction, free-form work and closed-loop learning are separate gates. Event descendants are not independent. Never infer a real project effect from templated repeats. Cheap scope keys can make the chooser unnecessary; count that as a useful result.
