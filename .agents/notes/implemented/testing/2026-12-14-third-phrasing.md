# Agent Note: Separate rehearsal from wording recognition

Status: implemented

## Problem

The [warmed interface](2026-12-14-binding-bridge.md) transferred to familiar wordings but not to whole conflict groups expressed in new terms. Repeating a phrase, giving the rule at inference, and improving a general representation have different evidentiary value. Using the parent to certify its own paraphrases would confound those tests.

## Decision

Use [three independently checked descriptions](../../../../lab/meaning/PROTOCOL.md). Qwen proposes a new description in a constrained vocabulary. A separate synthetic meaning table accepts or rejects it. A matched control sees the same new layout and incidental details but keeps the original words. Keep rejects in the denominator. The reader receives only the current task and fixed-size neural branch; no earlier text or candidates. Test two additional ways to extract clause features with equal inference budgets and a separate headroom reference.

## Alternatives considered

A completely free-form writer would conflate generation, parsing and semantic verification losses in one small pilot. An always-correct renderer alone would not test the proposal gate. A global increase of the voice strength ignores previous collateral damage. Selecting the gain on the final cohort would turn the audit into training.

## Consequences

The alternatives are curated domain descriptions, not guaranteed literal synonyms. Forced choices measure selection from a small menu. Some semantic readings need auxiliary passes and are not free. Phrasing disjointness is stronger than varying a tag but weaker than arbitrary work. The original binding study and its fast weights remain separate and unchanged.
